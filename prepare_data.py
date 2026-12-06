"""Build an artist-disjoint MTG-Jamendo manifest and audit the audio."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
METADATA_URL = 'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw.tsv'
AUDIO_EXTENSIONS = {'.wav', '.flac', '.mp3', '.ogg'}
PROGRESS_PATH = None
SCAN_DIRECTORY = None
REFRESH_INDEX = False


def report(stage, **details):
    status = dict(time=datetime.now(timezone.utc).isoformat(timespec='seconds'), stage=stage, **details)
    print(f"[{status['time']}] {stage}: " + ' '.join(f'{key}={value}' for key, value in details.items()), flush=True)
    if PROGRESS_PATH is not None:
        temporary = PROGRESS_PATH.with_suffix('.json.part')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(PROGRESS_PATH)


def audio_files(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset directory is not accessible: {root}')
    cache_path = SCAN_DIRECTORY / (hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:20] + '.sqlite')
    database = sqlite3.connect(cache_path)
    database.execute('CREATE TABLE IF NOT EXISTS paths (original TEXT PRIMARY KEY, resolved TEXT)')
    database.execute('CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value INTEGER)')
    if REFRESH_INDEX:
        database.execute('DELETE FROM paths')
        database.execute('DELETE FROM state')
        database.commit()
    known = dict(database.execute('SELECT original, resolved FROM paths'))
    if database.execute("SELECT value FROM state WHERE key='complete'").fetchone():
        database.close()
        report('Reusing completed directory scan', root=str(root), files=len(known))
        return [Path(path) for path in sorted(set(known.values()))]
    report('Scanning audio directories', root=str(root), cached_files=len(known))
    visited, new_files, last_report = set(), 0, time.monotonic()
    def walk_error(error):
        raise error
    for directory, folders, names in os.walk(root, followlinks=True, onerror=walk_error):
        stat = Path(directory).stat()
        identity = stat.st_dev, stat.st_ino
        if identity in visited:
            folders[:] = []
            continue
        visited.add(identity)
        folders.sort()
        for name in sorted(names):
            if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            original = str(Path(directory) / name)
            if original not in known:
                resolved = str(Path(original).resolve())
                known[original] = resolved
                database.execute('INSERT OR REPLACE INTO paths VALUES (?, ?)', (original, resolved))
                new_files += 1
                if new_files % 256 == 0:
                    database.commit()
            if time.monotonic() - last_report >= 15:
                database.commit()
                report('Scanning audio directories', root=str(root), files=len(known), directory=directory)
                last_report = time.monotonic()
    database.execute("INSERT OR REPLACE INTO state VALUES ('complete', 1)")
    database.commit()
    database.close()
    report('Directory scan complete', root=str(root), files=len(known))
    return [Path(path) for path in sorted(set(known.values()))]



def download_metadata(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tsv.part')
    with urlopen(METADATA_URL, timeout=60) as response, temporary.open('wb') as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    temporary.replace(destination)


def collect(audio_dir, metadata, seed):
    report('Reading Jamendo artist metadata', path=str(metadata))
    tracks = {}
    with metadata.open(newline='') as handle:
        reader = csv.reader(handle, delimiter='\t')
        header = next(reader, [])
        if header[:4] != ['TRACK_ID', 'ARTIST_ID', 'ALBUM_ID', 'PATH']:
            raise ValueError('Jamendo metadata needs TRACK_ID, ARTIST_ID, ALBUM_ID, PATH columns')
        for row in reader:
            if len(row) >= 4:
                tracks[Path(row[3]).stem] = row[1]
    jamendo = defaultdict(list)
    for path in audio_files(audio_dir):
        jamendo[path.stem].append(path)

    records, exclusions = [], []
    format_priority = {'.flac': 0, '.wav': 1, '.mp3': 2}
    for track_id, paths in sorted(jamendo.items()):
        artist = tracks.get(track_id)
        if not artist:
            exclusions.append(dict(path=str(paths[0]), reason='jamendo_track_missing_artist_metadata'))
            continue
        paths.sort(key=lambda path: (format_priority.get(path.suffix.lower(), 3), str(path)))
        records.append(dict(paths=[str(path) for path in paths], dataset='jamendo', domain='music',
                            group=f'music:jamendo:{artist}', source_id=track_id, start_seconds=''))

    groups = sorted({row['group'] for row in records},
                    key=lambda group: hashlib.sha256(f'{seed}:{group}'.encode()).hexdigest())
    if len(groups) < 3:
        raise ValueError('Need at least three metadata-matched artists')
    count = max(1, len(groups) // 10)
    val, test = set(groups[:count]), set(groups[count:2 * count])
    for row in records:
        row['split'] = 'val' if row['group'] in val else 'test' if row['group'] in test else 'train'
    return records, exclusions


def inspect_audio(path):
    try:
        with sf.SoundFile(path) as audio:
            rate, channels = audio.samplerate, audio.channels
            digest = hashlib.sha256(f'{rate}:{channels}:'.encode())
            frames, peak = 0, 0.0
            for block in audio.blocks(blocksize=65536, dtype='float32', always_2d=True):
                if not np.isfinite(block).all():
                    raise ValueError('non-finite samples')
                digest.update(block.astype('<f4', copy=False).tobytes())
                peak = max(peak, float(np.abs(block.mean(axis=1)).max(initial=0)))
                frames += len(block)
            if not frames or peak <= 1e-5:
                raise ValueError('empty or silent after mono conversion')
            # Check the same partial seek/read operation that the loader uses.
            audio.seek(max(0, frames // 2 - rate))
            excerpt = audio.read(min(2 * rate, frames), dtype='float32', always_2d=True)
            if len(excerpt) != min(2 * rate, frames) or not np.isfinite(excerpt).all():
                raise ValueError('failed partial seek/read')
            return dict(frames=frames, sample_rate=rate, channels=channels,
                        duration_seconds=frames / rate, pcm_sha256=digest.hexdigest())
    except (OSError, RuntimeError, ValueError) as error:
        return dict(error=str(error))


def main():
    global PROGRESS_PATH, SCAN_DIRECTORY, REFRESH_INDEX
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--audio-dir', type=Path, help='Root of the extracted Jamendo audio')
    inputs.add_argument('--input-manifest', type=Path, help='Preserve the splits from a Jamendo CSV')
    parser.add_argument('--metadata', type=Path, help='Path to raw.tsv (downloaded to data/raw.tsv by default)')
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data/jamendo.csv')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--refresh-index', action='store_true', help='Rescan after audio files are added or removed')
    parser.add_argument('--finalize-only', action='store_true', help='Use cached audits without decoding audio again')
    args = parser.parse_args()
    output = args.manifest.expanduser().resolve()
    evaluation_seconds = 10
    config = dict(seed=args.seed, evaluation_seconds=evaluation_seconds)
    if args.workers < 1:
        raise ValueError('--workers must be positive')
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    PROGRESS_PATH = output.with_suffix('.progress.json')
    SCAN_DIRECTORY = output.with_suffix('.scans')
    SCAN_DIRECTORY.mkdir(exist_ok=True)
    REFRESH_INDEX = args.refresh_index
    report('Starting data preparation', manifest=str(output), workers=args.workers)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f'{output} exists; use --overwrite to rebuild from the cached audit')
    if args.input_manifest:
        source = args.input_manifest.expanduser().resolve()
        with source.open(newline='') as handle:
            records = [row for row in csv.DictReader(handle) if row.get('dataset', 'jamendo') == 'jamendo']
        for row in records:
            if not all(row.get(key) for key in ('path', 'group', 'split')) or row['split'] not in {'train', 'val', 'test'}:
                raise ValueError('Input manifest needs path, group and a valid train/val/test split')
            row['paths'] = [str((source.parent / Path(row['path']).expanduser()).resolve())]
            row['dataset'], row['domain'] = 'jamendo', 'music'
            row['source_id'] = row.get('source_id') or Path(row['path']).stem
        exclusions = []
        config['input_manifest'] = str(source)
    else:
        metadata = args.metadata.expanduser().resolve() if args.metadata else ROOT / 'data/raw.tsv'
        if args.metadata is None and not metadata.is_file():
            download_metadata(metadata)
        audio_dir = args.audio_dir.expanduser().resolve()
        records, exclusions = collect(audio_dir, metadata, args.seed)
        config.update(jamendo=str(audio_dir), jamendo_metadata=str(metadata))
    # Audit one preferred copy per recording. Alternatives are checked only on failure.
    paths = sorted({row['paths'][0] for row in records})
    if not args.finalize_only and any(Path(path).suffix.lower() == '.mp3' for path in paths) and 'MP3' not in sf.available_formats():
        raise RuntimeError('This soundfile/libsndfile build cannot decode MP3. Repair the environment before training.')
    database = sqlite3.connect(output.with_suffix('.audit.sqlite'))
    database.execute('CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, result TEXT)')
    inspected, pending, last_report = {}, [], time.monotonic()
    report('Checking saved decode audits', files=len(paths))
    for index, path in enumerate(paths):
        if time.monotonic() - last_report >= 15:
            report('Checking saved decode audits', checked=index, total=len(paths),
                   cached=len(inspected), need_decode=len(pending), path=path)
            last_report = time.monotonic()
        try:
            stat = Path(path).stat()
        except OSError as error:
            inspected[path] = dict(error=str(error))
            continue
        saved = database.execute('SELECT size, mtime, result FROM files WHERE path=?', (path,)).fetchone()
        if saved and saved[:2] == (stat.st_size, stat.st_mtime_ns) and (args.finalize_only or 'error' not in json.loads(saved[2])):
            inspected[path] = json.loads(saved[2])
        else:
            pending.append((path, stat.st_size, stat.st_mtime_ns))
    report('Full decode audit', preferred_copies=len(paths), cached=len(inspected), to_decode=len(pending))
    if args.finalize_only and pending:
        database.close()
        raise RuntimeError(f'Finalize-only needs {len(pending)} missing/changed preferred-copy checks. '
                           'Run preparation without --finalize-only to continue the audit.')
    completed, uncommitted, last_commit = 0, 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as workers, tqdm(total=len(pending), desc='decode audit') as progress:
        for start in range(0, len(pending), 64):
            batch = pending[start:start + 64]
            futures = {workers.submit(inspect_audio, item[0]): item for item in batch}
            while futures:
                done, _ = wait(futures, timeout=15, return_when=FIRST_COMPLETED)
                for future in done:
                    path, size, mtime = futures.pop(future)
                    result = future.result()
                    inspected[path] = result
                    database.execute('INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)',
                                     (path, size, mtime, json.dumps(result)))
                    completed += 1
                    uncommitted += 1
                    progress.update()
                    if uncommitted >= 16:
                        database.commit()
                        uncommitted = 0
                if time.monotonic() - last_commit >= 15:
                    database.commit()
                    uncommitted = 0
                    report('Full decode audit', completed=completed, total=len(pending),
                           cached=len(paths) - len(pending),
                           outstanding_examples=[item[0] for item in list(futures.values())[:2]])
                    last_commit = time.monotonic()
            database.commit()
            uncommitted = 0
    report('Decode audit complete; selecting valid recordings', checked=len(paths))
    selected = []
    for item in records:
        row = {key: value for key, value in item.items() if key not in {'paths', 'path'}}
        chosen = None
        for path in item['paths']:
            if path not in inspected:
                try:
                    stat = Path(path).stat()
                except OSError as error:
                    inspected[path] = dict(error=str(error))
                    continue
                saved = database.execute('SELECT size, mtime, result FROM files WHERE path=?', (path,)).fetchone()
                if saved and saved[:2] == (stat.st_size, stat.st_mtime_ns):
                    inspected[path] = json.loads(saved[2])
                elif args.finalize_only:
                    database.close()
                    raise RuntimeError(f'Finalize-only needs a cached alternative check for {path}; '
                                       'run preparation without --finalize-only.')
                else:
                    report('Checking alternative after preferred-copy failure', path=path)
                    inspected[path] = inspect_audio(path)
                    database.execute('INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)',
                                     (path, stat.st_size, stat.st_mtime_ns, json.dumps(inspected[path])))
                    database.commit()
            if 'error' not in inspected[path]:
                chosen = path
                break
        if chosen is None:
            for path in item['paths']:
                exclusions.append(dict(path=path, reason=inspected[path]['error']))
            continue
        for path in item['paths']:
            if path in inspected and 'error' in inspected[path]:
                exclusions.append(dict(path=path, reason=inspected[path]['error']))
        row.update(inspected[chosen])
        row['path'] = chosen
        stat = Path(chosen).stat()
        row['file_size'], row['mtime_ns'] = stat.st_size, stat.st_mtime_ns
        minimum = evaluation_seconds if row['split'] != 'train' else 2
        if row['duration_seconds'] < minimum + .02:
            exclusions.append(dict(path=chosen, reason=f'shorter_than_{minimum}_seconds'))
            continue
        selected.append(row)
    database.close()
    # Prefer held-out copies when identical decoded PCM exists.
    report('Removing duplicate recordings', candidates=len(selected))
    kept, seen_audio, seen_ids, groups = [], set(), set(), {}
    for row in sorted(selected, key=lambda item: ({'test': 0, 'val': 1, 'train': 2}[item['split']], item['path'])):
        identity = row['dataset'], row['source_id']
        if row['pcm_sha256'] in seen_audio or identity in seen_ids:
            exclusions.append(dict(path=row['path'], reason='duplicate_id_or_decoded_pcm'))
            continue
        if groups.setdefault(row['group'], row['split']) != row['split']:
            raise ValueError(f'Source group crosses splits: {row["group"]}')
        seen_audio.add(row['pcm_sha256'])
        seen_ids.add(identity)
        kept.append(row)
    for split in ('train', 'val', 'test'):
        if not any(row['split'] == split for row in kept):
            raise ValueError(f'No readable {split} audio. Check paths and artist assignments.')
    fields = ['path', 'split', 'group', 'domain', 'dataset', 'source_id', 'start_seconds', 'sample_rate',
              'channels', 'frames', 'duration_seconds', 'file_size', 'mtime_ns', 'pcm_sha256']
    report('Writing audited manifest', recordings=len(kept), exclusions=len(exclusions))
    temporary = output.with_suffix('.csv.part')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in fields} for row in kept)
    temporary.replace(output)
    from cylindrical_audio_postfilter.check_postfilter_data import check_loaders
    report('Checking actual CPU dataloaders')
    loader_profiles = check_loaders(output, evaluation_seconds, min(args.workers, 4))
    rejected = output.with_suffix('.excluded.csv')
    with rejected.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['path', 'reason'])
        writer.writeheader()
        writer.writerows(exclusions)
    counts = Counter((row['split'], row['domain'], row['dataset']) for row in kept)
    statistics = []
    for (split, domain, dataset), count in sorted(counts.items()):
        values = [row for row in kept if (row['split'], row['domain'], row['dataset']) == (split, domain, dataset)]
        point = dict(split=split, domain=domain, dataset=dataset, recordings=count,
                     groups=len({row['group'] for row in values}),
                     hours=sum(row['duration_seconds'] for row in values) / 3600)
        statistics.append(point)
        print(point, flush=True)
    summary = dict(manifest_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), audit='full_decode_and_seek_v1',
                   config=config, soundfile_version=sf.__version__, libsndfile_version=sf.__libsndfile_version__,
                   recordings=len(kept), statistics=statistics, excluded=dict(Counter(row['reason'] for row in exclusions)),
                   loader_check=loader_profiles)
    if 'jamendo_metadata' in config:
        summary['metadata_sha256'] = hashlib.sha256(Path(config['jamendo_metadata']).read_bytes()).hexdigest()
    summary_path = output.with_suffix('.summary.json')
    temporary = summary_path.with_suffix('.json.part')
    temporary.write_text(json.dumps(summary, indent=2) + '\n')
    temporary.replace(summary_path)
    report('Ready', manifest=str(output), recordings=len(kept), summary=str(summary_path))
    print(f'Ready: {output}\nAudit summary: {summary_path}\nExcluded files: {rejected}', flush=True)


if __name__ == '__main__':
    main()

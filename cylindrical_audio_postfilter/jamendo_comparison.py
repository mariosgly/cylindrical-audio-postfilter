"""Paired, artist-level comparisons for Jamendo scores."""

import csv
from collections import defaultdict
from itertools import combinations

import numpy as np


def interval(values, seed):
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    bootstrap = values[rng.integers(len(values), size=(2000, len(values)))].mean(1)
    return np.quantile(bootstrap, [0.025, 0.975]).tolist()


def write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".part")
    if rows:
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        temporary.write_text("")
    temporary.replace(path)


def artist_reports(directory, records, metrics):
    methods = defaultdict(lambda: defaultdict(dict))
    for row in records:
        methods[row["method"], row["nfe"]][row["artist"], row["track"]][row["seed"]] = row
    details, summary = [], []
    for budget in sorted({nfe for _, nfe in methods if nfe}):
        available = [arm for arm in methods if arm[1] in (0, budget)]
        for reference, candidate in combinations(available, 2):
            by_artist = defaultdict(list)
            for track, left in methods[reference].items():
                right = methods[candidate].get(track)
                if not right:
                    continue
                seeds = left.keys() & right.keys() if reference[1] and candidate[1] else (right if candidate[1] else left)
                for metric in metrics:
                    differences = []
                    for seed in seeds:
                        a = left[seed if reference[1] else None][metric]
                        b = right[seed if candidate[1] else None][metric]
                        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
                            differences.append(b - a)
                    if differences:
                        by_artist[metric, track[0]].append(np.mean(differences))
            pair = dict(reference=reference[0], candidate=candidate[0], nfe=budget)
            for metric in metrics:
                artists = [dict(**pair, metric=metric, artist=artist, tracks=len(values),
                                difference=float(np.mean(values)))
                           for (name, artist), values in by_artist.items() if name == metric]
                details.extend(artists)
                means = np.array([row["difference"] for row in artists])
                bounds = interval(means, 0) or [None, None]
                summary.append(dict(**pair, metric=metric, artists=len(artists), tracks=sum(r["tracks"] for r in artists),
                                    difference=means.mean() if len(means) else None, ci_low=bounds[0], ci_high=bounds[1]))
    write_csv(directory / "paired_artists.csv", details)
    write_csv(directory / "paired_summary.csv", summary)

"""Load local experiment paths and source-disjoint audio manifests."""

import csv
import hashlib
import json
from pathlib import Path

import torch

from .codec import ROOT


def load_config(path):
    config = json.loads(Path(path).read_text())
    config.setdefault("wandb_dir", "runs/wandb")
    for key in ("manifest", "checkpoints", "output", "wandb_dir"):
        if config.get(key):
            config[key] = str((ROOT / Path(config[key]).expanduser()).resolve())
    return config


def matched_seed(*parts):
    digest = hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (1 << 63)


def jamendo_track_order(size, seed, epoch):
    generator = torch.Generator().manual_seed(matched_seed("order", seed, epoch))
    return torch.randperm(size, generator=generator)


def read_manifest(path, dataset=None, *, check_files=True):
    path = Path(path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"path", "split", "group"} <= rows[0].keys():
        raise ValueError("Manifest needs path,split,group columns and at least one recording")
    if dataset is not None:
        rows = [row for row in rows if row.get("dataset") == dataset]
        if not rows:
            raise ValueError(f"No {dataset} tracks in {path}")
    groups, seen = {}, set()
    for row in rows:
        source = path.parent / row["path"]
        row["path"] = str(source.resolve() if check_files else source.absolute())
        if row["split"] not in {"train", "val", "test"} or not row["group"]:
            raise ValueError(f"Bad split/group: {row}")
        if row["path"] in seen:
            raise ValueError(f"Repeated recording: {row['path']}")
        seen.add(row["path"])
        if groups.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError(f"Group leaks across splits: {row['group']}")
        if check_files and not Path(row["path"]).is_file():
            raise FileNotFoundError(row["path"])
    return rows

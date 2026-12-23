"""Shared paths, split definitions and provenance for every results/trust file.

Every JSON/CSV written under results/trust records: git commit, model file hash, dataset split hash and seed.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "fishnet")
CSV = os.path.join(ROOT, "data", "fishnet_labels", "foid_labels_v100.csv")
OUT = os.path.join(ROOT, "results", "trust")
WORK = os.path.join(ROOT, "data", "trust")  # git-ignored scratch (lists, yaml)
FP32_PT = os.path.join(ROOT, "runs", "detect", "runs", "fish", "weights", "best.pt")
FP32_OV = os.path.join(ROOT, "data", "edge", "edge_640_openvino_model")
INT8_OV = os.path.join(ROOT, "data", "edge", "edge_640_int8_openvino_model")
NAMES = ["Human", "Albacore", "Yellowfin tuna", "Opah", "Bigeye tuna", "Mahi mahi", "OTHER"]
SEED = 0


def stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_hash(path: str) -> str:
    """sha256 of a .pt file, or of the weights .bin inside an OpenVINO folder."""
    if os.path.isdir(path):
        return sha256_file(glob.glob(os.path.join(path, "*.bin"))[0])
    return sha256_file(path)


def split_hash(files: list[str]) -> str:
    """sha256 of the sorted image ids in a split (order-independent)."""
    return hashlib.sha256("\n".join(sorted(stem(p) for p in files)).encode()).hexdigest()


_COMMIT: str | None = None


def git_commit() -> str:
    """HEAD commit, with '-dirty' if tracked or new files outside results/ differ from it. Cached on first call,
    so call it at the start of a run: the run's own outputs must not mark the code as dirty."""
    global _COMMIT
    if _COMMIT is None:
        try:
            c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)results"], cwd=ROOT,
                                   capture_output=True, text=True).stdout.strip()
            _COMMIT = c + ("-dirty" if dirty else "")
        except Exception:
            _COMMIT = "unknown"
    return _COMMIT


def provenance(models: dict[str, str], splits: dict[str, list[str]], seed: int | None = SEED) -> dict:
    return {"git_commit": git_commit(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_sha256": {k: model_hash(v) for k, v in models.items()},
            "split_sha256": {k: split_hash(v) for k, v in splits.items()}, "seed": seed}


def derived_provenance(pred_prov: dict) -> dict:
    """Provenance for an analysis of saved predictions: this run's commit and time, plus the prediction run's."""
    return {**pred_prov, "git_commit": git_commit(), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "predictions_git_commit": pred_prov.get("git_commit"), "predictions_created_utc": pred_prov.get("created_utc")}


def camera_map() -> dict[str, str]:
    with open(CSV, newline="", encoding="utf-8") as f:
        return {r["img_id"]: r["cam_id"] for r in csv.DictReader(f)}


def splits() -> dict[str, list[str]]:
    """val, seen_test, unseen_test: same definition as evaluate.py (seen = camera appears in train images)."""
    cam = camera_map()
    seen = {cam[stem(p)] for p in glob.glob(f"{DATA}/images/train/*.jpg")}
    test = sorted(os.path.abspath(p) for p in glob.glob(f"{DATA}/images/test/*.jpg"))
    val = sorted(os.path.abspath(p) for p in glob.glob(f"{DATA}/images/val/*.jpg"))
    return {"val": val,
            "seen_val": [p for p in val if cam[stem(p)] in seen],
            "seen_test": [p for p in test if cam[stem(p)] in seen],
            "unseen_test": [p for p in test if cam[stem(p)] not in seen]}


def label_path(img: str) -> str:
    d, f = os.path.split(img)
    return os.path.join(os.path.dirname(os.path.dirname(d)), "labels", os.path.basename(d), stem(f) + ".txt")


def read_labels(img: str, dedupe: bool = True) -> list[tuple[float, ...]]:
    """YOLO label rows (cls, x, y, w, h) for an image. dedupe=True drops exact duplicate rows, matching
    Ultralytics' label loader (np.unique on the rows); the Fishnet CSV repeats some boxes under a new bbox_id."""
    lp = label_path(img)
    if not os.path.exists(lp):
        return []
    rows = [tuple(map(float, l.split()[:5])) for l in open(lp).read().split("\n") if l.strip()]
    return sorted(set(rows)) if dedupe else rows


def write_json(name: str, obj: dict) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
    return path

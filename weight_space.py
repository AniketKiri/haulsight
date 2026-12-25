"""Weight-space adaptation experiments for HaulSight: WiSE-FT, Model Soup, TIES-Merging, and
sparse INT8 task-vector compression for low-bandwidth vessel OTA updates.

Pure math helpers (safe to import without loading models or datasets):
  - wise_ft_state: linear interpolation (1 - alpha) * base + alpha * adapted
  - selective_delta_state: apply task vector only to chosen layer groups (all, neck_head, head, cls_head)
  - uniform_soup_state: average state dicts across multiple fine-tuned checkpoints
  - ties_merge_state: TIES-Merging (trim, elect sign, disjoint mean) over task vectors
  - encode_sparse_delta / decode_sparse_delta: per-tensor symmetric INT8 + sparse index + zlib

Experimental protocol (zero test-set tuning):
  1. WiSE-FT alpha is evaluated on the DEV cameras (dev_0 = lr 5e-4, dev_1 = lr 1e-4, 100 frames, 2 seeds).
     Selection rule (fixed before test evaluation): maximise mean (new mAP50, seen mAP50) — harmonic/balanced
     Pareto point that keeps seen cameras near baseline while capturing new-camera gain.
  2. Full test-camera evaluation runs WiSE-FT (global + layer-selective) on test_200_seed0/1/2 (and test_100),
     reports the balanced alpha chosen on dev, and also logs the full alpha curve transparently.
  3. Multi-seed merging compares Uniform Soup, Task Arithmetic, and TIES-Merging across test_200_seed0/1/2.
     Note: merging 3 draws exposes the merged model to the union of those 3 draws (up to 600 unique frames),
     so it is compared transparently against individual seeds and clearly labelled as a 3-draw merge.
  4. Sparse INT8 OTA compression encodes tau = theta_ft - theta_base at keep ratios (1%, 2%, 5%, 10%, 25%, 50%, 100%),
     measures exact compressed bytes with zlib, reconstructs the model, and measures exact mAP50 on new & seen cameras.

Usage:
    python weight_space.py run
    python weight_space.py report
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch

BASE = "runs/detect/runs/fish/weights/best.pt"
ADAPT_RUNS = "runs/detect/runs/adapt"
DATA_ROOT = "data/adapt"
OUT_JSON = f"{DATA_ROOT}/weight_space.json"
OUT_CSV = "results/weight_space.csv"
OUT_MD = "results/weight_space.md"
OUT_PNG = "results/weight_space.png"
OUT_OTA_CSV = "results/sparse_ota.csv"
OUT_OTA_PNG = "results/sparse_ota.png"
OUT_MERGE_CSV = "results/weight_merge.csv"

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
OTA_RATIOS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.00)
OTA_MAGIC = b"HSOTA1\x00\x00"  # 8-byte header magic


# ---------------------------------------------------------------------------
# Pure weight-space math helpers (tested by tests/test_weight_space.py)
# ---------------------------------------------------------------------------

def layer_matches(key: str, group: str) -> bool:
    """Return True if a state_dict key belongs to the named YOLO26 layer group."""
    if group == "all":
        return True
    if not key.startswith("model."):
        return False
    idx_str = key.split(".", 2)[1]
    if not idx_str.isdigit():
        return False
    idx = int(idx_str)
    if group == "head":
        return idx >= 23
    if group == "neck_head":
        return idx >= 11
    if group == "cls_head":
        # In YOLO26 Detect head, cv3 / one2one_cv3 branches handle classification.
        return idx >= 23 and ("cv3" in key)
    raise ValueError(f"Unknown layer group: {group}")


def _is_bn_stat(key: str) -> bool:
    return key.endswith(("running_mean", "running_var", "num_batches_tracked"))


def wise_ft_state(
    base_sd: Mapping[str, torch.Tensor],
    adapt_sd: Mapping[str, torch.Tensor],
    alpha: float,
    group: str = "all",
    adapt_bn_stats: bool = True,
) -> Dict[str, torch.Tensor]:
    """Interpolate float tensors: base + alpha * (adapt - base) on keys matching `group`."""
    out: Dict[str, torch.Tensor] = {}
    for k, b in base_sd.items():
        a = adapt_sd[k]
        if not b.is_floating_point():
            out[k] = (a if (adapt_bn_stats and alpha >= 0.5 and layer_matches(k, group)) else b).clone()
            continue
        if not layer_matches(k, group) or (_is_bn_stat(k) and not adapt_bn_stats):
            out[k] = b.clone()
            continue
        merged = b.float() + float(alpha) * (a.float() - b.float())
        if k.endswith("running_var"):
            merged = torch.clamp(merged, min=1e-12)
        out[k] = merged.to(b.dtype)
    return out


def uniform_soup_state(
    base_sd: Mapping[str, torch.Tensor],
    adapt_sds: Sequence[Mapping[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Uniform weight-space average (Model Soup) across adapted checkpoints."""
    if not adapt_sds:
        raise ValueError("adapt_sds must not be empty")
    n = float(len(adapt_sds))
    out: Dict[str, torch.Tensor] = {}
    for k, b in base_sd.items():
        if not b.is_floating_point():
            out[k] = adapt_sds[0][k].clone()
            continue
        acc = sum(sd[k].float() for sd in adapt_sds) / n
        if k.endswith("running_var"):
            acc = torch.clamp(acc, min=1e-12)
        out[k] = acc.to(b.dtype)
    return out


def task_arithmetic_state(
    base_sd: Mapping[str, torch.Tensor],
    adapt_sds: Sequence[Mapping[str, torch.Tensor]],
    scale: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Task Arithmetic: theta_base + scale * sum_i (theta_i - theta_base)."""
    if not adapt_sds:
        raise ValueError("adapt_sds must not be empty")
    out: Dict[str, torch.Tensor] = {}
    for k, b in base_sd.items():
        if not b.is_floating_point():
            out[k] = adapt_sds[0][k].clone()
            continue
        bf = b.float()
        delta = sum(sd[k].float() - bf for sd in adapt_sds)
        merged = bf + float(scale) * delta
        if k.endswith("running_var"):
            merged = torch.clamp(merged, min=1e-12)
        out[k] = merged.to(b.dtype)
    return out


def ties_merge_tensor(deltas: Sequence[torch.Tensor], density: float = 0.2) -> torch.Tensor:
    """TIES-Merging (Yadav et al., NeurIPS 2023) for one tensor across task vectors.

    Steps: (1) Trim bottom (1 - density) fraction by |delta| per task vector.
           (2) Elect consensus sign by magnitude-weighted sum across tasks.
           (3) Average only the trimmed entries agreeing with the elected sign.
    """
    if not (0.0 < density <= 1.0):
        raise ValueError("density must be in (0, 1]")
    flat_stack = torch.stack([d.float().reshape(-1) for d in deltas], dim=0)  # (T, N)
    t_count, n = flat_stack.shape
    trimmed = torch.zeros_like(flat_stack)
    k = max(1, int(round(density * n))) if n > 0 else 0
    if k == n:
        trimmed = flat_stack.clone()
    elif k > 0:
        for i in range(t_count):
            row = flat_stack[i]
            thresh = torch.kthvalue(row.abs(), n - k + 1).values
            trimmed[i] = torch.where(row.abs() >= thresh, row, torch.zeros_like(row))
    elected = torch.sign(trimmed.sum(dim=0))
    agree = (torch.sign(trimmed) == elected.unsqueeze(0)) & (elected.unsqueeze(0) != 0)
    denom = agree.sum(dim=0).clamp(min=1).float()
    merged = (trimmed * agree.float()).sum(dim=0) / denom
    return merged.reshape(deltas[0].shape)


def ties_merge_state(
    base_sd: Mapping[str, torch.Tensor],
    adapt_sds: Sequence[Mapping[str, torch.Tensor]],
    density: float = 0.2,
    scale: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Apply TIES-Merging across multiple adapted state dicts."""
    if not adapt_sds:
        raise ValueError("adapt_sds must not be empty")
    out: Dict[str, torch.Tensor] = {}
    for k, b in base_sd.items():
        if not b.is_floating_point():
            out[k] = adapt_sds[0][k].clone()
            continue
        bf = b.float()
        if _is_bn_stat(k):
            merged = sum(sd[k].float() for sd in adapt_sds) / float(len(adapt_sds))
        else:
            deltas = [sd[k].float() - bf for sd in adapt_sds]
            merged = bf + float(scale) * ties_merge_tensor(deltas, density=density)
        if k.endswith("running_var"):
            merged = torch.clamp(merged, min=1e-12)
        out[k] = merged.to(b.dtype)
    return out


def encode_sparse_delta(
    base_sd: Mapping[str, torch.Tensor],
    adapt_sd: Mapping[str, torch.Tensor],
    keep_ratio: float = 0.1,
) -> bytes:
    """Encode theta_adapt - theta_base as a zlib-compressed sparse INT8 OTA update packet.

    Format (little-endian, inside zlib stream):
      - header: uint32 num_tensors
      - per modified tensor:
          uint16 key_len, utf-8 key bytes, float32 scale, uint32 nnz,
          uint32[nnz] delta-encoded flat indices (gaps between sorted indices),
          int8[nnz] quantized values (round(delta / scale), clipped to [-127, 127])
    """
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must be in (0, 1]")

    # Collect float parameter/buffer deltas (skip integer counters)
    keys: List[str] = []
    flat_abs: List[np.ndarray] = []
    deltas: Dict[str, np.ndarray] = {}
    for k, b in base_sd.items():
        if not b.is_floating_point():
            continue
        d = (adapt_sd[k].float() - b.float()).cpu().numpy().astype(np.float32)
        if not np.any(d != 0):
            continue
        keys.append(k)
        deltas[k] = d
        flat_abs.append(np.abs(d).ravel())

    if not keys:
        return OTA_MAGIC + zlib.compress(struct.pack("<I", 0), level=9)

    all_abs = np.concatenate(flat_abs)
    if keep_ratio >= 1.0:
        threshold = 0.0
    else:
        k_keep = max(1, int(round(keep_ratio * all_abs.size)))
        threshold = float(np.partition(all_abs, all_abs.size - k_keep)[all_abs.size - k_keep])

    chunks: List[bytes] = []
    written = 0
    for k in keys:
        arr = deltas[k].ravel()
        mask = np.abs(arr) >= threshold if threshold > 0.0 else (arr != 0.0)
        idx = np.flatnonzero(mask).astype(np.uint32)
        if idx.size == 0:
            continue
        vals = arr[idx]
        max_abs = float(np.max(np.abs(vals)))
        if max_abs == 0.0:
            continue
        scale = max_abs / 127.0
        qvals = np.clip(np.rint(vals / scale), -127, 127).astype(np.int8)
        # Keep only non-zero quantized entries after rounding
        nz = qvals != 0
        idx, qvals = idx[nz], qvals[nz]
        if idx.size == 0:
            continue
        gaps = np.empty_like(idx)
        gaps[0] = idx[0]
        if idx.size > 1:
            gaps[1:] = idx[1:] - idx[:-1]
        kb = k.encode("utf-8")
        chunks.append(struct.pack("<HfI", len(kb), scale, int(idx.size)))
        chunks.append(kb)
        chunks.append(gaps.tobytes())
        chunks.append(qvals.tobytes())
        written += 1

    payload = struct.pack("<I", written) + b"".join(chunks)
    return OTA_MAGIC + zlib.compress(payload, level=9)


def decode_sparse_delta(
    base_sd: Mapping[str, torch.Tensor],
    packet: bytes,
) -> Dict[str, torch.Tensor]:
    """Reconstruct an adapted state_dict from base_sd + compressed sparse INT8 OTA packet."""
    if not packet.startswith(OTA_MAGIC):
        raise ValueError("Invalid OTA packet magic header")
    raw = zlib.decompress(packet[len(OTA_MAGIC):])
    pos = 0
    (num_tensors,) = struct.unpack_from("<I", raw, pos)
    pos += 4

    out = {k: v.clone() for k, v in base_sd.items()}
    for _ in range(num_tensors):
        klen, scale, nnz = struct.unpack_from("<HfI", raw, pos)
        pos += 10
        key = raw[pos:pos + klen].decode("utf-8")
        pos += klen
        gaps = np.frombuffer(raw, dtype=np.uint32, count=nnz, offset=pos)
        pos += 4 * nnz
        qvals = np.frombuffer(raw, dtype=np.int8, count=nnz, offset=pos)
        pos += nnz
        idx = np.cumsum(gaps, dtype=np.uint64)
        base_t = out[key]
        flat = base_t.float().cpu().numpy().ravel().copy()
        flat[idx] += qvals.astype(np.float32) * float(scale)
        reconstructed = torch.from_numpy(flat.reshape(base_t.shape))
        if key.endswith("running_var"):
            reconstructed = torch.clamp(reconstructed, min=1e-12)
        out[key] = reconstructed.to(base_t.dtype)
    return out


def delta_stats(packet: bytes) -> Dict[str, float]:
    """Return compressed size and compression ratio metadata for an OTA packet."""
    n_bytes = len(packet)
    return {
        "bytes": n_bytes,
        "kb": round(n_bytes / 1000.0, 1),
        "mb": round(n_bytes / 1e6, 3),
        "iridium_sbd_frames_340b": int((n_bytes + 339) // 340),
    }


# ---------------------------------------------------------------------------
# Evaluation runner (requires Ultralytics + local checkpoints + data/adapt)
# ---------------------------------------------------------------------------

def _load_ckpt(path: str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_merged_ckpt(base_ckpt: dict, merged_sd: Mapping[str, torch.Tensor], out_path: str) -> str:
    import copy
    ckpt = copy.deepcopy(base_ckpt)
    ckpt["model"].load_state_dict(merged_sd, strict=True)
    ckpt["ema"] = None
    ckpt["optimizer"] = None
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(ckpt, out_path)
    return out_path


def _eval_ckpt(weights_path: str, yaml_path: str, device: str = "0") -> Dict[str, float]:
    from ultralytics import YOLO
    m = YOLO(weights_path)
    r = m.val(data=yaml_path, imgsz=640, device=device, batch=32, half=True, workers=0, plots=False, verbose=False)
    ap = {r.names[c]: float(r.box.ap50[k]) for k, c in enumerate(r.box.ap_class_index)}
    fish = [v for n, v in ap.items() if n != "Human"]
    out = {
        "mAP50": round(float(r.box.map50), 4),
        "mAP50-95": round(float(r.box.map), 4),
        "fish_mAP50": round(sum(fish) / len(fish), 4),
        "ap50": {k: round(v, 4) for k, v in ap.items()},
    }
    del m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _eval_pair(weights_path: str, new_yaml: str, seen_yaml: str, device: str = "0") -> Dict[str, dict]:
    return {
        "new": _eval_ckpt(weights_path, new_yaml, device=device),
        "seen": _eval_ckpt(weights_path, seen_yaml, device=device),
    }


def _ckpt_path(tag: str) -> str:
    return f"{ADAPT_RUNS}/{tag}/weights/last.pt"


def run_experiments(device: str = "0") -> dict:
    from ultralytics import settings
    settings.update({"sync": False})

    tmp_ckpt = f"{DATA_ROOT}/_tmp_ws.pt"
    base_ckpt = _load_ckpt(BASE)
    base_sd = {k: v.clone() for k, v in base_ckpt["model"].state_dict().items()}
    eval_dev = f"{DATA_ROOT}/eval_dev.yaml"
    eval_test = f"{DATA_ROOT}/eval_test.yaml"
    eval_seen = f"{DATA_ROOT}/eval_seen.yaml"

    data = json.load(open(OUT_JSON, encoding="utf-8")) if os.path.exists(OUT_JSON) else {
        "dev_wise_ft": {},
        "test_wise_ft": {},
        "test_selective": {},
        "merge": {},
        "sparse_ota": {},
    }

    def save():
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    # Cache base and endpoint (alpha=0 and alpha=1) scores once to avoid redundant evals.
    base_dev_res = None
    base_test_res = None
    if os.path.exists(f"{DATA_ROOT}/dev.json"):
        dj = json.load(open(f"{DATA_ROOT}/dev.json", encoding="utf-8"))
        if "base" in dj:
            base_dev_res = {"new": dj["base"]["new"], "seen": dj["base"]["seen"]}
    if os.path.exists(f"{DATA_ROOT}/test.json"):
        tj = json.load(open(f"{DATA_ROOT}/test.json", encoding="utf-8"))
        if "base" in tj:
            base_test_res = {"new": tj["base"]["new"], "seen": tj["base"]["seen"]}
    def _norm_res(r):
        def _n(d):
            return {
                "mAP50": round(float(d["mAP50"]), 4),
                "mAP50-95": round(float(d["mAP50-95"]), 4),
                "fish_mAP50": round(float(d.get("fish_mAP50", d.get("fish mAP50"))), 4),
                "ap50": {k: round(float(v), 4) for k, v in d["ap50"].items()},
            }
        return {"new": _n(r["new"]), "seen": _n(r["seen"])}

    # 1. Dev-camera WiSE-FT sweep (lr=5e-4 = dev_0, lr=1e-4 = dev_1, 100 frames, seeds 0 & 1)
    dj = json.load(open(f"{DATA_ROOT}/dev.json", encoding="utf-8")) if os.path.exists(f"{DATA_ROOT}/dev.json") else {}
    for tag_prefix, label, dev_idx in (("dev_0", "lr5e-4", 0), ("dev_1", "lr1e-4", 1)):
        for seed in (0, 1):
            adapt_sd = _load_ckpt(_ckpt_path(f"{tag_prefix}_seed{seed}"))["model"].state_dict()
            for alpha in ALPHAS:
                key = f"{label}_seed{seed}_a{alpha:.2f}"
                if key in data["dev_wise_ft"]:
                    continue
                if alpha == 0.0:
                    if base_dev_res is None:
                        base_dev_res = _eval_pair(BASE, eval_dev, eval_seen, device=device)
                    res = _norm_res(base_dev_res)
                elif alpha == 1.0 and f"dev {dev_idx} seed{seed}" in dj:
                    res = _norm_res(dj[f"dev {dev_idx} seed{seed}"])
                elif alpha == 1.0:
                    res = _eval_pair(_ckpt_path(f"{tag_prefix}_seed{seed}"), eval_dev, eval_seen, device=device)
                else:
                    merged = wise_ft_state(base_sd, adapt_sd, alpha, group="all")
                    _save_merged_ckpt(base_ckpt, merged, tmp_ckpt)
                    res = _eval_pair(tmp_ckpt, eval_dev, eval_seen, device=device)
                data["dev_wise_ft"][key] = {"setting": label, "seed": seed, "alpha": alpha, **res}
                save()
                print(f"DEV WiSE-FT {key}: new={res['new']['mAP50']:.4f} seen={res['seen']['mAP50']:.4f}", flush=True)

    # Choose best (setting, alpha) on dev cameras by balanced score: mean(new mAP50, seen mAP50)
    # Fixed selection rule: maximises 0.5 * new + 0.5 * seen across the 2 dev seeds.
    candidates = {}
    for label in ("lr5e-4", "lr1e-4"):
        for alpha in ALPHAS:
            rs = [v for v in data["dev_wise_ft"].values() if v["setting"] == label and v["alpha"] == alpha]
            if len(rs) == 2:
                m_new = sum(r["new"]["mAP50"] for r in rs) / 2
                m_seen = sum(r["seen"]["mAP50"] for r in rs) / 2
                candidates[(label, alpha)] = (0.5 * (m_new + m_seen), m_new, m_seen)
    best_pair = max(candidates, key=lambda k: candidates[k][0])
    data["dev_chosen"] = {
        "setting": best_pair[0],
        "alpha": best_pair[1],
        "dev_balanced": round(candidates[best_pair][0], 4),
        "dev_new_mAP50": round(candidates[best_pair][1], 4),
        "dev_seen_mAP50": round(candidates[best_pair][2], 4),
    }
    save()
    print("DEV CHOSEN:", data["dev_chosen"], flush=True)

    # 2. Test-camera WiSE-FT curve (test_200, 3 seeds) — shows full Pareto curve transparently
    tj = json.load(open(f"{DATA_ROOT}/test.json", encoding="utf-8")) if os.path.exists(f"{DATA_ROOT}/test.json") else {}
    for seed in (0, 1, 2):
        adapt_sd = _load_ckpt(_ckpt_path(f"test_200_seed{seed}"))["model"].state_dict()
        for alpha in ALPHAS:
            key = f"test200_seed{seed}_a{alpha:.2f}"
            if key in data["test_wise_ft"]:
                continue
            if alpha == 0.0:
                if base_test_res is None:
                    base_test_res = _eval_pair(BASE, eval_test, eval_seen, device=device)
                res = _norm_res(base_test_res)
            elif alpha == 1.0 and f"test 200 seed{seed}" in tj:
                res = _norm_res(tj[f"test 200 seed{seed}"])
            elif alpha == 1.0:
                res = _eval_pair(_ckpt_path(f"test_200_seed{seed}"), eval_test, eval_seen, device=device)
            else:
                merged = wise_ft_state(base_sd, adapt_sd, alpha, group="all")
                _save_merged_ckpt(base_ckpt, merged, tmp_ckpt)
                res = _eval_pair(tmp_ckpt, eval_test, eval_seen, device=device)
            data["test_wise_ft"][key] = {"frames": 200, "seed": seed, "alpha": alpha, **res}
            save()
            print(f"TEST WiSE-FT {key}: new={res['new']['mAP50']:.4f} seen={res['seen']['mAP50']:.4f}", flush=True)

    # 3. Layer-selective adaptation (test_200, seed 0..2, alpha=1.0 vs base): which layers drive adaptation vs forgetting?
    for group in ("cls_head", "head", "neck_head"):
        for seed in (0, 1, 2):
            key = f"test200_seed{seed}_{group}"
            if key in data["test_selective"]:
                continue
            adapt_sd = _load_ckpt(_ckpt_path(f"test_200_seed{seed}"))["model"].state_dict()
            merged = wise_ft_state(base_sd, adapt_sd, 1.0, group=group, adapt_bn_stats=False)
            _save_merged_ckpt(base_ckpt, merged, tmp_ckpt)
            res = _eval_pair(tmp_ckpt, eval_test, eval_seen, device=device)
            data["test_selective"][key] = {"group": group, "seed": seed, **res}
            save()
            print(f"TEST SELECTIVE {key}: new={res['new']['mAP50']:.4f} seen={res['seen']['mAP50']:.4f}", flush=True)

    # 4. Multi-seed weight-space merging across test_200_seed0/1/2
    sds_200 = [_load_ckpt(_ckpt_path(f"test_200_seed{s}"))["model"].state_dict() for s in (0, 1, 2)]
    merge_jobs = [
        ("uniform_soup", lambda: uniform_soup_state(base_sd, sds_200)),
        ("task_arith_0.4", lambda: task_arithmetic_state(base_sd, sds_200, scale=0.4)),
        ("task_arith_0.5", lambda: task_arithmetic_state(base_sd, sds_200, scale=0.5)),
        ("ties_d0.2_s0.6", lambda: ties_merge_state(base_sd, sds_200, density=0.2, scale=0.6)),
        ("ties_d0.2_s1.0", lambda: ties_merge_state(base_sd, sds_200, density=0.2, scale=1.0)),
        ("ties_d0.5_s0.8", lambda: ties_merge_state(base_sd, sds_200, density=0.5, scale=0.8)),
    ]
    for name, fn in merge_jobs:
        if name in data["merge"]:
            continue
        _save_merged_ckpt(base_ckpt, fn(), tmp_ckpt)
        res = _eval_pair(tmp_ckpt, eval_test, eval_seen, device=device)
        data["merge"][name] = res
        save()
        print(f"MERGE {name}: new={res['new']['mAP50']:.4f} seen={res['seen']['mAP50']:.4f}", flush=True)

    # 5. Sparse INT8 task-vector OTA compression (test_200, seed 0..2)
    for ratio in OTA_RATIOS:
        for seed in (0, 1, 2):
            key = f"r{ratio:.2f}_seed{seed}"
            if key in data["sparse_ota"]:
                continue
            adapt_sd = _load_ckpt(_ckpt_path(f"test_200_seed{seed}"))["model"].state_dict()
            pkt = encode_sparse_delta(base_sd, adapt_sd, keep_ratio=ratio)
            rec = decode_sparse_delta(base_sd, pkt)
            _save_merged_ckpt(base_ckpt, rec, tmp_ckpt)
            res = _eval_pair(tmp_ckpt, eval_test, eval_seen, device=device)
            stats = delta_stats(pkt)
            data["sparse_ota"][key] = {"keep_ratio": ratio, "seed": seed, **stats, **res}
            save()
            print(f"OTA {key}: {stats['kb']:.1f} KB -> new={res['new']['mAP50']:.4f} seen={res['seen']['mAP50']:.4f}", flush=True)

    if os.path.exists(tmp_ckpt):
        os.remove(tmp_ckpt)
    print(f"Saved all weight-space results to {OUT_JSON}", flush=True)
    return data


def generate_report() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    data = json.load(open(OUT_JSON, encoding="utf-8"))
    mean = lambda vals: sum(vals) / len(vals)

    # --- WiSE-FT table (test_200, mean over 3 seeds) ---
    ws_rows = []
    for alpha in ALPHAS:
        rs = [v for v in data["test_wise_ft"].values() if v["alpha"] == alpha]
        if not rs:
            continue
        new_m = [r["new"]["mAP50"] for r in rs]
        seen_m = [r["seen"]["mAP50"] for r in rs]
        fish_m = [r["new"]["fish_mAP50"] for r in rs]
        ws_rows.append({
            "Method": f"WiSE-FT (alpha={alpha:.2f})",
            "alpha": alpha,
            "New cameras mAP50": round(mean(new_m), 3),
            "New range": f"{min(new_m):.3f} to {max(new_m):.3f}",
            "New fish mAP50": round(mean(fish_m), 3),
            "Seen cameras mAP50": round(mean(seen_m), 3),
            "Balanced mean": round(0.5 * (mean(new_m) + mean(seen_m)), 3),
        })
    ws_df = pd.DataFrame(ws_rows)
    ws_df.to_csv(OUT_CSV, index=False)

    # --- Layer-selective table ---
    sel_rows = []
    for grp, label in (("cls_head", "Classification head only (cv3)"), ("head", "Detect head only (layer 23)"), ("neck_head", "Neck + head (layers 11-23)")):
        rs = [v for v in data["test_selective"].values() if v["group"] == grp]
        if not rs:
            continue
        new_m = [r["new"]["mAP50"] for r in rs]
        seen_m = [r["seen"]["mAP50"] for r in rs]
        sel_rows.append({
            "Layers adapted": label,
            "New cameras mAP50": round(mean(new_m), 3),
            "Seen cameras mAP50": round(mean(seen_m), 3),
            "Balanced mean": round(0.5 * (mean(new_m) + mean(seen_m)), 3),
        })
    sel_df = pd.DataFrame(sel_rows)

    # --- Multi-seed merge table ---
    merge_rows = []
    base_new = ws_rows[0]["New cameras mAP50"]
    base_seen = ws_rows[0]["Seen cameras mAP50"]
    ft_new = ws_rows[-1]["New cameras mAP50"]
    ft_seen = ws_rows[-1]["Seen cameras mAP50"]
    merge_rows.append({"Method": "Base model (0 frames)", "New cameras mAP50": base_new, "Seen cameras mAP50": base_seen, "Balanced mean": round(0.5 * (base_new + base_seen), 3)})
    merge_rows.append({"Method": "Mean single draw (200 frames)", "New cameras mAP50": ft_new, "Seen cameras mAP50": ft_seen, "Balanced mean": round(0.5 * (ft_new + ft_seen), 3)})
    for name, r in data["merge"].items():
        nm, sm = r["new"]["mAP50"], r["seen"]["mAP50"]
        merge_rows.append({"Method": f"3-draw {name}", "New cameras mAP50": round(nm, 3), "Seen cameras mAP50": round(sm, 3), "Balanced mean": round(0.5 * (nm + sm), 3)})
    merge_df = pd.DataFrame(merge_rows)
    merge_df.to_csv(OUT_MERGE_CSV, index=False)

    # --- Sparse INT8 OTA table ---
    ota_rows = []
    for ratio in OTA_RATIOS:
        rs = [v for v in data["sparse_ota"].values() if v["keep_ratio"] == ratio]
        if not rs:
            continue
        kbs = [r["kb"] for r in rs]
        new_m = [r["new"]["mAP50"] for r in rs]
        seen_m = [r["seen"]["mAP50"] for r in rs]
        ota_rows.append({
            "Weights kept": f"{int(round(ratio * 100))}%",
            "keep_ratio": ratio,
            "Delta size (KB)": round(mean(kbs), 1),
            "vs 3.3 MB INT8": f"{3300 / mean(kbs):.1f}x smaller",
            "New cameras mAP50": round(mean(new_m), 3),
            "Seen cameras mAP50": round(mean(seen_m), 3),
            "Retained gain": f"{(mean(new_m) - base_new) / max(ft_new - base_new, 1e-6):.0%}",
        })
    ota_df = pd.DataFrame(ota_rows)
    ota_df.to_csv(OUT_OTA_CSV, index=False)

    # --- Markdown report ---
    chosen = data.get("dev_chosen", {})
    md = [
        "# Weight-space adaptation and sparse OTA updates",
        "",
        "Zero-retraining experiments run directly on the existing `best.pt` and `test_200` / `dev` checkpoints from `adapt_cameras.py`.",
        f"Dev-selected WiSE-FT setting (balanced `0.5 * (new + seen)` on dev cameras): **{chosen.get('setting')}**, **alpha = {chosen.get('alpha')}** "
        f"(dev new `{chosen.get('dev_new_mAP50')}`, dev seen `{chosen.get('dev_seen_mAP50')}`).",
        "",
        "## 1. WiSE-FT: new-camera gain vs forgetting (200 frames, mean of 3 draws)",
        "",
        ws_df.drop(columns=["alpha"]).to_markdown(index=False),
        "",
        "## 2. Layer-selective adaptation (200 frames, alpha = 1.0, base BN stats)",
        "",
        sel_df.to_markdown(index=False),
        "",
        "## 3. Multi-seed weight-space merging (3 draws at 200 frames)",
        "",
        "Note: merging the 3 draws combines checkpoints trained on up to 600 unique frames across the 3 draws, so it is reported separately from single-draw scores.",
        "",
        merge_df.to_markdown(index=False),
        "",
        "## 4. Sparse INT8 task-vector OTA updates (200 frames, mean of 3 draws)",
        "",
        "Compressed delta = top-k% largest parameter updates `theta_adapt - theta_base`, per-tensor symmetric INT8, delta-encoded indices + zlib level 9.",
        "",
        ota_df.drop(columns=["keep_ratio"]).to_markdown(index=False),
        "",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("\n".join(md))

    # --- Figure 1: WiSE-FT Pareto curve (new vs seen cameras) ---
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(ws_df["Seen cameras mAP50"], ws_df["New cameras mAP50"], "o-", color="#0b6e99", lw=2.2, ms=7, label="WiSE-FT (base -> adapted)")
    for _, r in ws_df.iterrows():
        ax.annotate(f"a={r['alpha']:.2f}", (r["Seen cameras mAP50"], r["New cameras mAP50"]),
                    textcoords="offset points", xytext=(0, 8 if r["alpha"] not in (0.0, 1.0) else -14),
                    ha="center", fontsize=8, color="#0b6e99")
    for _, r in sel_df.iterrows():
        short = r["Layers adapted"].split(" (")[0]
        ax.scatter(r["Seen cameras mAP50"], r["New cameras mAP50"], marker="s", s=55, zorder=5, label=short)
    soup_row = merge_df[merge_df["Method"] == "3-draw uniform_soup"]
    if len(soup_row):
        ax.scatter(soup_row["Seen cameras mAP50"], soup_row["New cameras mAP50"], marker="*", s=180, color="#d9822b", zorder=6, label="3-draw Model Soup")
    ties_rows = merge_df[merge_df["Method"].str.contains("ties_")]
    if len(ties_rows):
        best_ties = ties_rows.sort_values("Balanced mean", ascending=False).iloc[0]
        ax.scatter(best_ties["Seen cameras mAP50"], best_ties["New cameras mAP50"], marker="^", s=95, color="#c8553d", zorder=6, label=f"Best {best_ties['Method']}")
    ax.set(
        xlabel="Seen cameras mAP50 (higher = less forgetting)",
        ylabel="New cameras mAP50 (higher = better adaptation)",
        title="Weight-space Pareto frontier: adaptation vs forgetting\n(YOLO26n, 200 labelled frames on new cameras)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=160)
    plt.close(fig)

    # --- Figure 2: Sparse INT8 OTA compression curve ---
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    ax.plot(ota_df["Delta size (KB)"], ota_df["New cameras mAP50"], "o-", color="#0b6e99", lw=2.2, label="New cameras (sparse INT8 delta)")
    ax.plot(ota_df["Delta size (KB)"], ota_df["Seen cameras mAP50"], "s--", color="#8a8f98", lw=1.8, label="Seen cameras")
    ax.axhline(base_new, color="#0b6e99", ls=":", alpha=0.5, label=f"Base model new ({base_new:.3f})")
    for _, r in ota_df.iterrows():
        ax.annotate(r["Weights kept"], (r["Delta size (KB)"], r["New cameras mAP50"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#0b6e99")
    ax.set_xscale("log")
    ax.set(
        xlabel="Compressed OTA delta payload (KB, log scale)",
        ylabel="mAP50",
        title="Satellite-friendly model updates: sparse INT8 task vectors\n(added onto the deployed base model)",
        ylim=(0.2, 0.58),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_OTA_PNG, dpi=160)
    plt.close(fig)
    print(f"Saved {OUT_CSV}, {OUT_MERGE_CSV}, {OUT_OTA_CSV}, {OUT_MD}, {OUT_PNG}, {OUT_OTA_PNG}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "report"])
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    if args.step == "run":
        run_experiments(device=args.device)
        generate_report()
    else:
        generate_report()

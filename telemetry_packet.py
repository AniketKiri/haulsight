"""Vessel telemetry fusion, compact Iridium SBD packetisation, and store-and-forward queueing.

Models the communication constraints of a real marine edge gateway (such as hybrid Iridium
satellite + cellular gateways on inshore/offshore fishing vessels):
  - Iridium Short Burst Data (SBD) mobile-originated messages are capped at 340 bytes.
  - Satellite links are expensive and intermittent; LTE/cellular is only available inshore.
  - A compact binary catch-event record fits inside a single 340-byte SBD frame, while
    flagged review clips wait in an offline store-and-forward queue until a cheaper link is up.

This module is pure Python (stdlib only) with zero side effects on import.
"""
from __future__ import annotations

import csv
import json
import math
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

SBD_MAX_BYTES = 340
PACKET_MAGIC = b"HS"   # 2-byte magic
PACKET_VERSION = 1

DEFAULT_CLASSES = (
    "Human",
    "Albacore",
    "Yellowfin tuna",
    "Opah",
    "Bigeye tuna",
    "Mahi mahi",
    "OTHER",
)


@dataclass(frozen=True)
class TelemetryPoint:
    t_seconds: float
    hauling: int
    lat: Optional[float] = None
    lon: Optional[float] = None
    speed_knots: Optional[float] = None
    heading_deg: Optional[float] = None
    in_mpa: Optional[int] = None


@dataclass
class EventTelemetrySummary:
    hauling_frames_ratio: float
    lat_start: Optional[float] = None
    lon_start: Optional[float] = None
    lat_end: Optional[float] = None
    lon_end: Optional[float] = None
    mean_speed_knots: Optional[float] = None
    max_speed_knots: Optional[float] = None
    mean_heading_deg: Optional[float] = None
    in_mpa_any: Optional[bool] = None
    extra: Dict[str, object] = field(default_factory=dict)


def load_telemetry_csv(path: str) -> List[TelemetryPoint]:
    """Load sensor CSV. Required columns: t_seconds, hauling.
    Optional columns: lat, lon, speed_knots, heading_deg, in_mpa.
    """
    points: List[TelemetryPoint] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for r in reader:
            def opt_float(col: str) -> Optional[float]:
                v = r.get(col)
                return float(v) if v not in (None, "") else None

            def opt_int(col: str) -> Optional[int]:
                v = r.get(col)
                return int(v) if v not in (None, "") else None

            points.append(
                TelemetryPoint(
                    t_seconds=float(r["t_seconds"]),
                    hauling=int(r["hauling"]),
                    lat=opt_float("lat"),
                    lon=opt_float("lon"),
                    speed_knots=opt_float("speed_knots"),
                    heading_deg=opt_float("heading_deg"),
                    in_mpa=opt_int("in_mpa"),
                )
            )
    points.sort(key=lambda p: p.t_seconds)
    return points


def telemetry_at(points: Sequence[TelemetryPoint], t: float) -> Optional[TelemetryPoint]:
    """Zero-order hold lookup: returns the latest telemetry row with t_seconds <= t."""
    chosen: Optional[TelemetryPoint] = None
    for p in points:
        if p.t_seconds <= t:
            chosen = p
        else:
            break
    return chosen


def summarise_telemetry(points: Sequence[TelemetryPoint]) -> Optional[Dict[str, object]]:
    """Aggregate hauling-window telemetry into a compact dictionary for event.json."""
    if not points:
        return None
    active = [p for p in points if p.hauling] or list(points)
    lats = [p.lat for p in active if p.lat is not None]
    lons = [p.lon for p in active if p.lon is not None]
    speeds = [p.speed_knots for p in active if p.speed_knots is not None]
    headings = [p.heading_deg for p in active if p.heading_deg is not None]
    mpas = [p.in_mpa for p in active if p.in_mpa is not None]

    out: Dict[str, object] = {
        "samples": len(points),
        "hauling_samples": sum(1 for p in points if p.hauling),
    }
    if lats and lons:
        out["start_lat_lon"] = [round(lats[0], 5), round(lons[0], 5)]
        out["end_lat_lon"] = [round(lats[-1], 5), round(lons[-1], 5)]
    if speeds:
        out["mean_speed_knots"] = round(sum(speeds) / len(speeds), 2)
        out["max_speed_knots"] = round(max(speeds), 2)
    if headings:
        # Circular mean for headings in degrees
        sin_m = sum(math.sin(math.radians(h)) for h in headings) / len(headings)
        cos_m = sum(math.cos(math.radians(h)) for h in headings) / len(headings)
        out["mean_heading_deg"] = round(math.degrees(math.atan2(sin_m, cos_m)) % 360.0, 1) % 360.0
    if mpas:
        out["in_mpa_any"] = any(bool(x) for x in mpas)
    return out


# ---------------------------------------------------------------------------
# Compact binary Iridium SBD packet format (<= 340 bytes target)
# ---------------------------------------------------------------------------
# Header (24 bytes):
#   2s  magic ("HS")
#   B   version (1)
#   B   flags (bit0 = has_lat_lon, bit1 = in_mpa_any, bit2 = has_review_items)
#   I   unix_ts_s (or 0 if omitted)
#   H   haul_duration_ds (tenths of a second, uint16)
#   H   people_blurred (uint16)
#   i   lat_e6 (int32, degrees * 1e6)
#   i   lon_e6 (int32, degrees * 1e6)
#   B   vessel_id_len (uint8) + UTF-8 bytes
#   B   n_species (uint8) + n_species * (B class_id, H count)
#   B   n_review (uint8)  + n_review  * (B class_id, B mean_conf_u8, B agreement_u8, B reason_bits)
#                                        reason_bits: bit0 = low confidence, bit1 = species uncertain

REASON_LOW_CONF = 1
REASON_SPECIES_FLIP = 2


def encode_sbd_packet(
    event: Mapping[str, object],
    classes: Sequence[str] = DEFAULT_CLASSES,
    unix_ts: int = 0,
) -> bytes:
    """Pack a HaulSight event dict into a compact binary payload suitable for Iridium SBD."""
    cid = {name: i for i, name in enumerate(classes)}
    vessel = str(event.get("vessel_id", "UNKNOWN")).encode("utf-8")[:32]
    haul_win = event.get("haul_window_s")
    if isinstance(haul_win, (list, tuple)) and len(haul_win) == 2:
        dur_ds = max(0, min(65535, int(round((float(haul_win[1]) - float(haul_win[0])) * 10))))
    else:
        dur_ds = 0
    blurred = max(0, min(65535, int(event.get("people_blurred_detections", 0))))

    tel = event.get("telemetry") if isinstance(event.get("telemetry"), dict) else {}
    lat_lon = tel.get("start_lat_lon")
    has_ll = isinstance(lat_lon, (list, tuple)) and len(lat_lon) == 2
    lat_e6 = int(round(float(lat_lon[0]) * 1e6)) if has_ll else 0
    lon_e6 = int(round(float(lat_lon[1]) * 1e6)) if has_ll else 0
    in_mpa = bool(tel.get("in_mpa_any", False))

    catch = event.get("catch_counts") if isinstance(event.get("catch_counts"), dict) else {}
    review = event.get("items_for_review") if isinstance(event.get("items_for_review"), list) else []

    flags = (1 if has_ll else 0) | (2 if in_mpa else 0) | (4 if review else 0)
    parts: List[bytes] = [
        struct.pack("<2sBBIHHiiB", PACKET_MAGIC, PACKET_VERSION, flags, int(unix_ts) & 0xFFFFFFFF,
                    dur_ds, blurred, lat_e6, lon_e6, len(vessel)),
        vessel,
        struct.pack("<B", len(catch)),
    ]
    for label, count in catch.items():
        if label not in cid:
            raise ValueError(f"Unknown species label {label!r}; add to classes tuple.")
        parts.append(struct.pack("<BH", cid[label], max(0, min(65535, int(count)))))

    parts.append(struct.pack("<B", min(255, len(review))))
    for item in review[:255]:
        label = str(item.get("label", "OTHER"))
        if label not in cid:
            raise ValueError(f"Unknown review label {label!r}")
        conf_u8 = max(0, min(255, int(round(float(item.get("mean_conf", 0.0)) * 255))))
        agr_u8 = max(0, min(255, int(round(float(item.get("label_agreement", 0.0)) * 255))))
        why = item.get("why", [])
        rbits = (REASON_LOW_CONF if "low confidence" in why else 0) | (
            REASON_SPECIES_FLIP if "species uncertain across frames" in why else 0
        )
        parts.append(struct.pack("<BBBB", cid[label], conf_u8, agr_u8, rbits))
    return b"".join(parts)


def decode_sbd_packet(
    packet: bytes,
    classes: Sequence[str] = DEFAULT_CLASSES,
) -> Dict[str, object]:
    """Decode a compact binary HaulSight SBD payload back into structured fields."""
    hdr_fmt = "<2sBBIHHiiB"
    hdr_size = struct.calcsize(hdr_fmt)
    if len(packet) < hdr_size:
        raise ValueError("Packet too short")
    magic, version, flags, unix_ts, dur_ds, blurred, lat_e6, lon_e6, vlen = struct.unpack_from(hdr_fmt, packet, 0)
    if magic != PACKET_MAGIC or version != PACKET_VERSION:
        raise ValueError(f"Unsupported packet header: magic={magic!r}, version={version}")
    pos = hdr_size
    vessel = packet[pos:pos + vlen].decode("utf-8")
    pos += vlen
    (n_species,) = struct.unpack_from("<B", packet, pos)
    pos += 1
    catch: Dict[str, int] = {}
    for _ in range(n_species):
        c_idx, count = struct.unpack_from("<BH", packet, pos)
        pos += 3
        catch[classes[c_idx]] = count
    (n_review,) = struct.unpack_from("<B", packet, pos)
    pos += 1
    review: List[Dict[str, object]] = []
    for _ in range(n_review):
        c_idx, conf_u8, agr_u8, rbits = struct.unpack_from("<BBBB", packet, pos)
        pos += 4
        why: List[str] = []
        if rbits & REASON_LOW_CONF:
            why.append("low confidence")
        if rbits & REASON_SPECIES_FLIP:
            why.append("species uncertain across frames")
        review.append({
            "label": classes[c_idx],
            "mean_conf": round(conf_u8 / 255.0, 2),
            "label_agreement": round(agr_u8 / 255.0, 2),
            "why": why,
        })
    if pos != len(packet):
        raise ValueError(f"Trailing bytes in packet: consumed {pos} of {len(packet)}")
    out: Dict[str, object] = {
        "version": version,
        "vessel_id": vessel,
        "unix_ts": unix_ts,
        "haul_duration_s": round(dur_ds / 10.0, 1),
        "people_blurred_detections": blurred,
        "catch_counts": catch,
        "items_for_review": review,
    }
    if flags & 1:
        out["telemetry"] = {
            "start_lat_lon": [round(lat_e6 / 1e6, 6), round(lon_e6 / 1e6, 6)],
            "in_mpa_any": bool(flags & 2),
        }
    return out


def split_sbd_frames(payload: bytes, max_bytes: int = SBD_MAX_BYTES) -> List[bytes]:
    """Split an arbitrary payload into chunks respecting the Iridium SBD MTU."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    return [payload[i:i + max_bytes] for i in range(0, len(payload), max_bytes)] or [b""]


def enqueue_event(queue_dir: str, event: Mapping[str, object], sbd_packet: bytes, priority: str = "normal") -> str:
    """Append an event to an offline store-and-forward JSONL queue for delayed satellite/LTE sync."""
    os.makedirs(queue_dir, exist_ok=True)
    qpath = Path(queue_dir) / "outbox.jsonl"
    record = {
        "queued_at_unix": int(time.time()),
        "priority": priority,
        "status": "pending",
        "sbd_bytes": len(sbd_packet),
        "sbd_hex": sbd_packet.hex(),
        "event": event,
    }
    with open(qpath, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return str(qpath)

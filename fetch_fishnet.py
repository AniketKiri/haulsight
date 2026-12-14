"""Download only the Fishnet v1.0.0 images you need, without fetching the full 36 GB zip.

The image archive is on a public S3 bucket that accepts HTTP range requests, so this reads the
zip's index and then pulls single files. The index is cached in data/ after the first run.

Fishnet is licensed CC BY-SA 4.0 (The Nature Conservancy, https://www.fishnet.ai/download).
Images go under data/, which is git-ignored. Do not commit them.

Example:
    python fetch_fishnet.py --ids data/subset_ids.txt --out data/fishnet_images
"""
import argparse, io, os, pickle, struct, threading, time, zipfile, zlib
from concurrent.futures import ThreadPoolExecutor
import requests

URL = "https://fishnet-data.s3-us-west-1.amazonaws.com/foid_images_v100.zip"
local = threading.local()


def get(start, end):
    """Bytes start..end inclusive, with retries."""
    if not hasattr(local, "s"): local.s = requests.Session()
    for attempt in range(6):
        try:
            r = local.s.get(URL, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == end - start + 1: return r.content
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not read bytes {start}-{end}")


class Remote(io.RawIOBase):
    """Just enough of a file for zipfile to read the central directory."""
    def __init__(self): self.n = int(requests.head(URL, timeout=60).headers["Content-Length"]); self.p = 0
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o if w == 0 else (self.p + o if w == 1 else self.n + o); return self.p
    def read(self, k=-1):
        k = self.n - self.p if k < 0 else min(k, self.n - self.p)
        if k <= 0: return b""
        d = get(self.p, self.p + k - 1); self.p += k; return d


def load_index(cache="data/foid_images_v100_index.pkl"):
    """{image id: (file name, header offset, compressed size, method, crc)}"""
    if os.path.exists(cache): return pickle.load(open(cache, "rb"))
    idx = {}
    for i in zipfile.ZipFile(Remote()).infolist():
        base = os.path.basename(i.filename)
        if base.lower().endswith((".jpg", ".jpeg", ".png")) and not i.filename.startswith("__MACOSX"):
            idx[os.path.splitext(base)[0]] = (base, i.header_offset, i.compress_size, i.compress_type, i.CRC)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    pickle.dump(idx, open(cache, "wb"))
    return idx


def fetch(entry, out):
    base, off, csize, method, crc = entry
    dst = os.path.join(out, base)
    if os.path.exists(dst): return
    raw = get(off, off + 30 + 1024 + csize)          # header, its name and extra field, then the data
    if raw[:4] != b"PK\x03\x04": raise RuntimeError(f"Bad zip header for {base}")
    nlen, elen = struct.unpack("<HH", raw[26:30])
    data = raw[30 + nlen + elen: 30 + nlen + elen + csize]
    if method == zipfile.ZIP_DEFLATED: data = zlib.decompress(data, -15)
    if zlib.crc32(data) != crc: raise RuntimeError(f"Checksum mismatch for {base}")
    with open(dst + ".part", "wb") as f: f.write(data)
    os.replace(dst + ".part", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="text file with one img_id per line")
    ap.add_argument("--out", default="data/fishnet_images")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = load_index()
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    todo = [idx[i] for i in ids if i in idx]
    print(f"{len(idx)} images in archive; {len(todo)} of {len(ids)} requested ids found, "
          f"{sum(e[2] for e in todo)/1e9:.2f} GB", flush=True)
    failed = []
    def job(e):
        try: fetch(e, a.out)
        except Exception as ex: failed.append((e[0], str(ex)))
    with ThreadPoolExecutor(a.workers) as ex:
        for n, _ in enumerate(ex.map(job, todo), 1):
            if n % 1000 == 0: print(f"{n}/{len(todo)}", flush=True)
    print(f"Done, {len(failed)} failed"); [print(*f) for f in failed[:10]]
    if failed: raise SystemExit(1)

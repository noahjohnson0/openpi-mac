"""Download a public openpi checkpoint from gs://openpi-assets over HTTPS (no gcloud, no credentials).

Lists every object under the prefix with the GCS JSON API, downloads each with curl (resumable,
retried), and checks sizes and MD5 hashes against the listing.

  python scripts/fetch_openpi_assets.py checkpoints/pi05_libero ~/.cache/openpi-mac/pi05_libero_jax

The object `checkpoints/pi05_libero/params/...` lands in `<out>/params/...`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.parse
import urllib.request

BUCKET = "openpi-assets"
API = "https://storage.googleapis.com/storage/v1/b/{bucket}/o?prefix={prefix}&fields=items(name,size,md5Hash),nextPageToken"
MEDIA = "https://storage.googleapis.com/{bucket}/{name}"


def list_objects(bucket: str, prefix: str) -> list[dict]:
    items, token = [], None
    while True:
        url = API.format(bucket=bucket, prefix=urllib.parse.quote(prefix, safe=""))
        if token:
            url += "&pageToken=" + urllib.parse.quote(token)
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        items += page.get("items", [])
        token = page.get("nextPageToken")
        if not token:
            return items


def md5_b64(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", help="object prefix inside the bucket, e.g. checkpoints/pi05_libero")
    ap.add_argument("out", help="local directory")
    ap.add_argument("--bucket", default=BUCKET)
    ap.add_argument("--no-md5", action="store_true", help="skip the MD5 check (size is always checked)")
    args = ap.parse_args()

    prefix = args.prefix.rstrip("/") + "/"
    out = Path(args.out).expanduser()
    objs = list_objects(args.bucket, prefix)
    if not objs:
        raise SystemExit(f"no objects under gs://{args.bucket}/{prefix}")
    total = sum(int(o["size"]) for o in objs)
    print(f"{len(objs)} objects, {total / 1e9:.2f} GB under gs://{args.bucket}/{prefix}", flush=True)
    bad = []
    for o in objs:
        dst = out / o["name"][len(prefix):]
        size = int(o["size"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not (dst.exists() and dst.stat().st_size == size):
            url = MEDIA.format(bucket=args.bucket, name=urllib.parse.quote(o["name"]))
            cmd = ["curl", "-fsSL", "--retry", "10", "--retry-all-errors", "-C", "-", "-o", str(dst), url]
            subprocess.run(cmd, check=True)
        if dst.stat().st_size != size:
            bad.append(f"{dst}: size {dst.stat().st_size} != {size}")
            continue
        if not args.no_md5 and "md5Hash" in o and md5_b64(dst) != o["md5Hash"]:
            bad.append(f"{dst}: md5 mismatch")
            continue
        print(f"ok {dst.relative_to(out)} {size}", flush=True)
    if bad:
        raise SystemExit("failed:\n" + "\n".join(bad))
    print(f"done: {out}")


if __name__ == "__main__":
    main()

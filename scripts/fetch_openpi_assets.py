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
import tempfile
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


def destination(root: Path, suffix: str) -> Path:
    relative = Path(suffix)
    if not suffix or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("invalid object path")
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()) or target == root.resolve():
        raise ValueError("object path outside destination")
    return target


def download(bucket, obj, dst, check_md5):
    def valid(path):
        return (path.is_file() and path.stat().st_size == int(obj["size"])
                and (not check_md5 or not obj.get("md5Hash") or md5_b64(path) == obj["md5Hash"]))

    if valid(dst):
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        partial = Path(tmp) / "download"
        url = MEDIA.format(bucket=bucket, name=urllib.parse.quote(obj["name"]))
        subprocess.run(["curl", "-fsSL", "--retry", "10", "--retry-all-errors", "-o", str(partial), url], check=True)
        if not valid(partial):
            raise ValueError(f"size or checksum mismatch: {dst}")
        partial.replace(dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefix", help="object prefix inside the bucket, e.g. checkpoints/pi05_libero")
    ap.add_argument("out", help="local directory")
    ap.add_argument("--bucket", default=BUCKET)
    ap.add_argument("--no-md5", action="store_true", help="skip the MD5 check (size is always checked)")
    ap.add_argument("--object", action="store_true", help="fetch one exact object into the output directory")
    args = ap.parse_args()

    prefix = args.prefix if args.object else args.prefix.rstrip("/") + "/"
    out = Path(args.out).expanduser()
    if args.object:
        url = (f"https://storage.googleapis.com/storage/v1/b/{args.bucket}/o/"
               f"{urllib.parse.quote(prefix, safe='')}?fields=name,size,md5Hash")
        with urllib.request.urlopen(url, timeout=60) as response:
            objs = [json.load(response)]
    else:
        objs = list_objects(args.bucket, prefix)
    if not objs:
        raise SystemExit(f"no objects under gs://{args.bucket}/{prefix}")
    total = sum(int(o["size"]) for o in objs)
    print(f"{len(objs)} objects, {total / 1e9:.2f} GB under gs://{args.bucket}/{prefix}", flush=True)
    for obj in objs:
        if obj["name"].endswith("/"):
            continue
        if not obj["name"].startswith(prefix):
            raise ValueError("unexpected object outside requested prefix")
        suffix = Path(prefix).name if args.object else obj["name"].removeprefix(prefix)
        dst = destination(out, suffix)
        download(args.bucket, obj, dst, not args.no_md5)
        print(f"ok {suffix} {obj['size']}", flush=True)
    print(f"done: {out}")


if __name__ == "__main__":
    main()

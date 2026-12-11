"""Tile LIBERO rollout videos into one labelled grid video (MP4, optionally GIF).

The rollout videos are the ones examples/libero/main.py writes (agent-view camera, 224x224, 10 fps).
Each clip gets its task as a caption; clips that end early hold their last frame until the
longest one finishes. Needs ffmpeg on PATH and Pillow.

  uv run python scripts/rollout_grid.py out.mp4 a.mp4 b.mp4 c.mp4 d.mp4 --cols 2 --scale 2 --gif out.gif
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import textwrap

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont


def read_frames(path: pathlib.Path) -> np.ndarray:
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    w, h = map(int, probe.stdout.strip().split(","))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def caption(path: pathlib.Path) -> str:
    name = re.sub(r"^rollout_|_(success|failure)(_ep[0-9]+)?$", "", path.stem)
    return name.replace("_", " ")


def font(size: int) -> ImageFont.ImageFont:
    for f in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("clips", type=pathlib.Path, nargs="+")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--scale", type=int, default=2, help="integer upscale of each 224px clip")
    ap.add_argument("--fps", type=int, default=10, help="LIBERO's videos are written at 10 fps")
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed-up over the 10 fps file; LIBERO controls at 20 Hz, so 2 = simulated real time")
    ap.add_argument("--hold", type=float, default=1.5, help="seconds to hold the final frame")
    ap.add_argument("--gif", type=pathlib.Path, help="also write a GIF (half size, 12 fps)")
    args = ap.parse_args()

    clips = [read_frames(p) for p in args.clips]
    size = clips[0].shape[1] * args.scale
    bar = int(size * 0.2)
    fnt = font(max(12, size // 20))
    rows = -(-len(clips) // args.cols)
    n = max(len(c) for c in clips) + int(args.hold * args.fps)

    labels = []
    for p in args.clips:
        im = Image.new("RGB", (size, bar), (16, 16, 16))
        lines = textwrap.wrap(caption(p), width=36)[:3]
        ImageDraw.Draw(im).multiline_text(
            (size // 30, bar // 8), "\n".join(lines), font=fnt, fill=(235, 235, 235), spacing=2
        )
        labels.append(np.asarray(im))

    h, w = rows * (size + bar), args.cols * size
    out_fps = args.fps * args.speed
    enc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(out_fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(args.out),
        ],
        stdin=subprocess.PIPE,
    )
    canvas = np.zeros((h, w, 3), np.uint8)
    for t in range(n):
        for i, c in enumerate(clips):
            r, col = divmod(i, args.cols)
            y, x = r * (size + bar), col * size
            frame = c[min(t, len(c) - 1)].repeat(args.scale, 0).repeat(args.scale, 1)
            canvas[y : y + size, x : x + size] = frame
            canvas[y + size : y + size + bar, x : x + size] = labels[i]
        enc.stdin.write(canvas.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    if args.gif:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(args.out),
                "-vf",
                "fps=12,scale=iw/2:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer",
                str(args.gif),
            ],
            check=True,
        )
    print(f"wrote {args.out}" + (f" and {args.gif}" if args.gif else ""), f"({n} frames, {w}x{h})")


if __name__ == "__main__":
    main()

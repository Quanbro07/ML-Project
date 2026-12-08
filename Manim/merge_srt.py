"""Gop audio/scene*.srt thanh output/full.srt, cong moc theo do dai tung video canh.

Dat trong thu muc Manim/ va chay: uv run python merge_srt.py
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = [
    "scene1_intro",
    "scene2_idea",
    "scene3_algorithm",
    "scene4_pruning",
    "scene5_inference",
    "scene6_outro",
]
TIME = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})")


def to_ms(match):
    h, m, s, frac = match.groups()
    return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(frac.ljust(3, "0"))


def fmt(ms):
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def duration_ms(video):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video)],
        text=True,
    )
    return round(float(out.strip()) * 1000)


def main():
    offset, blocks = 0, []
    for i, name in enumerate(NAMES, start=1):
        text = (ROOT / "audio" / f"{name}.srt").read_text(encoding="utf-8-sig")
        count = 0
        for block in re.split(r"\n\s*\n", text.replace("\r", "").strip()):
            lines = block.split("\n")
            k = next((n for n, line in enumerate(lines) if "-->" in line), None)
            if k is None:
                continue
            start, end = [to_ms(m) + offset for m in list(TIME.finditer(lines[k]))[:2]]
            body = "\n".join(lines[k + 1:])
            blocks.append(f"{len(blocks) + 1}\n{fmt(start)} --> {fmt(end)}\n{body}\n")
            count += 1
        print(f"{name}: bat dau tai {fmt(offset)}, {count} dong phu de")
        offset += duration_ms(ROOT / "output" / f"scene_0{i}.mp4")

    (ROOT / "output" / "full.srt").write_text("\n".join(blocks), encoding="utf-8")
    print(f"Da ghi output/full.srt ({len(blocks)} dong), tong do dai {fmt(offset)}")


if __name__ == "__main__":
    main()
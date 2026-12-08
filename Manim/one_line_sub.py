"""Doc output/full.srt, tao output/full_1line.ass: moi luc 1 dong, vi tri co dinh o day.

Dat trong thu muc Manim/ va chay: uv run python one_line_sub.py
"""

import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_CHARS = 60   # so ky tu toi da moi dong
FONT_SIZE = 44   # tinh theo khung 1920x1080
MARGIN_V = 12    # khoang cach tu day man hinh (pixel)
TIME = re.compile(r"(\d+):(\d\d):(\d\d),(\d{3})")

HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{FONT_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,40,40,{MARGIN_V},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def to_cs(m):
    h, mi, s, ms = map(int, m.groups())
    return (h * 3600 + mi * 60 + s) * 100 + ms // 10


def fmt(cs):
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def main():
    raw = (ROOT / "output" / "full.srt").read_text(encoding="utf-8-sig")
    cues = []
    for block in re.split(r"\n\s*\n", raw.replace("\r", "").strip()):
        lines = block.split("\n")
        k = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if k is None:
            continue
        start, end = [to_cs(m) for m in list(TIME.finditer(lines[k]))[:2]]
        text = " ".join(re.sub(r"<[^>]+>|\{[^}]*\}", "", " ".join(lines[k + 1:])).split())
        if text:
            cues.append((start, end, text))
    cues.sort()

    events = []
    for n, (start, end, text) in enumerate(cues):
        if n + 1 < len(cues):  # khong cho 2 cau chong thoi gian
            end = min(end, cues[n + 1][0])
        # chia cau dai thanh cac dong can bang nhau
        width = MAX_CHARS
        parts = textwrap.wrap(text, width)
        while width > 20 and len(textwrap.wrap(text, width - 1)) == len(parts):
            width -= 1
        parts = textwrap.wrap(text, width)
        total, done, t = sum(map(len, parts)), 0, start
        for part in parts:
            done += len(part)
            stop = start + round((end - start) * done / total)
            if stop > t:
                events.append(f"Dialogue: 0,{fmt(t)},{fmt(stop)},Default,,0,0,0,,{part}")
            t = stop

    (ROOT / "output" / "full_1line.ass").write_text(HEADER + "\n".join(events) + "\n", encoding="utf-8")
    print(f"Da ghi output/full_1line.ass: {len(cues)} cau -> {len(events)} dong don")


if __name__ == "__main__":
    main()
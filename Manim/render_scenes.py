"""Render các scene ManimGL của dự án kNNModel, ghép voice và nối video.

Đặt file này trong thư mục Manim/ và chạy từ đó:

    uv run python render_scenes.py render            # render scene 3-6 (1080p60)
    uv run python render_scenes.py render 5          # chỉ scene 5
    uv run python render_scenes.py render 4 5 --low  # bản nháp 480p30, nhanh
    uv run python render_scenes.py check             # so độ dài video với voice
    uv run python render_scenes.py voice             # ghép audio/*.mp3 vào video chưa có tiếng
    uv run python render_scenes.py concat            # nối tất cả thành output/full.mp4

Voice được đọc từ thư mục Manim/audio/ theo đúng tên file hiện có (AUDIO bên dưới).
Scene 1, 2 hiện nằm trong scences/knn_scenes.py (Manim Community, khác ManimGL),
nên chưa render được ở đây. Khi port xong chỉ cần thêm vào SCENES.
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
AUDIO_DIR = ROOT / "audio"

# Scene 1, 2 viết bằng Manim Community (lệnh `manim`), scene 3-6 bằng ManimGL.
MANIM_CE = {1, 2}

SCENES = {
    1: ("scences/knn_scenes.py", "Scene1KNNPainPoints"),
    2: ("scences/knn_scenes.py", "Scene2RepresentativeSphere"),
    3: ("scenes/scene_03.py", "Scene03BuildingModel"),
    4: ("scenes/scene_04.py", "Scene04PruningStrategies"),
    5: ("scenes/scene_05_classify.py", "Scene05Classification"),
    6: ("scenes/scene_06_results.py", "Scene06ResultsAndOutro"),
}

AUDIO = {
    1: "scene1_intro.mp3",
    2: "scene2_idea.mp3",
    3: "scene3_algorithm.mp3",
    4: "scene4_pruning.mp3",
    5: "scene5_inference.mp3",
    6: "scene6_outro.mp3",
}


def video_path(n: int) -> Path:
    return OUT / f"scene_{n:02d}.mp4"


def audio_path(n: int) -> Path:
    return AUDIO_DIR / AUDIO[n]


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)


def probe(path: Path, *args: str) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", *args, "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return out.stdout.strip()


def duration(path: Path) -> float:
    return float(probe(path, "-show_entries", "format=duration"))


def has_audio(path: Path) -> bool:
    return bool(probe(path, "-select_streams", "a", "-show_entries", "stream=codec_type"))


def pick(args: list[str]) -> list[int]:
    nums = [int(a) for a in args if a.isdigit()]
    chosen = nums or sorted(SCENES)
    bad = [n for n in chosen if n not in SCENES]
    if bad:
        sys.exit(f"Scene không hợp lệ: {bad}. Hợp lệ: {sorted(SCENES)}")
    return chosen


def cmd_render(args: list[str]) -> None:
    OUT.mkdir(exist_ok=True)
    # Không truyền --fps: ManimGL 1.7.2 đọc nó thành chuỗi và gây TypeError.
    # fps đặt trong custom_config.yml (camera: fps: ...).
    quality = ["-l"] if "--low" in args else ["--hd"]
    for n in pick(args):
        file, cls = SCENES[n]
        if n in MANIM_CE:
            # Độ phân giải/fps do chính knn_scenes.py đặt (1080p60), --low không có tác dụng ở đây.
            media = OUT / "media_ce"
            run([
                sys.executable, "-m", "manim", file, cls,
                "--media_dir", str(media), "-o", f"scene_{n:02d}",
            ])
            found = sorted(media.rglob(f"scene_{n:02d}.mp4"), key=lambda p: p.stat().st_mtime)
            if found:
                shutil.copy(found[-1], video_path(n))
        else:
            run([
                sys.executable, "-m", "manimlib", file, cls, "-w", *quality,
                "--video_dir", str(OUT), "--file_name", f"scene_{n:02d}",
            ])
        if video_path(n).is_file():
            print(f"-> {video_path(n)}  ({duration(video_path(n)):.1f}s)")
        else:
            print(f"Không thấy {video_path(n)}; kiểm tra video_dir trong custom_config.yml")


def cmd_check(_: list[str]) -> None:
    for n in sorted(AUDIO):
        a = audio_path(n)
        voice = f"voice {duration(a):.1f}s" if a.is_file() else "THIẾU file voice"
        v = video_path(n)
        video = (
            f"video {duration(v):.1f}s, audio={'có' if has_audio(v) else 'không'}"
            if v.is_file() else "video chưa render"
        )
        print(f"scene {n}: {voice} | {video}")


def cmd_voice(args: list[str]) -> None:
    for n in pick(args):
        video, voice = video_path(n), audio_path(n)
        if not video.is_file():
            print(f"[scene {n}] chưa có video, bỏ qua")
            continue
        if has_audio(video):
            print(f"[scene {n}] video đã có audio, bỏ qua")
            continue
        if not voice.is_file():
            print(f"[scene {n}] chưa có {voice.name}, bỏ qua")
            continue
        v, a = duration(video), duration(voice)
        if abs(v - a) > 1.0:
            print(f"[scene {n}] CẢNH BÁO: video {v:.1f}s, voice {a:.1f}s -> cần chỉnh TIMING trong scene")
        tmp = video.with_suffix(".voice.mp4")
        # Voice dài hơn video: giữ khung hình cuối cho đủ thời lượng (tạm, đến khi chỉnh TIMING).
        # Video dài hơn voice: thêm im lặng cuối. Không dùng -shortest để khỏi cắt voice.
        gap = a - v
        if gap > 0.05:
            vcodec = ["-vf", f"tpad=stop_mode=clone:stop_duration={gap:.3f}", "-c:v", "libx264", "-crf", "18"]
        else:
            vcodec = ["-c:v", "copy"]
        run([
            "ffmpeg", "-y", "-i", str(video), "-i", str(voice),
            "-map", "0:v", "-map", "1:a", *vcodec,
            "-af", "apad", "-c:a", "aac", "-b:a", "192k",
            "-t", f"{max(v, a):.3f}", str(tmp),
        ])
        shutil.move(tmp, video)


def cmd_concat(_: list[str]) -> None:
    files = [video_path(n) for n in sorted(AUDIO) if video_path(n).is_file()]
    if not files:
        sys.exit("Chưa có video nào trong output/")
    listing = OUT / "list.txt"
    listing.write_text("".join(f"file '{f.as_posix()}'\n" for f in files), encoding="utf-8")
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
        "-c:v", "libx264", "-crf", "18", "-c:a", "aac", str(OUT / "full.mp4"),
    ])


COMMANDS = {"render": cmd_render, "voice": cmd_voice, "concat": cmd_concat, "check": cmd_check}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[sys.argv[1]](sys.argv[2:])
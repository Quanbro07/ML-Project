# Hướng dẫn chạy Video Trực quan hóa Manim — Dự án kNNModel

## 1. Cấu trúc các cảnh
Video gồm 6 phân cảnh (độ phân giải 1080p, 60 fps, tỉ lệ 16:9):
* **Cảnh 1–2 (`scences/knn_scenes.py`, Manim Community):** Hai hạn chế của $k$NN truyền thống & ý tưởng quả cầu đại diện $\langle Cls, Sim, Num, Rep \rangle$.
* **Cảnh 3–4 (`scenes/scene_03.py`, `scenes/scene_04.py`, ManimGL):** Thuật toán xây dựng mô hình 6 bước & hai cơ chế cắt tỉa ($N$ và $r$).
* **Cảnh 5 (`scenes/scene_05_classify.py`, ManimGL):** Ba luật phân loại mẫu mới (đơn bao phủ, đa bao phủ, khoảng cách tới bề mặt biên).
* **Cảnh 6 (`scenes/scene_06_results.py`, ManimGL):** Kết quả tái lập trên 6 bộ dữ liệu UCI, phân tích phản biện ($r = 0$ overfitting, nhiễu nhãn 20%, Euclidean vs. HEOM/Gower) và màn hình kết kèm tài liệu tham khảo.

## 2. Chạy và xuất video Full HD 1080p60
Yêu cầu đã cài `manim`, `manimgl`, `edge-tts` và `ffmpeg` trong `PATH` (Windows: `winget install Gyan.FFmpeg`). Chạy trực tiếp từ thư mục `Manim/` (không cần đặt `PYTHONPATH` và không cần cài LaTeX):

```bash
cd Manim

# Render toàn bộ 6 cảnh (1080p60)
python render_scenes.py render

# Kiểm tra độ dài video so với giọng thuyết minh
python render_scenes.py check

# Ghép giọng thuyết minh tiếng Anh (Manim/audio/*.mp3) và nối thành output/full.mp4
python render_scenes.py voice
python render_scenes.py concat

# Tạo tệp phụ đề tổng hợp (output/full.srt và output/full_1line.ass)
python merge_srt.py
python one_line_sub.py
```

Hoặc chạy riêng từng cảnh:
```bash
# Cảnh 1–2 (Manim Community)
python render_scenes.py render 1 2

# Cảnh 3–6 (ManimGL)
manimgl scenes/scene_03.py Scene03BuildingModel -w --hd
manimgl scenes/scene_04.py Scene04PruningStrategies -w --hd
manimgl scenes/scene_05_classify.py Scene05Classification -w --hd
manimgl scenes/scene_06_results.py Scene06ResultsAndOutro -w --hd
```

## 3. Tạo lại giọng thuyết minh & Tùy chỉnh nhanh
* **Tạo lại 6 tệp `.mp3` và `.srt`:** Chạy `python generate_voice.py --force` (sử dụng `edge-tts` với giọng `en-US-AndrewNeural`, tốc độ `-4%`).
* **Điều chỉnh nhịp hoạt ảnh:** Chỉnh `TIMING` hoặc `SPEED_SCALE` ở đầu mỗi tệp cảnh.
* **Chuyển nguồn số liệu Cảnh 6:** Đổi `SCENE6_DATA_SOURCE` giữa `"repro"` (kết quả tái lập nhóm, mặc định) và `"paper"` (kết quả bài báo gốc) trong `common/data_contract.py`.

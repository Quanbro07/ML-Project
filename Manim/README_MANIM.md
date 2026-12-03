# Hướng dẫn chạy & phối hợp ManimGL (`3b1b/manim`) — Dự án kNNModel (v2)

## 1. Chạy trực tiếp trên Windows & Linux (đã sửa lỗi `ModuleNotFoundError: No module named 'common'`)
Không cần đặt `PYTHONPATH` và không cần cài LaTeX. Chạy từ thư mục `Manim/`:

```bash
cd Manim
manimgl scenes/scene_05_classify.py Scene05Classification
manimgl scenes/scene_06_results.py Scene06ResultsAndOutro
```

Xuất video Full HD 1080p60 (cần có `ffmpeg` trong `PATH` — Windows: `winget install Gyan.FFmpeg`):
```bash
manimgl scenes/scene_05_classify.py Scene05Classification -w --hd
manimgl scenes/scene_06_results.py Scene06ResultsAndOutro -w --hd
```

## 2. Cấu trúc Cảnh 6 (đồng bộ 100% với `ML_report.pdf`)
- **Chương 6.1:** Kết quả tái lập trên 6 bộ UCI — nén > 90% dữ liệu (Bảng 4), độ chính xác vượt C5.0 và kNN (Bảng 3).
- **Chương 6.2:** Phản biện 1 — Quá khớp tại `r = 0` (`Gap 17.1%`, `55.4%` đơn điểm — Bảng 8) & Stress-test 20% nhiễu nhãn (`r = 4, N = 1` chỉ giảm `-2.4%` — Bảng 9).
- **Chương 6.3:** Phản biện 2 — Bước nhảy `√2` của Euclidean OHE (Bảng 10) & Cải thiện thực tế bằng HEOM/Gower trên Heart (`+4.8%`) và Aust (`+3.1%`) (Bảng 12).
- **Chương 6.4:** Màn hình kết kèm tài liệu tham khảo và đầy đủ 5 thành viên (Bảng 13).

## 3. Tùy chỉnh nhanh
- **Khớp audio `edge-tts`:** Chỉnh `TIMING` hoặc `SPEED_SCALE` ở đầu mỗi file cảnh.
- **Đổi số liệu Chương 6.1:** Đổi `SCENE6_DATA_SOURCE` giữa `"repro"` (số liệu tái lập nhóm, mặc định) và `"paper"` (bài báo gốc) trong `common/data_contract.py`.

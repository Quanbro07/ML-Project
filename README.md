# CSC14005 – Nhập môn Học máy | Đồ án môn học: kNNModel

Tái lập thực nghiệm, phân tích phản biện và trực quan hóa bằng Manim cho bài báo:

> **"KNN Model-Based Approach in Classification"**  
> *Gongde Guo, Hui Wang, David Bell, Yaxin Bi, Kieran Greer (OTM Confederated International Conferences, 2003)*

## Thành viên nhóm
| STT | Họ và Tên | MSSV |
| :---: | :--- | :---: |
| 1 | Giáp Đăng Khoa | 24127186 |
| 2 | Trần Ngọc Quân | 24127518 |
| 3 | Trần Nhật Hoàng | 24127382 |
| 4 | Nguyễn Thanh Trúc | 24127137 |
| 5 | Nguyễn Thanh Trọng | 24127136 |

## Cấu trúc thư mục

```text
ML-Project/
├── Data/                          # 6 bộ dữ liệu chuẩn UCI (Glass, Iris, Heart, Wine, Diabetes, Aust)
├── Source/                        # Mã nguồn cài đặt thuật toán & toàn bộ thực nghiệm tái lập / mở rộng
│   ├── knn_model.py               # Cài đặt từ đầu thuật toán kNNModel (Pruning N & r, 3 luật phân loại)
│   ├── data_loader.py             # Nạp dữ liệu & Pipeline tiền xử lý chống rò rỉ dữ liệu theo fold
│   ├── baseline/                  # Mô hình đối chuẩn Standard kNN (k=1, 3, 5) & C5.0 (Entropy Tree)
│   ├── experiment/
│   │   ├── error_tolerance_r/     # Tái lập Bảng 2, 3, 5, Hình 13-14 & Phản biện r=0 / HEOM / Gower
│   │   └── num_representative/    # Tái lập Bảng 3 (Số đại diện & Tỷ lệ nén theo ngưỡng N)
│   ├── requirements.txt           # Thư viện phụ thuộc cho phần thực nghiệm
│   └── README.md                  # Hướng dẫn chi tiết phần thực nghiệm
├── Test/                          # Kiểm thử data loader & thực nghiệm Bảng 4 (ảnh hưởng r, N)
├── Manim/                         # Mã nguồn video trực quan hóa 6 cảnh + voiceover & phụ đề (.srt)
│   ├── scences/knn_scenes.py      # Cảnh 1–2 (Manim Community)
│   ├── scenes/                    # Cảnh 3–6 (ManimGL)
│   ├── common/                    # Hợp đồng dữ liệu, style & component dùng chung
│   ├── audio/                     # 6 tệp giọng đọc tiếng Anh (.mp3) & phụ đề (.srt)
│   ├── render_scenes.py           # Script render, ghép voice và nối video hoàn chỉnh
│   ├── generate_voice.py          # Script tạo giọng đọc bằng edge-tts (en-US-AndrewNeural)
│   ├── merge_srt.py               # Ghép phụ đề 6 cảnh thành full.srt
│   ├── one_line_sub.py            # Định dạng phụ đề 1 dòng sát đáy khung hình (.ass)
│   └── README_MANIM.md            # Hướng dẫn chạy Manim chi tiết
├── pyproject.toml                 # Cấu hình môi trường đầy đủ (cho uv)
└── README.md
```

## Hướng dẫn cài đặt và chạy nhanh

### 1. Phần thực nghiệm (`Source/`)
Yêu cầu **Python >= 3.12** (nhóm sử dụng Python 3.13):

```bash
pip install -r Source/requirements.txt
```

Chạy kiểm tra nạp dữ liệu và các kịch bản thực nghiệm từ thư mục gốc:
```bash
# Kiểm tra 6 bộ dữ liệu trong Data/ và đối chiếu nhanh KNNModel / kNN / C5.0
python Source/data_loader.py
python -m Test.test_data_loader

# Tái lập Bảng 3 (Số lượng đại diện & Tỷ lệ nén tại r = 1)
python Source/experiment/num_representative/table3_experiment.py

# Tái lập Bảng 4 (Ảnh hưởng của r và N)
python Test/test_r_n_inf.py
```

Mở và chạy lần lượt các Jupyter Notebook để tái lập đầy đủ bảng biểu và hình ảnh:
* `Source/experiment/error_tolerance_r/exp.ipynb`: Tái lập **Bảng 2, Bảng 3, Bảng 5, Hình 13 & Hình 14**.
* `Source/experiment/error_tolerance_r/exp_r0_and_datatype.ipynb`: Thực nghiệm phản biện mở rộng (**Overfitting tại $r=0$**, **Tiêm nhiễu nhãn $0\% \to 20\%$**, **Giải phẫu Euclidean trên dữ liệu hỗn hợp** và **Độ đo HEOM / Gower**).
* `Source/experiment/num_representative/representative.ipynb`: Phân tích chi tiết Bảng 3.

### 2. Phần video trực quan hóa (`Manim/`)
Xem chi tiết trong `Manim/README_MANIM.md`. Để xuất toàn bộ 6 cảnh (1080p60), ghép giọng và nối thành video hoàn chỉnh (cần cài `manim`, `manimgl` và `ffmpeg`):

```bash
cd Manim
python render_scenes.py render
python render_scenes.py voice
python render_scenes.py concat
python merge_srt.py
python one_line_sub.py
```

# KNN Model-Based Classification Project (`Source/`)

Mã nguồn cài đặt và thực nghiệm cho bài báo:
> **"KNN Model-Based Approach in Classification"** *(Gongde Guo, Hui Wang, David Bell, Yaxin Bi, Kieran Greer, 2003)*.

## 1. Cấu trúc thư mục

```text
Source/
├── baseline/
│   ├── standard_knn.py             # Baseline Standard k-NN (k = 1, 3, 5, metric='euclidean')
│   ├── c50.py                      # Baseline C5.0 (DecisionTreeClassifier với criterion='entropy')
│   └── __init__.py
├── experiment/
│   ├── error_tolerance_r/
│   │   ├── exp.ipynb               # Tái lập Bảng 2, Bảng 3, Bảng 5, Hình 13 & Hình 14
│   │   ├── exp_r0_and_datatype.ipynb  # Phản biện: Overfitting r=0, Label Noise, Euclidean vs HEOM/Gower
│   │   ├── figs/                   # Các hình xuất ra cho báo cáo
│   │   └── report_error_tolerance_r.md
│   └── num_representative/
│       ├── table3_experiment.py    # Script tái lập Bảng 3 (số đại diện & tỷ lệ nén r = 1)
│       ├── representative.ipynb    # Notebook phân tích Bảng 3
│       └── table_3_reproduction_report.md
├── knn_model.py                    # Cài đặt từ đầu lớp KNNModel (tương thích scikit-learn)
├── data_loader.py                  # Nạp 6 bộ dữ liệu từ ../Data/ & tạo Pipeline chống data leakage
├── requirements.txt                # Danh sách thư viện phụ thuộc
└── README.md
```

*(Lưu ý: Thư mục `Data/` nằm cùng cấp với `Source/` chứa sẵn 6 bộ dữ liệu CSV: `Glass.csv`, `Iris.csv`, `Heart.csv`, `Wine.csv`, `Diabetes.csv`, `Aust.csv`.)*

## 2. Cài đặt môi trường

Yêu cầu Python `>= 3.12` (thực nghiệm báo cáo chạy trên Python 3.13):

```bash
pip install -r Source/requirements.txt
```

## 3. Các thành phần chính của `KNNModel`

* **Cấu trúc đại diện:** $\langle Cls(d_i), Sim(d_i), Num(d_i), Rep(d_i) \rangle$
  * `cls`: Nhãn lớp của đại diện.
  * `sim`: Bán kính hình cầu (khoảng cách tới điểm xa nhất trong vùng bao phủ).
  * `num`: Tổng số điểm dữ liệu thực tế được bao phủ.
  * `rep`: Vector tọa độ tâm đại diện.
* **Hai cơ chế cắt tỉa (Pruning):**
  * `r` (*Error-tolerant degree* – Pruning 2): Cho phép bao phủ tối đa $r$ điểm khác nhãn nằm lọt bên trong (kèm cơ chế `pending_errors`).
  * `N` (*Post-pruning & Retraining* – Pruning 1): Loại bỏ các đại diện có $Num \le N$ cùng các điểm thành viên, rồi huấn luyện lại 1 lượt trên tập dữ liệu còn lại.
* **Ba luật phân loại mẫu mới:**
  * **Luật 1 (Đơn bao phủ):** Nằm trong đúng 1 hình cầu $\to$ gán nhãn hình cầu đó.
  * **Luật 2 (Đa bao phủ):** Nằm trong giao của $\ge 2$ hình cầu khác lớp $\to$ chọn $\max Num$ (hòa thì $\min Sim$).
  * **Luật 3 (Ngoại vi):** Nằm ngoài mọi hình cầu $\to$ chọn hình cầu có khoảng cách tới bề mặt biên $d(d_t, d_j) - Sim(d_j)$ nhỏ nhất.

## 4. Hướng dẫn chạy thực nghiệm

Chạy từ thư mục gốc dự án (`ML-Project/`):

```bash
# 1. Kiểm tra nạp 6 bộ dữ liệu và chạy benchmark nhanh (KNNModel, kNN, C5.0)
python Source/data_loader.py
python -m Test.test_data_loader

# 2. Tái lập Bảng 3 (Số đại diện & Tỷ lệ nén, r = 1, N > 1..5)
python Source/experiment/num_representative/table3_experiment.py

# 3. Tái lập Bảng 4 (Ảnh hưởng của r và N)
python Test/test_r_n_inf.py
```

Để tái lập đầy đủ **Bảng 2, 3, 5, Hình 13–14** và các **thực nghiệm mở rộng (Mục 5 báo cáo)**, mở Jupyter Notebook và chạy tuần tự tất cả các cell:
1. `Source/experiment/error_tolerance_r/exp.ipynb`
2. `Source/experiment/error_tolerance_r/exp_r0_and_datatype.ipynb`
3. `Source/experiment/num_representative/representative.ipynb`

### Ví dụ gọi nhanh trong Python (chạy từ thư mục `Source/`)

```python
from data_loader import load_dataset, make_preprocessor
from knn_model import KNNModel
from baseline import StandardKNN, C50Classifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline

name = "iris"
X, y = load_dataset(name)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "kNNModel": KNNModel(r=1, N=1),
    **{f"{k}-NN": StandardKNN(n_neighbors=k) for k in (1, 3, 5)},
    "C5.0 baseline": C50Classifier(),
}
for label, model in models.items():
    pipeline = make_pipeline(make_preprocessor(name, k=3), model)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"{label} 5-fold accuracy = {scores.mean():.4f}")
```

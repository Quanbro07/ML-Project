"""Single Source of Truth cho toàn bộ 6 cảnh kNNModel — đồng bộ 100% với ML_report.pdf.

- Bộ 36 điểm (TRAINING_POINTS_36) đã kiểm chứng bằng thuật toán kNNModel (r=0):
  * Sinh ra đúng 10 hình cầu (3 cụm đơn điểm Num = 1), sau pruning còn đúng 7 hình cầu (PRUNED_SPHERES_7).
  * Khớp toàn bộ 3 luật phân loại ở Cảnh 5.
- Toàn bộ số liệu Cảnh 6 trích trực tiếp từ Bảng 3, 4, 8, 9, 10, 12, 13 trong ML_report.pdf.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PointSpec:
    x: float
    y: float
    label: str  # "A" (Tròn xanh) hoặc "B" (Vuông cam)


@dataclass(frozen=True)
class SphereSpec:
    id: str
    center: tuple[float, float]
    radius: float      # Sim(d_i)
    num: int           # Num(d_i)
    label: str         # "A" hoặc "B"


# =============================================================================
# 1. BỘ DỮ LIỆU 36 ĐIỂM & 7 HÌNH CẦU SAU PRUNING (CẢNH 3, 4, 5)
# =============================================================================
TRAINING_POINTS_36: list[PointSpec] = [
    # Cụm P1: Lớp A (Xanh), Num = 9, tâm (-2.2, 0.4), Sim = 1.300
    PointSpec(-2.20,  0.40, "A"),
    PointSpec(-2.65,  0.75, "A"),
    PointSpec(-3.05,  1.05, "A"),
    PointSpec(-3.32,  0.50, "A"),
    PointSpec(-3.10, -0.15, "A"),
    PointSpec(-2.55, -0.35, "A"),
    PointSpec(-2.00,  1.40, "A"),
    PointSpec(-2.05, -0.55, "A"),
    PointSpec(-3.46,  0.08, "A"),

    # Cụm P2: Lớp B (Cam), Num = 8, tâm (3.5, 0.9), Sim = 1.150
    PointSpec( 3.50,  0.90, "B"),
    PointSpec( 3.85,  1.30, "B"),
    PointSpec( 3.05,  1.40, "B"),
    PointSpec( 4.25,  0.65, "B"),
    PointSpec( 2.85,  0.55, "B"),
    PointSpec( 3.65,  0.20, "B"),
    PointSpec( 3.30,  1.82, "B"),
    PointSpec( 4.55,  1.37, "B"),

    # Cụm P3: Lớp B (Cam), Num = 6, tâm (-0.25, 0.4), Sim = 1.150 (giao với P1)
    PointSpec(-0.25,  0.40, "B"),
    PointSpec( 0.17,  0.78, "B"),
    PointSpec( 0.30, -0.05, "B"),
    PointSpec( 0.67,  0.55, "B"),
    PointSpec(-0.37,  1.32, "B"),
    PointSpec( 0.67, -0.29, "B"),

    # Cụm P5: Lớp A (Xanh), Num = 3, tâm (3.0, -1.55), Sim = 0.801
    PointSpec( 3.00, -1.55, "A"),
    PointSpec( 3.45, -1.20, "A"),
    PointSpec( 2.28, -1.90, "A"),

    # Cụm P4: Lớp B (Cam), Num = 3, tâm (-4.4, -1.55), Sim = 0.779
    PointSpec(-4.40, -1.55, "B"),
    PointSpec(-4.80, -1.10, "B"),
    PointSpec(-3.72, -1.93, "B"),

    # Cụm P6: Lớp A (Xanh), Num = 2, tâm (1.35, 1.85), Sim = 0.546
    PointSpec( 1.35,  1.85, "A"),
    PointSpec( 1.80,  2.16, "A"),

    # Cụm P7: Lớp A (Xanh), Num = 2, tâm (-0.55, -2.05), Sim = 0.549
    PointSpec(-0.55, -2.05, "A"),
    PointSpec(-1.01, -2.35, "A"),

    # 3 điểm nhiễu / ngoại lai (Num = 1 -> bị cắt tỉa ở Cảnh 4)
    PointSpec(-1.45,  2.05, "B"),
    PointSpec( 1.45,  0.15, "A"),
    PointSpec( 1.05, -1.95, "B"),
]

PRUNED_POINTS_33: list[PointSpec] = TRAINING_POINTS_36[:33]

PRUNED_SPHERES_7: list[SphereSpec] = [
    SphereSpec("P1", (-2.20,  0.40), 1.300, 9, "A"),  # Xanh, Num = 9 (Luật 2)
    SphereSpec("P2", ( 3.50,  0.90), 1.150, 8, "B"),  # Cam,  Num = 8
    SphereSpec("P3", (-0.25,  0.40), 1.150, 6, "B"),  # Cam,  Num = 6 (Luật 2 & Luật 3)
    SphereSpec("P4", (-4.40, -1.55), 0.779, 3, "B"),  # Cam,  Num = 3
    SphereSpec("P5", ( 3.00, -1.55), 0.801, 3, "A"),  # Xanh, Num = 3 (Luật 1 & Luật 3)
    SphereSpec("P6", ( 1.35,  1.85), 0.546, 2, "A"),  # Xanh, Num = 2
    SphereSpec("P7", (-0.55, -2.05), 0.549, 2, "A"),  # Xanh, Num = 2
]

SCENE5_TEST_POINTS: dict[str, tuple[float, float]] = {
    "rule1_single":  ( 3.28, -1.30),  # Rơi gọn trong P5 (Xanh, Num = 3)
    "rule2_overlap": (-1.15,  0.40),  # Vùng giao giữa P1 (Xanh, Num = 9) và P3 (Cam, Num = 6)
    "rule3_outside": ( 1.42, -0.52),  # Ngoài tất cả; gần biên P3 (0.76) hơn P5 (1.09)
}

# =============================================================================
# 2. SỐ LIỆU THỰC NGHIỆM TỪ ML_report.pdf (CẢNH 6)
# =============================================================================
UCI_DATASETS: list[str] = ["Glass", "Iris", "Heart", "Wine", "Diabetes", "Aust"]

# "repro" = kết quả tái lập thật của nhóm trong ML_report.pdf (Bảng 3 & Bảng 4, r=1, N>2)
# "paper" = kết quả bài báo gốc Guo et al. (2003) (Bảng 3 & Bảng 5)
SCENE6_DATA_SOURCE: str = "repro"  # Đổi sang "paper" nếu muốn khớp số xấp xỉ bài báo

EXPERIMENT_SUMMARY: dict[str, dict] = {
    "repro": {
        "source_note": "Leakage-free 5-fold CV Reproduction — Tables 3 & 4 (r = 1, N > 2)",
        "orig_samples_avg": 378.3,
        "reps_avg": 26.7,
        "compression_pct": 92.45,       # Bảng 4: r=1, N>2 (dải 90.19% – 95.94%)
        "remaining_pct": 7.55,
        "comp_range_text": "90.2% – 95.9%",
        "accuracy": {                   # Bảng 3 (Nhóm TB, r = 1)
            "C5.0": 80.31,
            "kNN (K=3)": 82.18,
            "kNNModel": 83.14,          # N > 2
        },
        "paper_ref_note": "Original Paper: C5.0 81.4%  •  kNN 83.5%  •  kNNModel 83.8%",
    },
    "paper": {
        "source_note": "Average over 6 UCI Datasets — Guo et al. (2003), Tables 3 & 5",
        "orig_samples_avg": 378.3,
        "reps_avg": 36.3,
        "compression_pct": 90.41,       # Bảng 5 (Paper Avg)
        "remaining_pct": 9.59,
        "comp_range_text": "89.9% – 93.7%",
        "accuracy": {                   # Bảng 3 (Gốc TB, r = 1)
            "C5.0": 81.35,
            "kNN (K=3)": 83.52,
            "kNNModel": 83.76,          # N > 1
        },
        "paper_ref_note": "Group Repro: C5.0 80.3%  •  kNN 82.2%  •  kNNModel 83.1%",
    },
}

# Bảng 8 & Bảng 9: Kiểm chứng Quá khớp tại r=0 và Stress-test 20% nhiễu nhãn
OVERFIT_CLEAN_DATA = {
    "r0_n0": {"label": "r=0, N=0", "train": 100.00, "test": 82.95, "gap": 17.05, "n1_pct": 55.38, "rr": 74.00},
    "r2_n1": {"label": "r=2, N=1", "train":  90.67, "test": 82.91, "gap":  7.76, "n1_pct": 12.96, "rr": 91.70},
}

NOISE_20_DROP_DATA = [
    {"name": "1-NN",           "drop": -12.86, "final_acc": 67.60},
    {"name": "kNNModel (r=0)", "drop":  -6.82, "final_acc": 76.13},
    {"name": "5-NN",           "drop":  -4.11, "final_acc": 77.82},
    {"name": "kNNModel (r=4)", "drop":  -2.39, "final_acc": 78.99},
]

# Bảng 10 & Bảng 12: Giải phẫu Euclidean OHE & Cải thiện với HEOM / Gower
NOMINAL_ANATOMY = {
    "heart_ohe_nonnum_pct": 87.07,
    "aust_ohe_nonnum_pct": 97.00,
    "tie_rate_ohe_pct": 99.9,
    "gower_boost_heart": "×2.7",
    "gower_boost_aust": "×4.6",
}

METRIC_IMPROVEMENT = {
    "Heart": {
        "euclid_ohe": 78.52,  # r=0, N=1
        "heom": 81.85,        # r=1, N=1 (+2.59% so với OHE r=1: 79.26%)
        "gower": 83.33,       # r=0, N=1 (+4.81% so với OHE r=0: 78.52%)
    },
    "Aust": {
        "euclid_ohe": 80.72,  # r=0, N=1
        "heom": 83.77,        # r=0, N=1 (+3.05%)
        "gower": 82.32,       # r=0, N=1 (+1.60%)
    },
}

# Bảng 13: Danh sách thành viên nhóm thực hiện
TEAM_MEMBERS: list[str] = [
    "Giáp Đăng Khoa",
    "Nguyễn Thanh Trúc",
    "Trần Ngọc Quân",
    "Trần Nhật Hoàng",
    "Nguyễn Thanh Trọng",
]


def verify_knn_contract() -> bool:
    """Hàm kiểm chứng nhanh đảm bảo bộ 36 điểm luôn sinh đúng 10 -> 7 hình cầu."""
    def _dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _run(pts):
        n = len(pts)
        ungrouped = set(range(n))
        out = []
        while ungrouped:
            best = None
            for i in sorted(ungrouped):
                ci = pts[i]
                dists = sorted([(_dist((ci.x, ci.y), (pts[j].x, pts[j].y)), j) for j in range(n)])
                members, sim = [], 0.0
                for d, j in dists:
                    if pts[j].label != ci.label:
                        break
                    if j in ungrouped:
                        members.append(j)
                        sim = d
                cand = (len(members), -sim, -i, i, sim, members)
                if best is None or cand[:2] > best[:2]:
                    best = cand
            num, _, _, cidx, sim, members = best
            out.append((pts[cidx].label, num, round(sim, 3), members))
            for m in members:
                ungrouped.remove(m)
        return out

    raw = _run(TRAINING_POINTS_36)
    pruned = _run(PRUNED_POINTS_33)
    assert len(raw) == 10, f"Cần 10 hình cầu, nhận {len(raw)}"
    assert sum(1 for s in raw if s[1] == 1) == 3, "Cần đúng 3 cụm đơn điểm"
    assert len(pruned) == 7, f"Cần 7 hình cầu sau pruning, nhận {len(pruned)}"
    assert [s[1] for s in pruned] == [s.num for s in PRUNED_SPHERES_7]
    return True

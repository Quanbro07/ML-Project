"""Bảng màu, font chữ đa nền tảng (Windows/Linux, không cần LaTeX) và thông số đồ họa chuẩn."""

import os
import platform

# --- Bảng màu chuẩn 3Blue1Brown theo kịch bản ---
BG_COLOR = "#14141F"
GRID_COLOR = "#252538"
TEXT_PRIMARY = "#F4F6FB"
TEXT_MUTED = "#A6B0C3"

COLOR_CLASS_A = "#58C4DD"   # Lớp A: Tròn xanh
COLOR_CLASS_B = "#FF8C42"   # Lớp B: Vuông cam
COLOR_TEST = "#FC6255"      # Điểm test: Tam giác đỏ / cảnh báo
COLOR_ACCENT = "#F7D154"    # Vàng nhấn (highlight công thức / kết quả thắng)
COLOR_GREEN = "#83C167"     # Xanh lá (cải tiến / tỷ lệ nén / độ bền)
COLOR_PURPLE = "#B18CFE"    # Tím nhấn (Gower / bổ trợ)
COLOR_CARD_BG = "#1D1E2E"
COLOR_CARD_BORDER = "#343754"

# --- Thông số hình học ---
SPHERE_FILL_OPACITY = 0.15
SPHERE_STROKE_WIDTH = 2.5
SPHERE_HIGHLIGHT_STROKE = 5.0
POINT_RADIUS = 0.085
CENTER_RADIUS = 0.105
SQUARE_SIDE = 0.17
TRIANGLE_SCALE = 0.17

# --- Hệ trục chuẩn (khớp 16:9 của ManimGL) ---
PLANE_X_RANGE = (-6.0, 6.0, 1.0)
PLANE_Y_RANGE = (-3.2, 3.2, 1.0)


def resolve_vn_font() -> str:
    """Tự động chọn font hỗ trợ tiếng Việt + ký hiệu toán Unicode trên Windows & Linux.
    Cho phép ghi đè cục bộ qua biến môi trường MANIM_FONT mà không cần sửa code Git.
    """
    override = os.environ.get("MANIM_FONT", "").strip()
    if override:
        return override
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        return "Segoe UI"
    if "darwin" in sys_name:
        return "Arial"
    return "DejaVu Sans"


FONT_MAIN = resolve_vn_font()

# Kích thước chữ chuẩn (Pango font_size)
FS_TITLE = 34
FS_SUBTITLE = 23
FS_BODY = 20
FS_LABEL = 19
FS_SMALL = 16
FS_CITATION = 14


def class_color(label: str) -> str:
    return COLOR_CLASS_A if label == "A" else COLOR_CLASS_B

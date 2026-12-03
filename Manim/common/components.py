"""Các thành phần đồ họa ManimGL dùng chung (không dùng LaTeX, tương thích Windows & Linux)."""

import numpy as np
from manimlib import *
from common.styles import (
    COLOR_ACCENT,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_TEST,
    CENTER_RADIUS,
    FONT_MAIN,
    FS_BODY,
    FS_CITATION,
    FS_LABEL,
    FS_SMALL,
    POINT_RADIUS,
    SPHERE_FILL_OPACITY,
    SPHERE_STROKE_WIDTH,
    SQUARE_SIDE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TRIANGLE_SCALE,
    class_color,
)
from common.data_contract import PointSpec, SphereSpec


def vn_text(
    content: str,
    font_size: int = FS_BODY,
    color: str = TEXT_PRIMARY,
    t2c: dict | None = None,
    weight: str = "NORMAL",
) -> Text:
    """Tạo văn bản tiếng Việt / công thức Unicode qua ManimPango (không cần LaTeX)."""
    kwargs = dict(font=FONT_MAIN, font_size=font_size, color=color)
    if t2c:
        kwargs["t2c"] = t2c
    if weight and weight.upper() == "BOLD":
        kwargs["weight"] = BOLD
    return Text(content, **kwargs)


def make_data_point(spec: PointSpec, is_center: bool = False, opacity: float = 0.85) -> VMobject:
    """Tạo điểm dữ liệu Lớp A (tròn xanh) hoặc Lớp B (vuông cam)."""
    pos = np.array([spec.x, spec.y, 0.0])
    col = class_color(spec.label)
    if spec.label == "A":
        radius = CENTER_RADIUS if is_center else POINT_RADIUS
        mob = Dot(point=pos, radius=radius, color=col)
        mob.set_fill(col, opacity=opacity)
        if is_center:
            mob.set_stroke(WHITE, width=1.2, opacity=0.9)
    else:
        side = SQUARE_SIDE * (1.2 if is_center else 1.0)
        mob = Square(side_length=side)
        mob.move_to(pos)
        mob.set_fill(col, opacity=opacity)
        mob.set_stroke(WHITE if is_center else col, width=1.2 if is_center else 0.8)
    return mob


def make_test_triangle(
    pos: tuple[float, float],
    color: str = COLOR_TEST,
    scale: float = TRIANGLE_SCALE,
) -> Polygon:
    """Tạo điểm kiểm tra mới (Tam giác đỏ dₜ)."""
    tri = RegularPolygon(n=3)
    tri.set_height(scale * 1.9)
    tri.set_fill(color, opacity=1.0)
    tri.set_stroke(WHITE, width=1.6)
    tri.move_to(np.array([pos[0], pos[1], 0.0]))
    return tri


class HypersphereMobject(VGroup):
    """Hình cầu đại diện <Cls, Sim, Num, Rep> dùng chung giữa Cảnh 2, 3, 4, 5."""

    def __init__(self, spec: SphereSpec, show_num: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.base_color = class_color(spec.label)
        center_3d = np.array([spec.center[0], spec.center[1], 0.0])

        self.circle = Circle(radius=spec.radius)
        self.circle.move_to(center_3d)
        self.circle.set_fill(self.base_color, opacity=SPHERE_FILL_OPACITY)
        self.circle.set_stroke(self.base_color, width=SPHERE_STROKE_WIDTH, opacity=0.9)

        self.center_dot = make_data_point(
            PointSpec(spec.center[0], spec.center[1], spec.label),
            is_center=True,
            opacity=1.0,
        )

        self.num_label = vn_text(
            f"Num={spec.num}",
            font_size=FS_SMALL,
            color=self.base_color,
            weight="BOLD",
        )
        self.num_label.next_to(self.circle, UP, buff=0.08)

        self.add(self.circle, self.center_dot)
        if show_num:
            self.add(self.num_label)

    def get_center_3d(self) -> np.ndarray:
        return np.array([self.spec.center[0], self.spec.center[1], 0.0])


def make_rule_banner(title: str, subtitle: str = "", accent: str = COLOR_ACCENT) -> VGroup:
    """Khung giải thích cô đọng (banner / insight card)."""
    t_mob = vn_text(title, font_size=FS_LABEL, color=accent, weight="BOLD")
    if subtitle:
        s_mob = vn_text(subtitle, font_size=FS_SMALL, color=TEXT_PRIMARY)
        content = VGroup(t_mob, s_mob).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    else:
        content = VGroup(t_mob)

    box = RoundedRectangle(
        width=content.get_width() + 0.50,
        height=content.get_height() + 0.30,
        corner_radius=0.14,
    )
    box.set_fill(COLOR_CARD_BG, opacity=0.93)
    box.set_stroke(accent, width=1.8, opacity=0.92)
    content.move_to(box.get_center())
    return VGroup(box, content)


def make_takeaway_strip(text_str: str, accent: str = COLOR_ACCENT, max_width: float = 12.2) -> VGroup:
    """Thanh kết luận cô đọng đặt ở cạnh dưới mỗi chương phân tích."""
    lbl = vn_text(text_str, font_size=FS_SMALL + 1, color=TEXT_PRIMARY, weight="BOLD")
    if lbl.get_width() > max_width - 0.6:
        lbl.scale_to_fit_width(max_width - 0.6)
    box = RoundedRectangle(
        width=lbl.get_width() + 0.55,
        height=lbl.get_height() + 0.24,
        corner_radius=0.12,
    )
    box.set_fill(COLOR_CARD_BG, opacity=0.95)
    box.set_stroke(accent, width=1.6, opacity=0.9)
    lbl.move_to(box.get_center())
    return VGroup(box, lbl)


def make_citation_footer(text_str: str) -> Text:
    """Dòng trích dẫn nhỏ ở góc dưới bên phải."""
    foot = vn_text(text_str, font_size=FS_CITATION, color=TEXT_MUTED)
    foot.to_corner(DR, buff=0.20)
    return foot

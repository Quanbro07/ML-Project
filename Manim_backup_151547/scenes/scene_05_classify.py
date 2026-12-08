"""CẢNH 5 (4:25 – 5:20) | Phân loại mẫu mới với 3 Luật hình học (cô đọng, khớp Mục 2.4 & 2.5 báo cáo).

Chạy trực tiếp trên Windows & Linux (không cần đặt PYTHONPATH):
    cd Manim
    manimgl scenes/scene_05_classify.py Scene05Classification

Xuất video 1080p60:
    cd Manim
    manimgl scenes/scene_05_classify.py Scene05Classification -w --hd
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manimlib import *

from common.base_scene import KNNBaseScene
from common.components import (
    HypersphereMobject,
    make_citation_footer,
    make_rule_banner,
    make_test_triangle,
    vn_text,
)
from common.data_contract import SCENE5_TEST_POINTS
from common.styles import (
    COLOR_ACCENT,
    COLOR_CLASS_A,
    COLOR_CLASS_B,
    COLOR_GREEN,
    COLOR_TEST,
    FS_LABEL,
    FS_SMALL,
    FS_TITLE,
    SPHERE_FILL_OPACITY,
    SPHERE_HIGHLIGHT_STROKE,
    SPHERE_STROKE_WIDTH,
    TEXT_MUTED,
    TEXT_PRIMARY,
)


class Scene05Classification(KNNBaseScene):
    """Minh họa 3 Luật hình học phân loại mẫu mới trong kNNModel (không dùng LaTeX)."""

    SPEED_SCALE = 1.0
    TIMING = {
        # (4:25 - 4:35) Ẩn toàn bộ điểm huấn luyện, giữ lại 7 hình cầu đại diện + tốc độ O(|M|m)
        "intro_hold_points": 1.2,
        "intro_fade_points": 1.8,
        "intro_pause": 1.8,

        # (4:35 - 4:48) Luật 1: Đơn bao phủ
        "rule1_banner": 0.9,
        "rule1_drop": 1.0,
        "rule1_highlight": 1.1,
        "rule1_recolor": 0.9,
        "rule1_pause": 2.2,

        # (4:48 - 5:02) Luật 2: Đa bao phủ (vùng giao Num=9 vs Num=6)
        "rule2_banner": 0.9,
        "rule2_drop": 1.0,
        "rule2_pop_nums": 1.1,
        "rule2_compare": 1.2,
        "rule2_recolor": 0.9,
        "rule2_pause": 2.4,

        # (5:02 - 5:20) Luật 3: Nằm ngoài tất cả — Δ(dₜ, dⱼ) = d(dₜ, dⱼ) − Sim(dⱼ)
        "rule3_banner": 0.9,
        "rule3_drop": 1.0,
        "rule3_rays_to_centers": 1.3,
        "rule3_fade_radii": 1.4,
        "rule3_formula": 1.2,
        "rule3_winner_glow": 1.3,
        "rule3_recolor": 0.9,
        "rule3_pause": 3.0,

        "outro_fade": 0.9,
    }

    def construct(self):
        plane = self.build_subtle_plane()
        spheres_map = self.build_pruned_spheres_map(show_num=True)
        spheres_group = VGroup(*spheres_map.values())
        training_points = self.build_pruned_points_group()
        footer = make_citation_footer("Sec. 2.4–2.5: Three Classification Rules — kNNModel (Guo et al., 2003)")

        self.add(plane, spheres_group, training_points, footer)
        self.pause("intro_hold_points")

        # (4:25 - 4:35) Xóa sạch điểm gốc → chỉ giữ 7 đại diện + thẻ độ phức tạp O(|M|m)
        intro_banner = make_rule_banner(
            "Classifying a new query dₜ with only |M| = 7 spheres",
            "Raw training set discarded — query cost drops from O(n·m) to O(|M|·m)",
            accent=COLOR_GREEN,
        ).to_corner(UL, buff=0.28)

        self.play(
            FadeOut(training_points, lag_ratio=0.03),
            FadeIn(intro_banner, shift=DOWN * 0.15),
            run_time=self.dur("intro_fade_points"),
        )
        self.pause("intro_pause")

        # =====================================================================
        # LUẬT 1 — ĐƠN BAO PHỦ
        # =====================================================================
        rule1_banner = make_rule_banner(
            "Rule 1 — Single Coverage: d(dₜ, dⱼ) ≤ Sim(dⱼ)",
            "Falls inside exactly one sphere → assign that sphere's class directly",
            accent=COLOR_CLASS_A,
        ).to_corner(UL, buff=0.28)

        self.play(ReplacementTransform(intro_banner, rule1_banner), run_time=self.dur("rule1_banner"))

        t1_pos = SCENE5_TEST_POINTS["rule1_single"]
        t1 = make_test_triangle(t1_pos, color=COLOR_TEST)
        t1_tag = vn_text("dₜ₁", font_size=FS_SMALL, color=COLOR_TEST, weight="BOLD").next_to(t1, UR, buff=0.06)

        self.play(GrowFromCenter(t1), FadeIn(t1_tag), run_time=self.dur("rule1_drop"))

        target_s1: HypersphereMobject = spheres_map["P5"]  # Xanh, Num = 3
        self.play(
            target_s1.circle.animate.set_stroke(COLOR_CLASS_A, width=SPHERE_HIGHLIGHT_STROKE).set_fill(
                COLOR_CLASS_A, opacity=0.34
            ),
            run_time=self.dur("rule1_highlight"),
        )
        self.play(
            t1.animate.set_fill(COLOR_CLASS_A, opacity=1.0),
            t1_tag.animate.set_color(COLOR_CLASS_A),
            run_time=self.dur("rule1_recolor"),
        )
        self.pause("rule1_pause")

        self.play(
            target_s1.circle.animate.set_stroke(COLOR_CLASS_A, width=SPHERE_STROKE_WIDTH).set_fill(
                COLOR_CLASS_A, opacity=SPHERE_FILL_OPACITY
            ),
            t1.animate.set_opacity(0.45),
            t1_tag.animate.set_opacity(0.45),
            run_time=0.6 * self.SPEED_SCALE,
        )

        # =====================================================================
        # LUẬT 2 — ĐA BAO PHỦ
        # =====================================================================
        rule2_banner = make_rule_banner(
            "Rule 2 — Multiple Coverage (Overlap)",
            "Pick the sphere with largest Num (tie-break → smaller radius Sim)",
            accent=COLOR_ACCENT,
        ).to_corner(UL, buff=0.28)

        self.play(ReplacementTransform(rule1_banner, rule2_banner), run_time=self.dur("rule2_banner"))

        t2_pos = SCENE5_TEST_POINTS["rule2_overlap"]
        t2 = make_test_triangle(t2_pos, color=COLOR_TEST)
        t2_tag = vn_text("dₜ₂", font_size=FS_SMALL, color=COLOR_TEST, weight="BOLD").next_to(t2, DOWN, buff=0.10)

        self.play(GrowFromCenter(t2), FadeIn(t2_tag), run_time=self.dur("rule2_drop"))

        s_blue = spheres_map["P1"]    # Xanh, Num = 9
        s_orange = spheres_map["P3"]  # Cam,  Num = 6

        big_9 = vn_text("9", font_size=FS_TITLE + 10, color=COLOR_CLASS_A, weight="BOLD")
        big_9.move_to(s_blue.get_center_3d() + LEFT * 0.45 + UP * 0.45)

        big_6 = vn_text("6", font_size=FS_TITLE + 10, color=COLOR_CLASS_B, weight="BOLD")
        big_6.move_to(s_orange.get_center_3d() + RIGHT * 0.45 + UP * 0.45)

        self.play(
            s_blue.circle.animate.set_stroke(COLOR_CLASS_A, width=SPHERE_HIGHLIGHT_STROKE).set_fill(
                COLOR_CLASS_A, opacity=0.28
            ),
            s_orange.circle.animate.set_stroke(COLOR_CLASS_B, width=SPHERE_HIGHLIGHT_STROKE).set_fill(
                COLOR_CLASS_B, opacity=0.28
            ),
            FadeIn(big_9, scale=1.35),
            FadeIn(big_6, scale=1.35),
            run_time=self.dur("rule2_pop_nums"),
        )

        cmp_badge = make_rule_banner(
            "Num: 9 > 6  →  Assign Blue Class",
            "Larger neighborhood carries stronger training evidence",
            accent=COLOR_CLASS_A,
        )
        cmp_badge.next_to(VGroup(s_blue.circle, s_orange.circle), DOWN, buff=0.20)

        self.play(
            FadeIn(cmp_badge, shift=UP * 0.15),
            big_9.animate.scale(1.25).set_color(COLOR_ACCENT),
            big_6.animate.set_opacity(0.35),
            s_orange.circle.animate.set_stroke(COLOR_CLASS_B, width=SPHERE_STROKE_WIDTH).set_fill(
                COLOR_CLASS_B, opacity=0.10
            ),
            run_time=self.dur("rule2_compare"),
        )

        self.play(
            t2.animate.set_fill(COLOR_CLASS_A, opacity=1.0),
            t2_tag.animate.set_color(COLOR_CLASS_A),
            run_time=self.dur("rule2_recolor"),
        )
        self.pause("rule2_pause")

        self.play(
            FadeOut(VGroup(big_9, big_6, cmp_badge)),
            s_blue.circle.animate.set_stroke(COLOR_CLASS_A, width=SPHERE_STROKE_WIDTH).set_fill(
                COLOR_CLASS_A, opacity=SPHERE_FILL_OPACITY
            ),
            s_orange.circle.animate.set_fill(COLOR_CLASS_B, opacity=SPHERE_FILL_OPACITY),
            t2.animate.set_opacity(0.45),
            t2_tag.animate.set_opacity(0.45),
            run_time=0.7 * self.SPEED_SCALE,
        )

        # =====================================================================
        # LUẬT 3 — NẰM NGOÀI TẤT CẢ
        # =====================================================================
        rule3_banner = make_rule_banner(
            "Rule 3 — Outside All Spheres",
            "Pick the sphere with nearest surface boundary: Δ = d(dₜ, dⱼ) − Sim(dⱼ)",
            accent=COLOR_TEST,
        ).to_corner(UL, buff=0.28)

        self.play(ReplacementTransform(rule2_banner, rule3_banner), run_time=self.dur("rule3_banner"))

        t3_pos = SCENE5_TEST_POINTS["rule3_outside"]
        t3_3d = np.array([t3_pos[0], t3_pos[1], 0.0])
        t3 = make_test_triangle(t3_pos, color=COLOR_TEST)
        t3_tag = vn_text("dₜ₃", font_size=FS_SMALL, color=COLOR_TEST, weight="BOLD").next_to(t3, UP, buff=0.10)

        self.play(GrowFromCenter(t3), FadeIn(t3_tag), run_time=self.dur("rule3_drop"))

        cand_orange = spheres_map["P3"]
        cand_blue = spheres_map["P5"]

        def split_center_and_boundary(sphere: HypersphereMobject):
            c = sphere.get_center_3d()
            vec = t3_3d - c
            dist_val = float(np.linalg.norm(vec))
            unit = vec / dist_val
            boundary_pt = c + unit * sphere.spec.radius
            full_dashed = DashedLine(t3_3d, c, dash_length=0.10, color=TEXT_MUTED, stroke_width=2.2)
            inner_radius = DashedLine(c, boundary_pt, dash_length=0.08, color=TEXT_MUTED, stroke_width=2.0)
            outer_seg = Line(t3_3d, boundary_pt, color=sphere.base_color, stroke_width=4.5)
            boundary_dot = Dot(boundary_pt, radius=0.065, color=COLOR_ACCENT)
            gap_val = dist_val - sphere.spec.radius
            return full_dashed, inner_radius, outer_seg, boundary_dot, dist_val, gap_val

        o_full, o_inner, o_outer, o_bdot, o_d, o_gap = split_center_and_boundary(cand_orange)
        b_full, b_inner, b_outer, b_bdot, b_d, b_gap = split_center_and_boundary(cand_blue)

        self.play(ShowCreation(o_full), ShowCreation(b_full), run_time=self.dur("rule3_rays_to_centers"))

        self.remove(o_full, b_full)
        self.add(o_inner, b_inner)

        lbl_o = vn_text(f"Δ={o_gap:.2f}", font_size=FS_LABEL, color=COLOR_CLASS_B, weight="BOLD")
        lbl_o.next_to(o_outer.get_center(), UR, buff=0.08)
        lbl_b = vn_text(f"Δ={b_gap:.2f}", font_size=FS_LABEL, color=COLOR_CLASS_A, weight="BOLD")
        lbl_b.next_to(b_outer.get_center(), DL, buff=0.08)

        self.play(
            o_inner.animate.set_stroke(opacity=0.20),
            b_inner.animate.set_stroke(opacity=0.20),
            ShowCreation(o_outer),
            ShowCreation(b_outer),
            FadeIn(o_bdot),
            FadeIn(b_bdot),
            FadeIn(lbl_o),
            FadeIn(lbl_b),
            run_time=self.dur("rule3_fade_radii"),
        )

        # Giải thích cô đọng điểm hay: tâm Xanh gần hơn một chút nhưng biên Cam gần hơn hẳn!
        formula_card = make_rule_banner(
            f"Δ Orange ({o_d:.2f} − 1.15 = {o_gap:.2f})  <  Δ Blue ({b_d:.2f} − 0.80 = {b_gap:.2f})",
            "Measured to nearest boundary instead of center → assign Orange sphere",
            accent=COLOR_ACCENT,
        ).to_corner(DL, buff=0.28)

        self.play(FadeIn(formula_card, shift=UP * 0.15), run_time=self.dur("rule3_formula"))

        self.play(
            o_outer.animate.set_stroke(COLOR_ACCENT, width=6.5),
            cand_orange.circle.animate.set_stroke(COLOR_CLASS_B, width=SPHERE_HIGHLIGHT_STROKE).set_fill(
                COLOR_CLASS_B, opacity=0.34
            ),
            b_outer.animate.set_stroke(opacity=0.28),
            lbl_b.animate.set_opacity(0.35),
            run_time=self.dur("rule3_winner_glow"),
        )

        self.play(
            t3.animate.set_fill(COLOR_CLASS_B, opacity=1.0),
            t3_tag.animate.set_color(COLOR_CLASS_B),
            run_time=self.dur("rule3_recolor"),
        )
        self.pause("rule3_pause")

        self.play(FadeOut(Group(*self.mobjects)), run_time=self.dur("outro_fade"))

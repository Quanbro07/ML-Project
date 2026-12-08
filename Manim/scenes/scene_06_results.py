"""CẢNH 6 | Kết quả thực nghiệm UCI, 2 Phân tích Phản biện sâu (Quá khớp r=0 & Euclidean→HEOM/Gower) & Kết thúc.

Đồng bộ 100% số liệu từ báo cáo ML_report.pdf (Bảng 3, 4, 8, 9, 10, 12, 13).
Chạy trực tiếp trên Windows & Linux (không cần đặt PYTHONPATH, không cần LaTeX):
    cd Manim
    manimgl scenes/scene_06_results.py Scene06ResultsAndOutro

Xuất video 1080p60:
    cd Manim
    manimgl scenes/scene_06_results.py Scene06ResultsAndOutro -w --hd
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from manimlib import *

from common.base_scene import KNNBaseScene
from common.components import (
    make_citation_footer,
    make_rule_banner,
    make_takeaway_strip,
    vn_text,
)
from common.data_contract import (
    EXPERIMENT_SUMMARY,
    METRIC_IMPROVEMENT,
    NOISE_20_DROP_DATA,
    NOMINAL_ANATOMY,
    OVERFIT_CLEAN_DATA,
    SCENE6_DATA_SOURCE,
    TEAM_MEMBERS,
    UCI_DATASETS,
)
from common.styles import (
    COLOR_ACCENT,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_CLASS_A,
    COLOR_CLASS_B,
    COLOR_GREEN,
    COLOR_PURPLE,
    COLOR_TEST,
    FS_BODY,
    FS_CITATION,
    FS_LABEL,
    FS_SMALL,
    FS_SUBTITLE,
    FS_TITLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
)


class Scene06ResultsAndOutro(KNNBaseScene):
    """4 chương hoàn chỉnh cho Cảnh 6 (~65–75s mặc định, tùy chỉnh tự do bằng TIMING / SPEED_SCALE)."""

    SPEED_SCALE = 1.0
    TIMING = {
        # Chương 6.1: Kết quả tái lập trên 6 bộ dữ liệu UCI (Bảng 3 & 4)
        "p1_title_in": 0.9,
        "p1_compress_full": 0.9,
        "p1_compress_shrink": 1.8,
        "p1_acc_bars": 1.8,
        "p1_takeaway": 1.0,
        "p1_pause": 4.2,
        "p1_fade_out": 0.8,

        # Chương 6.2: Phản biện 1 — Quá khớp tại r=0 & Stress-test 20% nhiễu (Bảng 8 & 9)
        "p2_title_in": 0.9,
        "p2_clean_bars": 1.8,
        "p2_noise_bars": 2.0,
        "p2_takeaway": 1.0,
        "p2_pause": 4.8,
        "p2_fade_out": 0.8,

        # Chương 6.3: Phản biện 2 — Bước nhảy √2 của Euclidean OHE & Cải tiến HEOM/Gower (Bảng 10 & 12)
        "p3_title_in": 0.9,
        "p3_sphere_in": 1.0,
        "p3_jump_distort": 1.6,
        "p3_metric_chart": 2.0,
        "p3_takeaway": 1.0,
        "p3_pause": 5.0,
        "p3_fade_out": 0.8,

        # Chương 6.4: Màn hình kết (End Screen — Tài liệu tham khảo + 5 thành viên Bảng 13)
        "p4_refs_in": 1.2,
        "p4_team_in": 1.1,
        "p4_hold": 4.5,
    }

    def construct(self):
        self._part1_uci_results()
        self._part2_overfit_and_noise()
        self._part3_nominal_and_heom_gower()
        self._part4_end_screen()

    # =========================================================================
    # CHƯƠNG 6.1: KẾT QUẢ TÁI LẬP 6 BỘ DỮ LIỆU UCI (BẢNG 3 & BẢNG 4)
    # =========================================================================
    def _part1_uci_results(self):
        data = EXPERIMENT_SUMMARY[SCENE6_DATA_SOURCE]
        comp_pct = data["compression_pct"]
        rem_pct = data["remaining_pct"]
        acc_dict = data["accuracy"]

        title = vn_text(
            "1. Reproduction Results on 6 UCI Benchmarks",
            font_size=FS_TITLE,
            color=TEXT_PRIMARY,
            weight="BOLD",
        ).to_edge(UP, buff=0.32)

        chips = vn_text(
            "  •  ".join(UCI_DATASETS),
            font_size=FS_SMALL,
            color=TEXT_MUTED,
        ).next_to(title, DOWN, buff=0.12)

        footer = make_citation_footer(data["source_note"])

        self.play(
            FadeIn(title, shift=DOWN * 0.15),
            FadeIn(chips),
            FadeIn(footer),
            run_time=self.dur("p1_title_in"),
        )

        # --- Khung trái: Co kích thước mô hình (Bảng 4) ---
        left_panel = RoundedRectangle(width=5.8, height=4.25, corner_radius=0.18)
        left_panel.set_fill(COLOR_CARD_BG, opacity=0.88).set_stroke(COLOR_CARD_BORDER, width=1.6)
        left_panel.move_to(LEFT * 3.15 + DOWN * 0.18)

        left_h = vn_text(
            "Training Data Reduction (r = 1)",
            font_size=FS_SUBTITLE - 2,
            color=COLOR_GREEN,
            weight="BOLD",
        ).move_to(left_panel.get_top() + DOWN * 0.42)

        bar_max_w = 4.6
        bar_h = 0.68
        bar_bg = RoundedRectangle(width=bar_max_w, height=bar_h, corner_radius=0.10)
        bar_bg.set_fill("#26283D", opacity=1.0).set_stroke(COLOR_CARD_BORDER, width=1.2)
        bar_bg.move_to(left_panel.get_center() + UP * 0.55)

        bar_fill = Rectangle(width=bar_max_w - 0.08, height=bar_h - 0.08)
        bar_fill.set_fill(COLOR_CLASS_A, opacity=0.92).set_stroke(width=0)
        bar_fill.align_to(bar_bg, LEFT).shift(RIGHT * 0.04)
        bar_fill.set_y(bar_bg.get_y())

        size_lbl = vn_text(
            f"Standard kNN: {data['orig_samples_avg']:.1f} samples (100%)",
            font_size=FS_SMALL + 1,
            color=TEXT_PRIMARY,
            weight="BOLD",
        ).next_to(bar_bg, DOWN, buff=0.22)

        self.play(
            FadeIn(left_panel),
            FadeIn(left_h),
            FadeIn(bar_bg),
            GrowFromEdge(bar_fill, LEFT),
            FadeIn(size_lbl),
            run_time=self.dur("p1_compress_full"),
        )

        target_w = max(0.32, (bar_max_w - 0.08) * (rem_pct / 100.0))
        shrunk_bar = Rectangle(width=target_w, height=bar_h - 0.08)
        shrunk_bar.set_fill(COLOR_GREEN, opacity=0.95).set_stroke(width=0)
        shrunk_bar.align_to(bar_bg, LEFT).shift(RIGHT * 0.04)
        shrunk_bar.set_y(bar_bg.get_y())

        new_size_lbl = vn_text(
            f"kNNModel: {data['reps_avg']:.1f} representatives (only {rem_pct:.1f}%)",
            font_size=FS_SMALL + 1,
            color=COLOR_GREEN,
            weight="BOLD",
        ).next_to(bar_bg, DOWN, buff=0.22)

        comp_badge = make_rule_banner(
            f"Reduction Rate: {comp_pct:.1f}%  (range {data['comp_range_text']})",
            "Over 90% storage saved → 10–20× faster query inference",
            accent=COLOR_GREEN,
        )
        if comp_badge.get_width() > 5.3:
            comp_badge.scale_to_fit_width(5.3)
        comp_badge.move_to(left_panel.get_bottom() + UP * 0.88)

        self.play(
            Transform(bar_fill, shrunk_bar),
            Transform(size_lbl, new_size_lbl),
            FadeIn(comp_badge, shift=UP * 0.15),
            run_time=self.dur("p1_compress_shrink"),
        )

        # --- Khung phải: Biểu đồ độ chính xác trung bình (Bảng 3) ---
        right_panel = RoundedRectangle(width=5.8, height=4.25, corner_radius=0.18)
        right_panel.set_fill(COLOR_CARD_BG, opacity=0.88).set_stroke(COLOR_CARD_BORDER, width=1.6)
        right_panel.move_to(RIGHT * 3.15 + DOWN * 0.18)

        right_h = vn_text(
            "Average Classification Accuracy (%)",
            font_size=FS_SUBTITLE - 2,
            color=COLOR_ACCENT,
            weight="BOLD",
        ).move_to(right_panel.get_top() + DOWN * 0.42)

        baseline_y = right_panel.get_bottom()[1] + 1.05
        baseline = Line(
            np.array([right_panel.get_left()[0] + 0.55, baseline_y, 0.0]),
            np.array([right_panel.get_right()[0] - 0.55, baseline_y, 0.0]),
            color=TEXT_MUTED,
            stroke_width=1.8,
        )

        models = list(acc_dict.items())
        bar_colors = [TEXT_MUTED, COLOR_CLASS_B, COLOR_CLASS_A]
        x_offsets = [-1.65, 0.0, 1.65]
        cx = right_panel.get_center()[0]

        bars_anims = []
        right_group = VGroup(right_panel, right_h, baseline)

        for (name, val), col, dx in zip(models, bar_colors, x_offsets):
            norm_h = 0.55 + ((val - 75.0) / 10.0) * 1.85
            norm_h = max(0.5, min(2.35, norm_h))
            b = Rectangle(width=1.05, height=norm_h)
            b.set_fill(col, opacity=0.90)
            b.set_stroke(WHITE if name == "kNNModel" else col, width=2.2 if name == "kNNModel" else 1.0)
            b.move_to(np.array([cx + dx, baseline_y + norm_h / 2.0, 0.0]))

            v_lbl = vn_text(
                f"{val:.1f}%",
                font_size=FS_LABEL,
                color=COLOR_ACCENT if name == "kNNModel" else TEXT_PRIMARY,
                weight="BOLD",
            ).next_to(b, UP, buff=0.09)

            n_lbl = vn_text(
                name,
                font_size=FS_SMALL,
                color=COLOR_CLASS_A if name == "kNNModel" else TEXT_MUTED,
                weight="BOLD" if name == "kNNModel" else "NORMAL",
            ).next_to(b, DOWN, buff=0.14)

            right_group.add(b, v_lbl, n_lbl)
            bars_anims.append(AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(v_lbl), FadeIn(n_lbl)))

        ref_line = vn_text(
            data["paper_ref_note"],
            font_size=FS_CITATION,
            color=TEXT_MUTED,
        ).move_to(right_panel.get_bottom() + UP * 0.34)
        right_group.add(ref_line)

        self.play(
            FadeIn(right_panel),
            FadeIn(right_h),
            ShowCreation(baseline),
            LaggedStart(*bars_anims, lag_ratio=0.20),
            FadeIn(ref_line),
            run_time=self.dur("p1_acc_bars"),
        )

        takeaway = make_takeaway_strip(
            "Takeaway 1: Compresses >90% of training data while matching or outperforming C5.0 and standard kNN.",
            accent=COLOR_GREEN,
        ).to_edge(DOWN, buff=0.52)

        self.play(FadeIn(takeaway, shift=UP * 0.12), run_time=self.dur("p1_takeaway"))
        self.pause("p1_pause")

        self.play(
            FadeOut(VGroup(title, chips, footer, left_panel, left_h, bar_bg, bar_fill, size_lbl, comp_badge, right_group, takeaway)),
            run_time=self.dur("p1_fade_out"),
        )

    # =========================================================================
    # CHƯƠNG 6.2: PHẢN BIỆN 1 — QUÁ KHỚP TẠI r=0 & STRESS-TEST 20% NHIỄU (BẢNG 8 & 9)
    # =========================================================================
    def _part2_overfit_and_noise(self):
        title = vn_text(
            "2. Critique 1: Overfitting at r = 0 & Label Noise Robustness",
            font_size=FS_TITLE - 2,
            color=COLOR_ACCENT,
            weight="BOLD",
        ).to_edge(UP, buff=0.32)

        sub = vn_text(
            "Verifying the geometric regularization role of error tolerance r > 0 (avg. across 6 UCI datasets)",
            font_size=FS_SMALL + 1,
            color=TEXT_MUTED,
        ).next_to(title, DOWN, buff=0.12)

        footer = make_citation_footer("Sec. 5.2 — Table 8 (Clean Data) & Table 9 (20% Label Noise Stress-Test)")

        self.play(
            FadeIn(title, shift=DOWN * 0.15),
            FadeIn(sub),
            FadeIn(footer),
            run_time=self.dur("p2_title_in"),
        )

        # --- Khung trái: Overfit Gap trên dữ liệu sạch (Bảng 8) ---
        left_panel = RoundedRectangle(width=5.8, height=4.25, corner_radius=0.18)
        left_panel.set_fill(COLOR_CARD_BG, opacity=0.88).set_stroke(COLOR_CARD_BORDER, width=1.6)
        left_panel.move_to(LEFT * 3.15 + DOWN * 0.18)

        left_h = vn_text(
            "Clean Data: Overfit Gap (Train − Test)",
            font_size=FS_BODY,
            color=COLOR_TEST,
            weight="BOLD",
        ).move_to(left_panel.get_top() + DOWN * 0.42)

        base_y_l = left_panel.get_bottom()[1] + 1.05
        base_l = Line(
            np.array([left_panel.get_left()[0] + 0.55, base_y_l, 0.0]),
            np.array([left_panel.get_right()[0] - 0.55, base_y_l, 0.0]),
            color=TEXT_MUTED,
            stroke_width=1.6,
        )

        d0 = OVERFIT_CLEAN_DATA["r0_n0"]
        d2 = OVERFIT_CLEAN_DATA["r2_n1"]
        cx_l = left_panel.get_center()[0]

        left_anims = []
        left_items = VGroup(left_panel, left_h, base_l)

        configs = [
            (d0, -1.35, COLOR_TEST, "55.4% singletons"),
            (d2,  1.35, COLOR_GREEN, "Only 13.0% singletons"),
        ]
        for cfg, dx, col, note in configs:
            # Train bar & Test bar cạnh nhau (scale [60, 100] -> [0.4, 2.2])
            h_tr = 0.35 + ((cfg["train"] - 60.0) / 40.0) * 1.45
            h_te = 0.35 + ((cfg["test"] - 60.0) / 40.0) * 1.45
            b_tr = Rectangle(width=0.62, height=h_tr).set_fill(col, opacity=0.40).set_stroke(col, width=1.8)
            b_te = Rectangle(width=0.62, height=h_te).set_fill(col, opacity=0.92).set_stroke(WHITE, width=1.4)
            b_tr.move_to(np.array([cx_l + dx - 0.36, base_y_l + h_tr / 2.0, 0.0]))
            b_te.move_to(np.array([cx_l + dx + 0.36, base_y_l + h_te / 2.0, 0.0]))

            gap_tag = vn_text(
                f"Gap {cfg['gap']:.1f}%",
                font_size=FS_SMALL + 1,
                color=col,
                weight="BOLD",
            ).next_to(VGroup(b_tr, b_te), UP, buff=0.10)

            name_tag = vn_text(cfg["label"], font_size=FS_SMALL, color=TEXT_PRIMARY, weight="BOLD")
            name_tag.move_to(np.array([cx_l + dx, base_y_l - 0.28, 0.0]))
            note_tag = vn_text(note, font_size=FS_CITATION, color=TEXT_MUTED)
            note_tag.move_to(np.array([cx_l + dx, base_y_l - 0.58, 0.0]))

            left_items.add(b_tr, b_te, gap_tag, name_tag, note_tag)
            left_anims.append(
                AnimationGroup(
                    GrowFromEdge(b_tr, DOWN),
                    GrowFromEdge(b_te, DOWN),
                    FadeIn(gap_tag),
                    FadeIn(name_tag),
                    FadeIn(note_tag),
                )
            )

        legend_l = vn_text("Light bar: Train  |  Solid bar: Test", font_size=FS_CITATION, color=TEXT_MUTED)
        legend_l.move_to(left_panel.get_top() + DOWN * 0.72) 
        left_items.add(legend_l)

        self.play(
            FadeIn(left_panel),
            FadeIn(left_h),
            FadeIn(legend_l),
            ShowCreation(base_l),
            LaggedStart(*left_anims, lag_ratio=0.35),
            run_time=self.dur("p2_clean_bars"),
        )

        # --- Khung phải: Stress-test tiêm 20% nhiễu nhãn (Bảng 9) ---
        right_panel = RoundedRectangle(width=5.8, height=4.25, corner_radius=0.18)
        right_panel.set_fill(COLOR_CARD_BG, opacity=0.88).set_stroke(COLOR_CARD_BORDER, width=1.6)
        right_panel.move_to(RIGHT * 3.15 + DOWN * 0.18)

        right_h = vn_text(
            "20% Label Noise: Accuracy Drop",
            font_size=FS_BODY,
            color=COLOR_CLASS_A,
            weight="BOLD",
        ).move_to(right_panel.get_top() + DOWN * 0.42)

        right_items = VGroup(right_panel, right_h)
        right_anims = []
        bar_x_left = right_panel.get_left()[0] + 2.05
        max_drop_w = 2.65  # ứng với 14%
        y_rows = [0.65, -0.08, -0.81, -1.54]
        row_colors = [COLOR_TEST, COLOR_CLASS_B, TEXT_MUTED, COLOR_GREEN]

        for item, y_pos, col in zip(NOISE_20_DROP_DATA, y_rows, row_colors):
            name_m = vn_text(
                item["name"],
                font_size=FS_SMALL,
                color=col if col == COLOR_GREEN else TEXT_PRIMARY,
                weight="BOLD" if col in (COLOR_GREEN, COLOR_TEST) else "NORMAL",
            )
            name_m.move_to(np.array([right_panel.get_left()[0] + 1.05, y_pos, 0.0]))

            w = max(0.35, (abs(item["drop"]) / 14.0) * max_drop_w)
            bar = Rectangle(width=w, height=0.40)
            bar.set_fill(col, opacity=0.90).set_stroke(WHITE if col == COLOR_GREEN else col, width=1.4)
            bar.move_to(np.array([bar_x_left + w / 2.0, y_pos, 0.0]))

            val_m = vn_text(
                f"{item['drop']:.1f}%",
                font_size=FS_SMALL,
                color=col,
                weight="BOLD",
            ).next_to(bar, RIGHT, buff=0.14)

            right_items.add(name_m, bar, val_m)
            right_anims.append(AnimationGroup(FadeIn(name_m), GrowFromEdge(bar, LEFT), FadeIn(val_m)))

        self.play(
            FadeIn(right_panel),
            FadeIn(right_h),
            LaggedStart(*right_anims, lag_ratio=0.22),
            run_time=self.dur("p2_noise_bars"),
        )

        takeaway = make_takeaway_strip(
            "Takeaway 2: Setting r > 0 acts as a geometric regularizer — cutting overfitting and keeping noise drop to −2.4%.",
            accent=COLOR_ACCENT,
        ).to_edge(DOWN, buff=0.52)

        self.play(FadeIn(takeaway, shift=UP * 0.12), run_time=self.dur("p2_takeaway"))
        self.pause("p2_pause")

        self.play(
            FadeOut(VGroup(title, sub, footer, left_items, right_items, takeaway)),
            run_time=self.dur("p2_fade_out"),
        )

    # =========================================================================
    # CHƯƠNG 6.3: PHẢN BIỆN 2 — BƯỚC NHẢY √2 CỦA EUCLIDEAN & CẢI TIẾN HEOM/GOWER (BẢNG 10 & 12)
    # =========================================================================
    def _part3_nominal_and_heom_gower(self):
        title = vn_text(
            "3. Critique 2: Euclidean Limits on Mixed Data & HEOM/Gower Metrics",
            font_size=FS_TITLE - 5,
            color=COLOR_TEST,
            weight="BOLD",
        ).to_edge(UP, buff=0.32)

        sub = vn_text(
            "One-Hot Encoding creates √2 jumps, dominating 87%–97% of squared distance and causing 99.9% ties",
            font_size=FS_SMALL + 1,
            color=TEXT_MUTED,
        ).next_to(title, DOWN, buff=0.12)

        footer = make_citation_footer("Sec. 5.3–5.4 — Tables 10 & 12 (Mixed Datasets: Heart & Aust)")

        self.play(
            FadeIn(title, shift=DOWN * 0.15),
            FadeIn(sub),
            FadeIn(footer),
            run_time=self.dur("p3_title_in"),
        )

        # --- Nửa trái: Minh họa hình cầu bị méo bởi bước nhảy √2 ---
        center = LEFT * 3.45 + DOWN * 0.05
        sphere = Circle(radius=1.18).move_to(center)
        sphere.set_fill(COLOR_CLASS_A, opacity=0.18).set_stroke(COLOR_CLASS_A, width=2.8)
        c_dot = Dot(center, radius=0.09, color=COLOR_CLASS_A)

        ax_x = Arrow(center + LEFT * 1.65, center + RIGHT * 1.95, buff=0, stroke_width=1.8, color=TEXT_MUTED)
        ax_y = Arrow(center + DOWN * 1.55, center + UP * 1.65, buff=0, stroke_width=1.8, color=TEXT_MUTED)
        lx = vn_text("Num [0,1]", font_size=FS_CITATION, color=TEXT_MUTED).next_to(ax_x, RIGHT, buff=0.06)
        ly = vn_text("Nominal (OHE)", font_size=FS_CITATION, color=COLOR_TEST).next_to(ax_y, UP, buff=0.06)

        self.play(
            ShowCreation(ax_x), ShowCreation(ax_y),
            FadeIn(lx), FadeIn(ly),
            ShowCreation(sphere), FadeIn(c_dot),
            run_time=self.dur("p3_sphere_in"),
        )

        nom_pt = Dot(center + RIGHT * 1.15 + UP * 1.15, radius=0.10, color=COLOR_TEST)
        jump_line = DashedLine(center, nom_pt.get_center(), dash_length=0.09, color=COLOR_TEST, stroke_width=2.8)
        sqrt2_lbl = vn_text("√2 Jump (Δd² = 2.0)", font_size=FS_SMALL, color=COLOR_TEST, weight="BOLD")
        sqrt2_lbl.next_to(jump_line.get_center(), UL, buff=0.10)

        warped = sphere.copy()
        warped.stretch(1.42, dim=0).stretch(0.66, dim=1).rotate(PI / 6)
        warped.set_stroke(COLOR_TEST, width=3.0).set_fill(COLOR_TEST, opacity=0.16)

        anatomy_note = vn_text(
            f"OHE share: Heart {NOMINAL_ANATOMY['heart_ohe_nonnum_pct']:.1f}%  |  Aust {NOMINAL_ANATOMY['aust_ohe_nonnum_pct']:.1f}%",
            font_size=FS_CITATION,
            color=COLOR_TEST,
        ).move_to(LEFT * 3.45 + DOWN * 2.05)

        self.play(
            FadeIn(nom_pt, scale=1.35),
            ShowCreation(jump_line),
            FadeIn(sqrt2_lbl),
            Transform(sphere, warped),
            FadeIn(anatomy_note),
            run_time=self.dur("p3_jump_distort"),
        )

        # --- Nửa phải: Biểu đồ cải thiện độ chính xác trên Heart & Aust (Bảng 12) ---
        right_panel = RoundedRectangle(width=6.0, height=4.15, corner_radius=0.18)
        right_panel.set_fill(COLOR_CARD_BG, opacity=0.88).set_stroke(COLOR_GREEN, width=1.6)
        right_panel.move_to(RIGHT * 3.05 + DOWN * 0.12)

        right_h = vn_text(
            "Proposal: Heterogeneous HEOM & Gower Metrics",
            font_size=FS_BODY,
            color=COLOR_GREEN,
            weight="BOLD",
        ).move_to(right_panel.get_top() + DOWN * 0.38)

        formula_mini = vn_text(
            "Caps categorical diff ≤ 1.0  •  Restores numeric weight ×2.7 (Heart), ×4.6 (Aust)",
            font_size=FS_CITATION,
            color=TEXT_MUTED,
        ).next_to(right_h, DOWN, buff=0.10)

        base_y = right_panel.get_bottom()[1] + 0.92
        base_line = Line(
            np.array([right_panel.get_left()[0] + 0.45, base_y, 0.0]),
            np.array([right_panel.get_right()[0] - 0.45, base_y, 0.0]),
            color=TEXT_MUTED,
            stroke_width=1.6,
        )

        # 2 cụm cột: Heart (trái) và Aust (phải)
        right_group = VGroup(right_panel, right_h, formula_mini, base_line)
        chart_anims = []
        cx = right_panel.get_center()[0]

        for ds_name, group_dx in [("Heart", -1.42), ("Aust", 1.42)]:
            vals = METRIC_IMPROVEMENT[ds_name]
            entries = [
                ("OHE",   vals["euclid_ohe"], TEXT_MUTED,   -0.72),
                ("HEOM",  vals["heom"],       COLOR_GREEN,   0.00),
                ("Gower", vals["gower"],      COLOR_PURPLE,  0.72),
            ]
            ds_lbl = vn_text(ds_name, font_size=FS_SMALL + 1, color=TEXT_PRIMARY, weight="BOLD")
            ds_lbl.move_to(np.array([cx + group_dx, base_y - 0.56, 0.0]))
            right_group.add(ds_lbl)

            for m_lbl, val, col, sub_dx in entries:
                # Map [74, 86] -> height [0.45, 2.05]
                h = 0.45 + ((val - 74.0) / 12.0) * 1.60
                b = Rectangle(width=0.58, height=h)
                b.set_fill(col, opacity=0.90).set_stroke(WHITE if col != TEXT_MUTED else col, width=1.4)
                b.move_to(np.array([cx + group_dx + sub_dx, base_y + h / 2.0, 0.0]))

                v_t = vn_text(f"{val:.1f}", font_size=FS_CITATION, color=col if col != TEXT_MUTED else TEXT_PRIMARY, weight="BOLD")
                v_t.next_to(b, UP, buff=0.07)
                m_t = vn_text(m_lbl, font_size=FS_CITATION - 1, color=col)
                m_t.move_to(np.array([cx + group_dx + sub_dx, base_y - 0.22, 0.0]))

                right_group.add(b, v_t, m_t)
                chart_anims.append(AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(v_t), FadeIn(m_t)))

        self.play(
            FadeIn(right_panel),
            FadeIn(right_h),
            FadeIn(formula_mini),
            ShowCreation(base_line),
            LaggedStart(*chart_anims, lag_ratio=0.14),
            run_time=self.dur("p3_metric_chart"),
        )

        takeaway = make_takeaway_strip(
            "Takeaway 3: HEOM & Gower remove √2 distortion, boosting accuracy by +4.8% (Heart) and +3.1% (Aust).",
            accent=COLOR_GREEN,
        ).to_edge(DOWN, buff=0.52)

        self.play(FadeIn(takeaway, shift=UP * 0.12), run_time=self.dur("p3_takeaway"))
        self.pause("p3_pause")

        self.play(FadeOut(Group(*self.mobjects)), run_time=self.dur("p3_fade_out"))

    # =========================================================================
    # CHƯƠNG 6.4: MÀN HÌNH KẾT (END SCREEN — ĐẦY ĐỦ 5 THÀNH VIÊN BẢNG 13)
    # =========================================================================
    def _part4_end_screen(self):
        heading = vn_text(
            "Thank you for watching!",
            font_size=FS_TITLE + 2,
            color=COLOR_CLASS_A,
            weight="BOLD",
        ).to_edge(UP, buff=0.72)

        ref_title = vn_text(
            "Key References",
            font_size=FS_SUBTITLE - 2,
            color=COLOR_ACCENT,
            weight="BOLD",
        )
        ref_1 = vn_text(
            "1. Guo et al., KNN Model-Based Approach in Classification, OTM Conf. (2003).",
            font_size=FS_SMALL + 1,
            color=TEXT_PRIMARY,
        )
        ref_2 = vn_text(
            "2. Wilson & Martinez, Improved Heterogeneous Distance Functions, JAIR (1997).",
            font_size=FS_SMALL + 1,
            color=TEXT_PRIMARY,
        )
        refs = VGroup(ref_title, ref_1, ref_2).arrange(DOWN, aligned_edge=LEFT, buff=0.20)
        refs.next_to(heading, DOWN, buff=0.55)

        org_line = vn_text(
            "Faculty of Information Technology — VNU-HCM University of Science",
            font_size=FS_BODY,
            color=TEXT_PRIMARY,
            weight="BOLD",
        )
        members_line = vn_text(
            "  •  ".join(TEAM_MEMBERS),
            font_size=FS_SMALL + 1,
            color=TEXT_MUTED,
        )
        hashtags = vn_text(
            "#fithcmus   #machinelearning   #ai   #ml",
            font_size=FS_LABEL,
            color=COLOR_CLASS_B,
            weight="BOLD",
        )
        bottom_block = VGroup(org_line, members_line, hashtags).arrange(DOWN, buff=0.22)
        bottom_block.to_edge(DOWN, buff=0.72)

        self.play(
            FadeIn(heading, shift=DOWN * 0.15),
            FadeIn(refs, shift=UP * 0.15),
            run_time=self.dur("p4_refs_in"),
        )
        self.play(
            FadeIn(bottom_block, shift=UP * 0.15),
            run_time=self.dur("p4_team_in"),
        )
        self.pause("p4_hold")

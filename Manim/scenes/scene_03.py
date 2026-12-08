"""Cảnh 3 (1:45–3:10): Xây dựng kNNModel bằng thuật toán tham lam 6 bước.

Chạy từ thư mục Manim:
    manimgl scenes/scene_03.py Scene03BuildingModel -w --hd
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from manimlib import (
    DOWN, LEFT, RIGHT, UL, UP,
    Circle, DashedLine, FadeIn, FadeOut, Group, GrowFromCenter, ImageMobject,
    Indicate, LaggedStart, Square, Transform, VGroup, color_to_rgb,
)
from PIL import Image
from scipy.spatial.distance import cdist

MANIM_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(MANIM_DIR), str(MANIM_DIR.parent)]

from common.base_scene import KNNBaseScene
from common.components import (
    HypersphereMobject,
    make_citation_footer,
    make_data_point,
    make_rule_banner,
    vn_text,
)
from common.data_contract import TRAINING_POINTS_36, PointSpec, SphereSpec
from common.styles import (
    BG_COLOR,
    COLOR_ACCENT,
    COLOR_CLASS_A,
    COLOR_GREEN,
    COLOR_PURPLE,
    COLOR_TEST,
    FS_SMALL,
    FS_TITLE,
    SPHERE_HIGHLIGHT_STROKE,
    TEXT_MUTED,
    class_color,
)
from Source.knn_model import KNNModel


def build_scene03_model() -> KNNModel:
    """Trả về mô hình trước pruning, cùng member_indices để Cảnh 4 tái sử dụng."""
    return KNNModel(r=0, N=0).fit(
        [(point.x, point.y) for point in TRAINING_POINTS_36],
        [point.label for point in TRAINING_POINTS_36],
    )


class Scene03BuildingModel(KNNBaseScene):
    TIMING = {
        "dataset": 4.0,
        "ungrouped": 10.0,
        "candidate_1": 17.0,
        "candidate_2": 25.0,
        "candidate_3": 34.0,
        "compare_num": 43.0,
        "compare_sim": 49.0,
        "lock_first": 56.0,
        "second_sphere": 63.0,
        "timelapse": 69.0,
        "summary": 79.0,
        "end": 85.0,
    }
    SIDEBAR = 4.45 * RIGHT
    DISPLAY_MIN_RADIUS = 0.20

    def construct(self):
        points = TRAINING_POINTS_36
        coordinates = [(point.x, point.y) for point in points]
        labels = np.array([point.label for point in points])
        if (
            len(points) != 36
            or set(labels) != {"A", "B"}
            or len(set(coordinates)) != len(points)
            or not np.isfinite(coordinates).all()
        ):
            raise ValueError("Cảnh 3 cần 36 tọa độ 2D khác nhau thuộc hai lớp A và B.")

        fitted = build_scene03_model()
        self.model = fitted.representatives_
        self.total_points = fitted.n_train_samples_

        # Ma trận dùng chung cho heatmap và lịch sử mở rộng ở vòng đầu.
        # Các vòng lặp rút gọn lấy trực tiếp đại diện và member_indices từ mô hình.
        distances = cdist(coordinates, coordinates)
        neighbors = np.argsort(distances, axis=1, kind="stable")
        stop = (labels[neighbors] != labels[:, None]).argmax(axis=1)
        point_ids = np.arange(self.total_points)
        radii = distances[point_ids, neighbors[point_ids, stop - 1]]
        first, second = self.model[:2]
        winner = first.member_indices[0]
        tied = point_ids[(stop == first.num) & (radii > first.sim)]
        rival = max(tied, key=lambda i: radii[i])
        other_class = min(
            point_ids[labels != first.cls], key=lambda i: (-stop[i], radii[i], i)
        )

        plane = self.build_subtle_plane()
        plane.scale(0.75).shift(2.25 * LEFT).set_z_index(-2)
        self.plot_origin = plane.c2p(0, 0)
        self.plot_unit = np.linalg.norm(plane.c2p(1, 0) - self.plot_origin)
        self.point_mobjects = [
            make_data_point(point, opacity=1.0)
            .set_stroke(class_color(point.label), width=1.5)
            .move_to(plane.c2p(point.x, point.y))
            for point in points
        ]
        self.hud = self._progress_panel(0)
        self.sphere_circles = []

        audio = MANIM_DIR / "assets" / "scene_03.mp3"
        if self.SPEED_SCALE == 1.0 and audio.is_file():
            self.add_sound(str(audio))

        # 0–17s: dữ liệu, ma trận khoảng cách và trạng thái ungrouped.
        self._initialize_dataset(plane, distances)

        # 17–43s: ba lân cận thuần lớp ở vòng đầu.
        for center, cue in zip(
            (other_class, rival, winner),
            ("candidate_2", "candidate_3", "compare_num"),
        ):
            member_ids = neighbors[center, :stop[center]]
            blocker = neighbors[center, stop[center]]
            self._expand_candidate(member_ids, blocker, distances[center], cue)

        # 43–63s: so Num trước, sau đó so Sim và thêm sphere thắng vào M.
        outlines = VGroup()
        tags = VGroup()
        for center, color, direction in (
            (winner, class_color(first.cls), UP),
            (rival, COLOR_PURPLE, DOWN),
        ):
            outline = Circle(
                radius=radii[center] * self.plot_unit, stroke_color=color, stroke_width=3,
            ).move_to(self.point_mobjects[center])
            tag = vn_text(f"Candidate {center + 1}", font_size=FS_SMALL, color=color)
            outlines.add(outline)
            tags.add(tag.next_to(outline, direction, buff=0.10))
        names = f"Candidates {winner + 1} and {rival + 1}"
        comparison = make_rule_banner(
            f"Both candidates have Num = {first.num}", names,
        ).move_to(self.SIDEBAR + 0.3 * DOWN)
        self.play(
            FadeIn(outlines), FadeIn(tags), FadeIn(comparison),
            run_time=self.dur("reveal_num", 1),
        )
        self._hold_until("compare_sim")
        decision = make_rule_banner(
            "Break Ties with Smaller Sim",
            f"{first.sim:.3f} (Candidate {winner + 1})  <  "
            f"{radii[rival]:.3f} (Candidate {rival + 1})",
        ).move_to(comparison)
        self.play(
            Transform(comparison, decision),
            outlines[0].animate.set_stroke(COLOR_ACCENT, width=SPHERE_HIGHLIGHT_STROKE),
            outlines[1].animate.set_stroke(opacity=0.45),
            tags[0].animate.set_color(COLOR_ACCENT),
            run_time=self.dur("reveal_sim", 1),
        )
        self._hold_until("lock_first")
        self._add_representative(
            1, self.dur("group_first", 1.4), FadeOut(outlines), FadeOut(tags), FadeOut(comparison),
        )
        self._hold_until("second_sphere")

        # 63–79s: sphere thứ hai và các vòng lặp còn lại.
        second_color = class_color(second.cls)
        second_card = make_rule_banner(
            f"Iteration 2 · Class {second.cls}",
            f"Num = {second.num}   -   Sim = {second.sim:.3f}",
            accent=second_color,
        ).move_to(self.SIDEBAR + 0.3 * DOWN)
        self.play(
            FadeIn(second_card), Indicate(self.point_mobjects[second.member_indices[0]]),
            run_time=self.dur("preview_second", 1),
        )
        self._add_representative(2, self.dur("group_second", 1.4))
        self._hold_until("timelapse")

        fast_step = (self.dur("summary") - self.get_time()) / (len(self.model) - 2)
        for iteration, representative in enumerate(self.model[2:], start=3):
            animations = [Indicate(self.point_mobjects[representative.member_indices[0]])]
            if iteration == 3:
                animations.append(FadeOut(second_card))
            self.play(*animations, run_time=0.24 * fast_step)
            self._add_representative(iteration, 0.70 * fast_step)
        self._hold_until("summary")

        # 79–85s: giữ nguyên mô hình và đánh dấu các sphere đơn điểm cho Cảnh 4.
        singletons = [
            circle for circle, rep in zip(self.sphere_circles, self.model) if rep.num == 1
        ]
        summary = make_rule_banner(
            f"{self.total_points} points → {len(self.model)} representatives",
            f"{fitted.reduction_rate_:.2f}% reduction   -   {len(singletons)} single-point spheres",
            accent=COLOR_GREEN,
        ).move_to(self.SIDEBAR + 0.3 * DOWN)
        self.play(
            FadeIn(summary),
            *(circle.animate.set_stroke(COLOR_ACCENT, width=SPHERE_HIGHLIGHT_STROKE)
              for circle in singletons),
            run_time=self.dur("highlight_singletons", 1.25),
        )
        self._hold_until("end")

    def _hold_until(self, cue):
        # ManimGL lấy mẫu ở từng frame. Trừ sai số float ở mốc tròn giây.
        remaining = self.dur(cue) - self.get_time()
        if remaining > 1e-8:
            self.wait(remaining - 1e-8)

    def _progress_panel(self, iteration):
        grouped = sum(rep.num for rep in self.model[:iteration])
        return make_rule_banner(
            f"Iteration {iteration}/{len(self.model)}   -   |M| = {iteration}",
            f"Grouped {grouped}/{self.total_points}   -   Ungrouped {self.total_points - grouped}",
            accent=COLOR_CLASS_A,
        ).move_to(self.SIDEBAR + 1.75 * UP)

    def _initialize_dataset(self, plane, distances):
        title = vn_text("Building the kNNModel", font_size=FS_TITLE, weight="BOLD")
        subtitle = vn_text("Six-Step Greedy Algorithm", color=TEXT_MUTED)
        heading = VGroup(title, subtitle).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        heading.to_corner(UL, buff=0.30)
        footer = make_citation_footer("kNNModel — Guo et al. (2003)")
        self.play(FadeIn(heading), FadeIn(footer), run_time=self.dur("reveal_title", 1))
        self._hold_until("dataset")

        legend_items = [vn_text(f"{self.total_points} training points", font_size=FS_SMALL)]
        for label in ("A", "B"):
            legend_items.append(VGroup(
                make_data_point(PointSpec(0, 0, label), opacity=1.0),
                vn_text(f"Class {label}", font_size=FS_SMALL, color=class_color(label)),
            ).arrange(RIGHT, buff=0.12))
        legend = VGroup(*legend_items).arrange(RIGHT, buff=0.35)
        legend.move_to(self.plot_origin + 2.90 * DOWN)
        self.play(
            FadeIn(plane), FadeIn(legend),
            LaggedStart(*(FadeIn(dot) for dot in self.point_mobjects), lag_ratio=0.045),
            run_time=self.dur("reveal_dataset", 2),
        )

        # ImageMobject cần đường dẫn ảnh. Heatmap giữ đủ 36 × 36 giá trị.
        low, high = color_to_rgb(BG_COLOR), color_to_rgb(COLOR_CLASS_A)
        intensity = distances[..., None] / distances.max()
        pixels = np.round(255 * (low + intensity * (high - low))).astype(np.uint8)
        with TemporaryDirectory(prefix="knn-distances-", ignore_cleanup_errors=True) as directory:
            path = Path(directory) / "distances.png"
            Image.fromarray(pixels).resize((432, 432), Image.Resampling.NEAREST).save(path)
            heatmap = ImageMobject(str(path), height=2.60)
            matrix = Group(
                vn_text("Pairwise Distance Matrix", weight="BOLD"),
                vn_text(f"{self.total_points} × {self.total_points}", font_size=FS_SMALL),
                heatmap,
            ).arrange(DOWN, buff=0.14).move_to(self.SIDEBAR + 0.15 * UP)
            self.play(FadeIn(matrix), run_time=self.dur("reveal_matrix", 1))

            row = 0
            column = int(np.argmax(distances[row]))
            cell_size = heatmap.get_width() / self.total_points
            pair_cells = VGroup(*[
                Square(side_length=cell_size, color=COLOR_ACCENT, stroke_width=2.5)
                .move_to(heatmap.get_corner(UL) + cell_size * ((j + 0.5) * RIGHT + (i + 0.5) * DOWN))
                for i, j in ((row, column), (column, row))
            ])
            sample = DashedLine(
                self.point_mobjects[row].get_center(), self.point_mobjects[column].get_center(),
                color=COLOR_ACCENT,
            )
            sample_label = vn_text(
                f"d({row + 1}, {column + 1}) = {distances[row, column]:.2f}",
                font_size=FS_SMALL, color=COLOR_ACCENT,
            ).next_to(matrix, DOWN, buff=0.22)
            self.play(
                FadeIn(pair_cells), FadeIn(sample), FadeIn(sample_label),
                Indicate(self.point_mobjects[row]), Indicate(self.point_mobjects[column]),
                run_time=self.dur("reveal_distance", 0.8),
            )
            self._hold_until("ungrouped")
            ungrouped = make_rule_banner(
                "Initialization", "All points start ungrouped.",
            ).move_to(self.SIDEBAR + 0.3 * DOWN)
            self.play(
                FadeOut(matrix), FadeOut(pair_cells), FadeOut(sample), FadeOut(sample_label),
                FadeIn(self.hud), FadeIn(ungrouped),
                run_time=self.dur("reveal_ungrouped", 1),
            )
        self.wait(self.dur("read_ungrouped", 4.9))
        self.play(FadeOut(ungrouped), run_time=self.dur("hide_ungrouped", 0.6))
        self._hold_until("candidate_1")

    def _expand_candidate(self, members, blocker, distances, next_cue):
        duration = self.dur(next_cue) - self.get_time()
        center = members[0]
        label = TRAINING_POINTS_36[center].label
        color = class_color(label)
        ring = Circle(radius=0.10, stroke_color=color, stroke_width=3)
        ring.move_to(self.point_mobjects[center]).set_z_index(-1)
        title = vn_text(f"Candidate {center + 1} · Class {label}", color=color, weight="BOLD")
        stats = vn_text("Num = 1   -   Sim = 0.000", font_size=FS_SMALL)
        panel = VGroup(title, stats).arrange(DOWN, buff=0.16)
        panel.move_to(self.SIDEBAR + 0.3 * DOWN)
        self.play(
            FadeIn(ring), FadeIn(panel), Indicate(self.point_mobjects[center]),
            run_time=0.12 * duration,
        )
        for count, member in enumerate(members[1:], start=2):
            sim = distances[member]
            new_stats = vn_text(f"Num = {count}   -   Sim = {sim:.3f}", font_size=FS_SMALL)
            self.play(
                ring.animate.set_width(2 * sim * self.plot_unit),
                Transform(stats, new_stats.move_to(stats)),
                Indicate(self.point_mobjects[member], color=color, scale_factor=1.35),
                run_time=0.36 * duration / (len(members) - 1),
            )

        blocker_dot = self.point_mobjects[blocker]
        probe = DashedLine(ring.get_center(), blocker_dot.get_center(), color=COLOR_TEST)
        stop_note = vn_text("Stops at the first point of another class", font_size=FS_SMALL, color=COLOR_TEST)
        stop_note.next_to(panel, DOWN, buff=0.25)
        self.play(
            ring.animate.set_width(2 * distances[blocker] * self.plot_unit).set_stroke(COLOR_TEST),
            Indicate(blocker_dot, color=COLOR_TEST, scale_factor=1.6),
            FadeIn(probe), FadeIn(stop_note), run_time=0.14 * duration,
        )
        self.play(
            ring.animate.set_width(max(0.20, 2 * distances[members[-1]] * self.plot_unit))
            .set_stroke(color),
            FadeOut(probe), run_time=0.11 * duration,
        )
        self.wait(0.13 * duration)
        self.play(FadeOut(ring), FadeOut(panel), FadeOut(stop_note), run_time=0.08 * duration)
        self._hold_until(next_cue)

    def _add_representative(self, iteration, run_time, *extra_animations):
        rep = self.model[iteration - 1]
        radius = max(rep.sim, self.DISPLAY_MIN_RADIUS)
        spec = SphereSpec(f"P{iteration}", tuple(rep.rep), radius, rep.num, rep.cls)
        circle = HypersphereMobject(spec, show_num=False).circle
        circle.scale(self.plot_unit, about_point=np.zeros(3)).shift(self.plot_origin)
        circle.set_z_index(-1)
        if rep.num == 1:
            circle.set_stroke(width=SPHERE_HIGHLIGHT_STROKE)
        self.sphere_circles.append(circle)
        self.play(
            GrowFromCenter(circle),
            *(self.point_mobjects[i].animate.set_fill(opacity=0.0) for i in rep.member_indices),
            Transform(self.hud, self._progress_panel(iteration)),
            *extra_animations,
            run_time=run_time,
        )

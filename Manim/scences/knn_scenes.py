from __future__ import annotations

import numpy as np
from manim import *


# Tốc độ đọc chậm hơn 4%; nhân run_time và nhịp nghỉ với hệ số này.
RATE_ADJUST = -0.04
PACE_FACTOR = 1.0 / (1.0 + RATE_ADJUST)

# Khung hình 16:9, 1080p, 60 fps.
config.pixel_width = 1920
config.pixel_height = 1080
config.frame_rate = 60
config.frame_width = 14.222222
config.frame_height = 8.0

BACKGROUND = "#14141F"
CLASS_A = "#58C4DD"
CLASS_B = "#FF8C42"
TEST_RED = "#FC6255"
LIGHT = "#F2F2F5"
MUTED = "#A6A6B3"
TEXT_FONT = "Arial"


def paced(seconds: float) -> float:
    """Áp dụng nhịp đọc -4% cho thời lượng."""
    return seconds * PACE_FACTOR


def citation() -> Text:
    """Trích dẫn cố định ở góc dưới bên phải."""
    return (
        Text(
            "Guo et al., OTM Conf. (2003)",
            font_size=16,
            color=MUTED,
            font=TEXT_FONT,
        )
        .set_opacity(0.68)
        .to_corner(DR, buff=0.22)
        .set_z_index(20)
    )


def make_dataset() -> tuple[list[np.ndarray], list[str]]:
    """Tạo 80 điểm xác định; năm láng giềng gần nhất có nhãn theo kịch bản."""
    # Khoảng cách Euclidean tới gốc tọa độ tăng dần:
    # 0.209 -> 0.385 -> 0.447 -> 0.537 -> 0.595 (thứ tự nhãn: A, B, B, A, A).
    near_points = [
        np.array([0.20, 0.06, 0.0]),
        np.array([0.34, -0.18, 0.0]),
        np.array([-0.40, 0.20, 0.0]),
        np.array([-0.48, -0.24, 0.0]),
        np.array([0.56, 0.20, 0.0]),
    ]
    near_labels = [CLASS_A, CLASS_B, CLASS_B, CLASS_A, CLASS_A]

    rng = np.random.default_rng(2023)
    centers = [
        (-4.2, 1.9, CLASS_A),
        (3.9, 1.8, CLASS_B),
        (-3.8, -1.9, CLASS_B),
        (4.0, -1.8, CLASS_A),
    ]
    points = list(near_points)
    labels = list(near_labels)

    # Bổ sung 75 điểm theo các cụm, tránh vùng trung tâm và các láng giềng.
    while len(points) < 80:
        cx, cy, label = centers[int(rng.integers(0, len(centers)))]
        point = np.array(
            [rng.normal(cx, 0.78), rng.normal(cy, 0.62), 0.0],
            dtype=float,
        )
        if abs(point[0]) < 1.35 and abs(point[1]) < 1.0:
            continue
        if np.linalg.norm(point[:2]) < 1.45:
            continue
        points.append(point)
        labels.append(label)

    return points, labels


class Scene1KNNPainPoints(Scene):
    """Mở đầu: chi phí duyệt dữ liệu và độ nhạy của kNN với k."""

    def construct(self) -> None:
        self.camera.background_color = BACKGROUND
        source = citation()

        title = Text(
            "kNNModel (Guo et al., 2003)",
            font_size=42,
            color=LIGHT,
            font=TEXT_FONT,
        )
        self.play(
            FadeIn(title, shift=0.15 * UP),
            FadeIn(source),
            run_time=paced(1.0),
        )
        self.wait(paced(0.8))
        self.play(FadeOut(title), run_time=paced(0.7))

        points, labels = make_dataset()
        data_dots = VGroup()
        for point, label in zip(points, labels):
            if label == CLASS_A:
                marker = Dot(point, radius=0.075, color=CLASS_A)
            else:
                marker = Square(
                    side_length=0.14,
                    color=CLASS_B,
                    fill_color=CLASS_B,
                    fill_opacity=1,
                ).move_to(point)
            marker.set_z_index(2)
            data_dots.add(marker)

        plane_label = Text(
            "2D Feature Space",
            font_size=22,
            color=LIGHT,
            font=TEXT_FONT,
        )
        plane_label.to_corner(UL, buff=0.35)
        legend = VGroup(
            VGroup(
                Circle(radius=0.075, color=CLASS_A, fill_opacity=1),
                Text("Class A", font_size=18, color=LIGHT, font=TEXT_FONT),
            ).arrange(RIGHT, buff=0.12),
            VGroup(
                Square(side_length=0.14, color=CLASS_B, fill_opacity=1),
                Text("Class B", font_size=18, color=LIGHT, font=TEXT_FONT),
            ).arrange(RIGHT, buff=0.12),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        legend.next_to(plane_label, DOWN, aligned_edge=LEFT, buff=0.22)

        self.play(
            LaggedStart(
                *[FadeIn(dot, scale=0.75) for dot in data_dots],
                lag_ratio=0.008,
            ),
            FadeIn(plane_label),
            FadeIn(legend),
            run_time=paced(2.0),
        )
        self.wait(paced(6.0))

        test_point = (
            Triangle(
                color=TEST_RED,
                fill_color=TEST_RED,
                fill_opacity=1,
            )
            .scale(0.16)
            .move_to(ORIGIN)
            .set_z_index(4)
        )
        test_label = MarkupText(
            "<i>d</i><sub>t</sub>",
            color=LIGHT,
            font_size=26,
            font=TEXT_FONT,
        )
        test_label.next_to(test_point, DOWN, buff=0.12).set_z_index(4)
        self.play(
            FadeIn(test_point, scale=0.7),
            FadeIn(test_label),
            run_time=paced(0.55),
        )
        self.wait(paced(1.0))

        # Tia nét đứt minh họa việc tính khoảng cách tới toàn bộ dữ liệu.
        rays = VGroup(
            *[
                DashedLine(
                    test_point.get_center(),
                    dot.get_center(),
                    dash_length=0.08,
                    stroke_width=1.1,
                    color=LIGHT,
                ).set_opacity(0.30)
                for dot in data_dots
            ]
        ).set_z_index(1)

        counter_tracker = ValueTracker(0)
        counter_value = Text("0", font_size=30, color=LIGHT, font=TEXT_FONT)

        def update_distance_counter(mob: Mobject) -> None:
            updated = Text(
                str(int(round(counter_tracker.get_value()))),
                font_size=30,
                color=LIGHT,
                font=TEXT_FONT,
            ).move_to(mob.get_center())
            mob.become(updated)

        counter_value.add_updater(update_distance_counter)
        counter_label = Text(
            "distances",
            font_size=18,
            color=MUTED,
            font=TEXT_FONT,
        )
        counter_group = VGroup(counter_value, counter_label).arrange(DOWN, buff=0.08)
        counter_group.to_corner(UR, buff=0.38)

        complexity = Text(
            "O(n)",
            color=TEST_RED,
            font_size=32,
            weight=BOLD,
            font=TEXT_FONT,
        )
        complexity.next_to(counter_group, DOWN, buff=0.16)

        self.play(
            FadeIn(counter_group),
            FadeIn(complexity),
            run_time=paced(0.4),
        )
        self.play(
            Create(rays, lag_ratio=0.002),
            counter_tracker.animate.set_value(80),
            run_time=paced(2.4),
        )
        counter_value.clear_updaters()
        self.wait(paced(7.0))

        # Dọn tia thừa; mở rộng vòng tròn lân cận theo k = 1, 3, 5.
        self.play(
            FadeOut(rays),
            FadeOut(counter_group),
            FadeOut(complexity),
            run_time=paced(0.55),
        )
        self.wait(paced(1.0))

        nearest = VGroup(*list(data_dots[:5]))
        radius_circle = Circle(
            radius=0.30,
            color=LIGHT,
            stroke_width=2,
        ).move_to(ORIGIN)
        badge_1 = Text(
            "k = 1  →  Class A",
            font_size=26,
            color=CLASS_A,
            font=TEXT_FONT,
        )
        badge_1.to_corner(UR, buff=0.38)

        self.play(
            Create(radius_circle),
            nearest[0].animate.scale(1.65),
            FadeIn(badge_1),
            test_point.animate.set_color(CLASS_A).set_fill(CLASS_A),
            run_time=paced(0.8),
        )
        self.wait(paced(5.0))

        badge_3 = Text(
            "k = 3  →  Class B",
            font_size=26,
            color=CLASS_B,
            font=TEXT_FONT,
        )
        badge_3.to_corner(UR, buff=0.38)
        circle_3 = Circle(radius=0.49, color=LIGHT, stroke_width=2).move_to(ORIGIN)
        self.play(
            Transform(radius_circle, circle_3),
            nearest[1].animate.scale(1.45),
            nearest[2].animate.scale(1.45),
            FadeOut(badge_1, shift=0.1 * UP),
            FadeIn(badge_3, shift=0.1 * UP),
            test_point.animate.set_color(CLASS_B).set_fill(CLASS_B),
            run_time=paced(0.9),
        )
        self.wait(paced(5.0))

        badge_5 = Text(
            "k = 5  →  Class A",
            font_size=26,
            color=CLASS_A,
            font=TEXT_FONT,
        )
        badge_5.to_corner(UR, buff=0.38)
        circle_5 = Circle(radius=0.65, color=LIGHT, stroke_width=2).move_to(ORIGIN)
        self.play(
            Transform(radius_circle, circle_5),
            nearest[3].animate.scale(1.35),
            nearest[4].animate.scale(1.35),
            FadeOut(badge_3, shift=0.1 * UP),
            FadeIn(badge_5, shift=0.1 * UP),
            test_point.animate.set_color(CLASS_A).set_fill(CLASS_A),
            run_time=paced(0.9),
        )
        self.wait(paced(11.5))

        self.play(
            FadeOut(VGroup(data_dots, test_point, test_label, radius_circle, badge_5)),
            FadeOut(VGroup(plane_label, legend)),
            run_time=paced(0.8),
        )
        self.wait(paced(0.5))


class Scene2RepresentativeSphere(MovingCameraScene):
    """Thu gọn cụm lân cận thành một quả cầu đại diện."""

    def construct(self) -> None:
        self.camera.background_color = BACKGROUND

        # Chín điểm xanh tạo thành cụm nhỏ; tâm được chọn đúng tại d_i.
        cluster_positions = [
            np.array([-0.70, 0.36, 0.0]),
            np.array([-0.35, 0.66, 0.0]),
            np.array([0.04, 0.61, 0.0]),
            np.array([0.42, 0.54, 0.0]),
            np.array([-0.62, 0.02, 0.0]),
            np.array([0.0, 0.0, 0.0]),  # Tâm d_i
            np.array([0.57, 0.10, 0.0]),
            np.array([-0.29, -0.48, 0.0]),
            np.array([0.36, -0.55, 0.0]),
        ]
        cluster_dots = VGroup(
            *[
                Dot(position, radius=0.11, color=CLASS_A)
                for position in cluster_positions
            ]
        ).set_z_index(3)

        distant_points = VGroup(
            Dot([-4.4, 1.7, 0], radius=0.09, color=CLASS_B),
            Square(
                side_length=0.17,
                color=CLASS_B,
                fill_color=CLASS_B,
                fill_opacity=1,
            ).move_to([4.3, 1.6, 0]),
            Dot([-4.0, -1.8, 0], radius=0.09, color=CLASS_A),
            Square(
                side_length=0.17,
                color=CLASS_B,
                fill_color=CLASS_B,
                fill_opacity=1,
            ).move_to([4.1, -1.9, 0]),
        )

        title = Text(
            "From Lazy Learning to Representatives",
            font_size=34,
            color=LIGHT,
            font=TEXT_FONT,
        )
        title.to_edge(UP, buff=0.3)

        source = citation()
        source.add_updater(
            lambda mob: mob.move_to(
                self.camera.frame.get_corner(DR)
                + LEFT * (mob.width / 2 + 0.22)
                + UP * (mob.height / 2 + 0.22)
            )
        )

        self.play(
            FadeIn(title),
            FadeIn(distant_points),
            LaggedStart(
                *[FadeIn(dot, scale=0.65) for dot in cluster_dots],
                lag_ratio=0.08,
            ),
            FadeIn(source),
            run_time=paced(1.5),
        )
        self.wait(paced(8.0))

        # Phóng khung camera vào cụm để làm rõ các điểm lân cận.
        self.play(
            self.camera.frame.animate.scale(0.48).move_to(ORIGIN),
            FadeOut(title),
            run_time=paced(1.2),
        )
        self.wait(paced(5.0))

        center = cluster_dots[5]
        center_glow = Circle(
            radius=0.24,
            color=LIGHT,
            stroke_width=2,
        ).move_to(center)
        center_glow.set_fill(CLASS_A, opacity=0.22)
        center_label = MarkupText(
            "<i>d</i><sub>i</sub>",
            color=LIGHT,
            font_size=26,
            font=TEXT_FONT,
        )
        center_label.next_to(center, DOWN + RIGHT, buff=0.08)

        self.play(
            FadeIn(center_glow),
            Indicate(center, color=LIGHT, scale_factor=1.6),
            FadeIn(center_label),
            run_time=paced(0.9),
        )
        self.wait(paced(5.0))

        # Vòng đại diện đi qua điểm xa nhất; mũi tên biểu diễn bán kính Sim(d_i).
        radius_value = max(
            np.linalg.norm(position[:2] - center.get_center()[:2])
            for position in cluster_positions
        )
        sphere = Circle(
            radius=radius_value + 0.10,
            color=LIGHT,
            stroke_width=2,
        ).move_to(center)
        sphere.set_fill(CLASS_A, opacity=0.15)

        farthest = max(
            cluster_positions,
            key=lambda position: np.linalg.norm(
                position[:2] - center.get_center()[:2]
            ),
        )
        radius_arrow = Arrow(
            center.get_center(),
            farthest,
            buff=0.04,
            color=LIGHT,
            stroke_width=2,
            max_tip_length_to_length_ratio=0.12,
        )
        radius_label = MarkupText(
            "Sim(<i>d</i><sub>i</sub>)",
            color=LIGHT,
            font_size=22,
            font=TEXT_FONT,
        )
        radius_label.next_to(radius_arrow, UP, buff=0.08)

        self.play(
            FadeIn(sphere),
            Create(radius_arrow),
            FadeIn(radius_label),
            run_time=paced(1.1),
        )
        self.wait(paced(3.0))

        # Nhấp nháy và đếm lần lượt đủ chín điểm trong quả cầu (bám mép trên khung zoom).
        count_tracker = ValueTracker(0)
        count = Text("0", font_size=28, color=LIGHT, font=TEXT_FONT)

        def update_cluster_counter(mob: Mobject) -> None:
            updated = Text(
                str(int(round(count_tracker.get_value()))),
                font_size=28,
                color=LIGHT,
                font=TEXT_FONT,
            )
            updated.move_to(
                self.camera.frame.get_top() + DOWN * (updated.height / 2 + 0.25)
            )
            mob.become(updated)

        count.add_updater(update_cluster_counter)
        self.play(FadeIn(count), run_time=paced(0.3))
        for index, dot in enumerate(cluster_dots, start=1):
            self.play(
                Indicate(dot, color=LIGHT, scale_factor=1.45),
                count_tracker.animate.set_value(index),
                run_time=paced(0.28),
            )

        count.clear_updaters()
        num_label = MarkupText(
            "Num(<i>d</i><sub>i</sub>) = 9",
            color=LIGHT,
            font_size=24,
            font=TEXT_FONT,
        )
        num_label.move_to(
            self.camera.frame.get_top() + DOWN * (num_label.height / 2 + 0.25)
        )
        self.play(
            FadeOut(count),
            FadeIn(num_label),
            run_time=paced(0.55),
        )
        self.wait(paced(4.0))

        # Lùi camera về khung chuẩn và ẩn 8 điểm dư thừa trong cụm.
        self.play(
            self.camera.frame.animate.scale(1 / 0.48).move_to(ORIGIN),
            FadeOut(num_label),
            run_time=paced(1.0),
        )
        remaining_dots = VGroup(
            *[dot for index, dot in enumerate(cluster_dots) if index != 5]
        )
        self.play(
            FadeOut(remaining_dots),
            run_time=paced(0.65),
        )
        self.wait(paced(4.0))

        # Giữ quả cầu đại diện, tâm và bán kính; dời cụm lên trên để dành chỗ cho thẻ.
        representative_group = VGroup(
            sphere,
            center,
            center_glow,
            center_label,
            radius_arrow,
            radius_label,
        )
        self.play(
            representative_group.animate.shift(1.0 * UP),
            FadeOut(distant_points),
            run_time=paced(0.8),
        )

        cards = VGroup(
            self.make_card("Cls(<i>d</i><sub>i</sub>)", "Class label", CLASS_A),
            self.make_card("Sim(<i>d</i><sub>i</sub>)", "Max radius", LIGHT),
            self.make_card("Num(<i>d</i><sub>i</sub>)", "Covered points: 9", LIGHT),
            self.make_card("Rep(<i>d</i><sub>i</sub>)", "Center coordinates", LIGHT),
        ).arrange(RIGHT, buff=0.22)
        cards.scale(0.83).to_edge(DOWN, buff=0.55)

        self.play(
            LaggedStart(
                *[FadeIn(card, shift=0.15 * UP) for card in cards],
                lag_ratio=0.15,
            ),
            run_time=paced(1.3),
        )
        self.wait(paced(7.0))

    @staticmethod
    def make_card(symbol_markup: str, description: str, color: str) -> VGroup:
        """Tạo thẻ thông tin gọn, đồng nhất cho bộ thuộc tính đại diện."""
        heading = MarkupText(
            symbol_markup,
            color=color,
            font_size=24,
            font=TEXT_FONT,
        )
        detail = Text(description, color=LIGHT, font_size=17, font=TEXT_FONT)
        content = VGroup(heading, detail).arrange(DOWN, buff=0.16)
        background = RoundedRectangle(
            corner_radius=0.12,
            width=2.85,
            height=1.15,
            stroke_color=color,
            stroke_width=1.4,
            fill_color="#20202D",
            fill_opacity=0.92,
        )
        return VGroup(background, content).move_to(ORIGIN).set_z_index(5)
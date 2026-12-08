"""Scene 4 (3:10–4:25). Two pruning strategies for the kNNModel.

Run from Manim:
    uv run --locked manimgl scenes/scene_04.py Scene04PruningStrategies -w --hd
"""

import sys
from pathlib import Path

import numpy as np
from manimlib import (
    DOWN, LEFT, UL, UP,
    AnimationGroup, DashedLine, FadeIn, FadeOut, GrowFromCenter, Indicate,
    LaggedStart, ReplacementTransform, Transform, VGroup,
)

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
    COLOR_ACCENT,
    COLOR_CLASS_A,
    COLOR_CLASS_B,
    COLOR_GREEN,
    COLOR_TEST,
    FS_TITLE,
    SPHERE_HIGHLIGHT_STROKE,
    TEXT_MUTED,
    class_color,
)
from scenes.scene_03 import Scene03BuildingModel, build_scene03_model
from Source.knn_model import KNNModel


class Scene04PruningStrategies(KNNBaseScene):
    TIMING = {
        "remove": 12.0,
        "rebuild": 19.0,
        "zoom": 32.0,
        "strict": 38.0,
        "reset": 56.0,
        "tolerant": 60.0,
        "summary": 70.0,
        "end": 75.0,
    }
    SIDEBAR = Scene03BuildingModel.SIDEBAR
    DISPLAY_MIN_RADIUS = Scene03BuildingModel.DISPLAY_MIN_RADIUS
    WEAK_THRESHOLD = 1
    NOISE_POINT = PointSpec(-3.25, 0.30, "B")

    def construct(self):
        self._setup_models()
        audio = MANIM_DIR / "assets" / "scene_04.mp3"
        if self.SPEED_SCALE == 1.0 and audio.is_file():
            self.add_sound(str(audio))

        self._restore_scene03_state()
        self._hold_until("remove")
        self._animate_remove_weak_spheres()
        self._hold_until("rebuild")
        self._animate_rebuild_model()
        self._hold_until("zoom")
        self._focus_on_noise()
        self._hold_until("strict")
        self._animate_strict_expansion()
        self._hold_until("reset")
        self._animate_tolerant_expansion()
        self._hold_until("summary")

        takeaway = make_rule_banner(
            "Geometric Regularization",
            "Remove tiny spheres and tolerate local noise.",
            accent=COLOR_GREEN,
        ).move_to(self.status)
        results = make_rule_banner(
            f"Pruning 1: {len(self.original_reps)} → {len(self.pruned_reps)} spheres",
            f"Pruning 2: {len(self.strict_reps)} → {len(self.tolerant_reps)} sphere in the noise example",
            accent=COLOR_CLASS_A,
        ).move_to(self.detail)
        self.play(
            Transform(self.status, takeaway), Transform(self.detail, results), FadeOut(self.counter),
            run_time=self.dur("reveal_summary", 1.25),
        )
        self._hold_until("end")

    def _setup_models(self):
        points = TRAINING_POINTS_36
        positions = np.array([(point.x, point.y) for point in points])
        labels = np.array([point.label for point in points])
        self.original_reps = build_scene03_model().representatives_
        self.weak_rep_ids = [
            index for index, rep in enumerate(self.original_reps) if rep.num <= self.WEAK_THRESHOLD
        ]
        self.weak_point_ids = {
            i for index in self.weak_rep_ids for i in self.original_reps[index].member_indices
        }
        self.kept_ids = [i for i in range(len(points)) if i not in self.weak_point_ids]
        self.pruned_reps = KNNModel(N=self.WEAK_THRESHOLD).fit(positions, labels).representatives_
        refit_members = sorted(i for rep in self.pruned_reps for i in rep.member_indices)
        if (
            len(points) != 36
            or len(self.kept_ids) != 33
            or len(self.original_reps) != 10
            or len(self.pruned_reps) != 7
            or len(self.weak_rep_ids) != 3
            or refit_members != list(range(len(self.kept_ids)))
        ):
            raise ValueError("The pruning demo must rebuild 10 spheres on 36 points into 7 on 33 points.")

        # A controlled noise example on the largest blue cluster of the rebuilt model.
        blue_cluster = max((rep for rep in self.pruned_reps if rep.cls == "A"), key=lambda rep: rep.num)
        self.cluster_ids = [self.kept_ids[i] for i in blue_cluster.member_indices]
        self.noise_id = len(self.cluster_ids)
        noisy_positions = np.vstack((positions[self.cluster_ids], (self.NOISE_POINT.x, self.NOISE_POINT.y)))
        noisy_labels = [*labels[self.cluster_ids], self.NOISE_POINT.label]
        self.strict_reps = KNNModel(r=0).fit(noisy_positions, noisy_labels).representatives_
        self.tolerant_reps = KNNModel(r=1).fit(noisy_positions, noisy_labels).representatives_
        if len(self.strict_reps) != 4 or len(self.tolerant_reps) != 1:
            raise ValueError("The noise demo must produce 4 strict spheres and 1 tolerant sphere.")
        self.tolerant_rep = self.tolerant_reps[0]
        tolerant_members = self.tolerant_rep.member_indices
        if (
            self.tolerant_rep.cls != "A"
            or sorted(tolerant_members) != list(range(len(noisy_positions)))
            or tolerant_members[:-1].count(self.noise_id) != 1
            or tolerant_members[:tolerant_members.index(self.noise_id)] != self.strict_reps[0].member_indices
        ):
            raise ValueError("The two expansions must share a center and continue past exactly one mismatch at r = 1.")
        self.noise_step = tolerant_members.index(self.noise_id)

    def _restore_scene03_state(self):
        plane = self.build_subtle_plane().scale(0.75).shift(2.25 * LEFT).set_z_index(-2)
        self.plot_origin = plane.c2p(0, 0)
        self.plot_unit = np.linalg.norm(plane.c2p(1, 0) - self.plot_origin)
        self.training_dots = [
            make_data_point(point, opacity=0.0)
            .set_stroke(class_color(point.label), width=1.5)
            .move_to(plane.c2p(point.x, point.y))
            for point in TRAINING_POINTS_36
        ]
        self.original_circles = [
            self._sphere_circle(rep, self.plot_unit, self.plot_origin) for rep in self.original_reps
        ]
        for index in self.weak_rep_ids:
            self.original_circles[index].set_stroke(COLOR_ACCENT, width=SPHERE_HIGHLIGHT_STROKE)

        title = vn_text("Two Pruning Strategies", font_size=FS_TITLE, weight="BOLD")
        self.subtitle = vn_text("Pruning 1 · Remove small spheres", color=TEXT_MUTED)
        heading = VGroup(title, self.subtitle).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        heading.to_corner(UL, buff=0.30)
        self.status = make_rule_banner(
            "Model from Scene 3",
            f"{len(self.training_dots)} training points   ·   {len(self.original_reps)} spheres",
            accent=COLOR_CLASS_A,
        ).move_to(self.SIDEBAR + 1.75 * UP)
        self.detail = make_rule_banner(
            f"{len(self.weak_rep_ids)} single-point spheres", "Each sphere represents one training point.",
        ).move_to(self.SIDEBAR + 0.3 * DOWN)
        self.add(
            plane, *self.original_circles, *self.training_dots, heading, self.status,
            make_citation_footer("kNNModel — Guo et al. (2003)"),
        )
        self.play(
            FadeIn(self.detail),
            *(Indicate(self.original_circles[i], color=COLOR_ACCENT) for i in self.weak_rep_ids),
            run_time=self.dur("highlight_weak", 1.5),
        )

    def _animate_remove_weak_spheres(self):
        rule = make_rule_banner(
            f"Size threshold N = {self.WEAK_THRESHOLD}",
            f"Remove spheres with Num ≤ {self.WEAK_THRESHOLD}.",
            accent=COLOR_TEST,
        ).move_to(self.status)
        self.play(
            Transform(self.status, rule),
            *(self.original_circles[i].animate.set_stroke(COLOR_TEST) for i in self.weak_rep_ids),
            *(self.training_dots[i].animate.set_stroke(COLOR_TEST).set_fill(COLOR_TEST, opacity=1.0)
              for i in sorted(self.weak_point_ids)),
            run_time=self.dur("mark_weak", 1.35),
        )
        self.pause("read_threshold", 2.3)
        removed = make_rule_banner(
            f"{len(self.weak_point_ids)} training points removed",
            "Their spheres are removed with them.",
            accent=COLOR_TEST,
        ).move_to(self.detail)
        self.play(
            *(FadeOut(self.original_circles[i]) for i in self.weak_rep_ids),
            *(FadeOut(self.training_dots[i]) for i in sorted(self.weak_point_ids)),
            Transform(self.detail, removed),
            run_time=self.dur("remove_weak", 1.15),
        )

    def _animate_rebuild_model(self):
        refit = make_rule_banner(
            "Rebuild the Model", f"Run the greedy algorithm on {len(self.kept_ids)} retained points.",
            accent=COLOR_CLASS_A,
        ).move_to(self.status)
        self.play(
            Transform(self.status, refit), FadeOut(self.detail),
            *(FadeOut(circle) for i, circle in enumerate(self.original_circles) if i not in self.weak_rep_ids),
            *(self.training_dots[i].animate.set_fill(opacity=1.0) for i in self.kept_ids),
            run_time=self.dur("reset_training_points", 1.4),
        )
        self.pause("before_refit", 2.1)
        self.pruned_circles = [
            self._sphere_circle(rep, self.plot_unit, self.plot_origin) for rep in self.pruned_reps
        ]
        rebuild = [
            AnimationGroup(
                GrowFromCenter(circle),
                *(self.training_dots[self.kept_ids[i]].animate.set_fill(opacity=0.0) for i in rep.member_indices),
            )
            for rep, circle in zip(self.pruned_reps, self.pruned_circles)
        ]
        result = make_rule_banner(
            f"{len(self.original_reps)} → {len(self.pruned_reps)} spheres",
            f"{len(self.training_dots)} → {len(self.kept_ids)} training points",
            accent=COLOR_GREEN,
        ).move_to(self.detail)
        self.play(
            LaggedStart(*rebuild, lag_ratio=0.32), FadeIn(result),
            run_time=self.dur("show_refit", 3.8),
        )
        self.detail = result

    def _focus_on_noise(self):
        center = np.r_[self.tolerant_rep.rep, 0.0]
        self.focus_unit = 2.05 / self.tolerant_rep.sim
        self.focus_origin = self.plot_origin - self.focus_unit * center
        self.focus_dots = [self.training_dots[i] for i in self.cluster_ids]
        zoom_points = [
            dot.animate.move_to(
                self.focus_origin + self.focus_unit * np.array([point.x, point.y, 0])
            ).scale(1.2).set_fill(opacity=1.0)
            for dot, point in zip(self.focus_dots, (TRAINING_POINTS_36[i] for i in self.cluster_ids))
        ]
        noise = make_data_point(self.NOISE_POINT, opacity=1.0).scale(1.2)
        noise.move_to(
            self.focus_origin + self.focus_unit * np.array([self.NOISE_POINT.x, self.NOISE_POINT.y, 0])
        )
        self.focus_dots.append(noise)
        subtitle = vn_text("Pruning 2 · Allow local label mismatches", color=TEXT_MUTED)
        subtitle.move_to(self.subtitle, aligned_edge=LEFT)
        title = make_rule_banner("A Noisy Blue Cluster", accent=COLOR_CLASS_A).move_to(self.status)
        example = make_rule_banner(
            "One Orange Noise Point", "Add a point inside the blue cluster.",
            accent=COLOR_CLASS_B,
        ).move_to(self.detail)
        self.play(
            Transform(self.subtitle, subtitle), Transform(self.status, title), FadeOut(self.detail),
            *(FadeOut(circle) for circle in self.pruned_circles),
            *(FadeOut(self.training_dots[i]) for i in self.kept_ids if i not in self.cluster_ids),
            *zoom_points, run_time=self.dur("zoom_cluster", 2.2),
        )
        self.add(noise)
        self.play(GrowFromCenter(noise), FadeIn(example), run_time=self.dur("introduce_noise", 1.2))
        self.detail = example

    def _animate_strict_expansion(self):
        first = self.strict_reps[0]
        self.strict_circles = [
            self._sphere_circle(rep, self.focus_unit, self.focus_origin) for rep in self.strict_reps
        ]
        probe = self.strict_circles[0].copy().set_fill(opacity=0.0).set_width(0.28)
        strict = make_rule_banner(
            "Strict Expansion · r = 0", "No label mismatches allowed.", accent=COLOR_CLASS_A,
        ).move_to(self.status)
        search = make_rule_banner(
            "Grow the Blue Sphere", "Visit points from nearest to farthest.",
        ).move_to(self.detail)
        self.counter = vn_text("Errors used  0/0", color=COLOR_ACCENT, weight="BOLD")
        self.counter.move_to(self.SIDEBAR + 1.65 * DOWN)
        self.play(
            FadeIn(probe), FadeIn(self.counter), Transform(self.status, strict), Transform(self.detail, search),
            Indicate(self.focus_dots[first.member_indices[0]]), run_time=self.dur("start_strict", 1.4),
        )
        self._expand_members(probe, first.member_indices[1:], self.dur("strict_neighbors", 4.1))

        noise = self.focus_dots[self.noise_id]
        center, blocker = probe.get_center(), noise.get_center()
        blocker_distance = np.linalg.norm(blocker - center)
        ray = DashedLine(center, blocker, stroke_color=COLOR_TEST)
        blocked = make_rule_banner(
            "Expansion Blocked", "The orange point has a different label.",
            accent=COLOR_TEST,
        ).move_to(self.detail)
        self.play(
            probe.animate.set_width(2 * blocker_distance).set_stroke(COLOR_TEST),
            noise.animate.set_stroke(COLOR_TEST).set_fill(COLOR_TEST, opacity=1.0),
            FadeIn(ray), Transform(self.detail, blocked),
            run_time=self.dur("reach_blocker", 1.15),
        )
        self.pause("read_blocker", 2.3)
        self.play(
            ReplacementTransform(probe, self.strict_circles[0]), FadeOut(ray),
            noise.animate.set_stroke(COLOR_CLASS_B).set_fill(COLOR_CLASS_B, opacity=1.0),
            *(self.focus_dots[i].animate.set_fill(opacity=0.0) for i in first.member_indices),
            run_time=self.dur("commit_strict_first", 1.25),
        )
        for rep, circle in zip(self.strict_reps[1:], self.strict_circles[1:]):
            self.play(
                GrowFromCenter(circle),
                *(self.focus_dots[i].animate.set_fill(opacity=0.0) for i in rep.member_indices),
                run_time=self.dur("add_strict_fragment", 0.9),
            )
        result = make_rule_banner(
            f"{len(self.strict_reps)} Spheres with r = 0", "The noise splits the neighborhood.",
            accent=COLOR_TEST,
        ).move_to(self.detail)
        self.play(Transform(self.detail, result), run_time=self.dur("strict_result", 0.9))

    def _animate_tolerant_expansion(self):
        rep = self.tolerant_rep
        radius_limit = self._sphere_circle(rep, self.focus_unit, self.focus_origin)
        probe = radius_limit.copy().set_fill(opacity=0.0).set_width(0.28)
        tolerant = make_rule_banner(
            "Tolerant Expansion · r = 1", "One label mismatch is allowed.",
            accent=COLOR_CLASS_A,
        ).move_to(self.status)
        restart = make_rule_banner(
            "Restart from the Same Center", "The error budget starts at zero.",
        ).move_to(self.detail)
        self._animate_error_counter_update(
            0, 1, self.dur("reset_for_tolerance", 1.5),
            Transform(self.status, tolerant), Transform(self.detail, restart), FadeIn(probe),
            *(FadeOut(circle) for circle in self.strict_circles),
            *(dot.animate.set_fill(opacity=1.0) for dot in self.focus_dots),
        )
        self._hold_until("tolerant")
        self._expand_members(probe, rep.member_indices[1:self.noise_step], self.dur("tolerant_neighbors", 2.4))

        noise = self.focus_dots[self.noise_id]
        center, blocker = probe.get_center(), noise.get_center()
        noise_distance = np.linalg.norm(blocker - center)
        ray = DashedLine(center, blocker, stroke_color=COLOR_ACCENT)
        accept = make_rule_banner(
            "Accept the Orange Point", "Use one allowed mismatch and keep expanding.",
            accent=COLOR_ACCENT,
        ).move_to(self.detail)
        self._animate_error_counter_update(
            1, 1, self.dur("include_noise", 1.2),
            probe.animate.set_width(2 * noise_distance), FadeIn(ray),
            Transform(self.detail, accept), Indicate(noise, color=COLOR_ACCENT),
        )
        self.play(FadeOut(ray), run_time=self.dur("hide_noise_ray", 0.4))
        self._expand_members(probe, rep.member_indices[self.noise_step + 1:], self.dur("expand_past_noise", 3.25))
        result = make_rule_banner(
            f"{len(self.tolerant_reps)} Sphere with r = 1",
            f"{rep.num} points grouped with one mismatch.",
            accent=COLOR_GREEN,
        ).move_to(self.detail)
        self.play(
            ReplacementTransform(probe, radius_limit), Transform(self.detail, result),
            *(self.focus_dots[i].animate.set_fill(opacity=0.0) for i in rep.member_indices),
            run_time=self.dur("commit_tolerant", 1.3),
        )

    def _animate_error_counter_update(self, count, r, run_time, *animations):
        color = COLOR_GREEN if count else COLOR_ACCENT
        target = vn_text(f"Errors used  {count}/{r}", color=color, weight="BOLD").move_to(self.counter)
        self.play(Transform(self.counter, target), *animations, run_time=run_time)

    def _expand_members(self, circle, member_ids, run_time):
        for member in member_ids:
            dot = self.focus_dots[member]
            radius = np.linalg.norm(dot.get_center() - circle.get_center())
            self.play(
                circle.animate.set_width(2 * radius), Indicate(dot, color=COLOR_ACCENT),
                run_time=run_time / len(member_ids),
            )

    def _sphere_circle(self, rep, unit, origin):
        min_radius = self.DISPLAY_MIN_RADIUS * self.plot_unit / unit
        spec = SphereSpec(
            f"rep-{rep.member_indices[0]}", tuple(rep.rep), max(rep.sim, min_radius), rep.num, rep.cls,
        )
        circle = HypersphereMobject(spec, show_num=False).circle
        return circle.scale(unit, about_point=np.zeros(3)).shift(origin).set_z_index(-1)

    def _hold_until(self, cue):
        remaining = self.dur(cue) - self.get_time()
        if remaining > 1e-8:
            self.wait(remaining - 1e-8)

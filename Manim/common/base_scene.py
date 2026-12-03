"""Lớp Scene nền cho toàn bộ 6 cảnh kNNModel trên ManimGL."""

from manimlib import *
from common.styles import BG_COLOR, GRID_COLOR, PLANE_X_RANGE, PLANE_Y_RANGE
from common.data_contract import PRUNED_POINTS_33, PRUNED_SPHERES_7
from common.components import HypersphereMobject, make_data_point


class KNNBaseScene(Scene):
    SPEED_SCALE: float = 1.0
    TIMING: dict[str, float] = {}

    def setup(self):
        super().setup()
        try:
            self.camera.background_rgba = color_to_rgba(BG_COLOR)
        except Exception:
            pass

    def dur(self, key: str, default: float = 1.0) -> float:
        return max(0.1, float(self.TIMING.get(key, default)) * self.SPEED_SCALE)

    def pause(self, key: str, default: float = 0.6):
        t = self.TIMING.get(key, default) * self.SPEED_SCALE
        if t > 0:
            self.wait(t)

    def build_subtle_plane(self) -> NumberPlane:
        return NumberPlane(
            x_range=PLANE_X_RANGE,
            y_range=PLANE_Y_RANGE,
            background_line_style={
                "stroke_color": GRID_COLOR,
                "stroke_width": 1.0,
                "stroke_opacity": 0.55,
            },
            axis_config={
                "stroke_color": GRID_COLOR,
                "stroke_width": 1.6,
                "stroke_opacity": 0.75,
            },
        )

    def build_pruned_spheres_map(self, show_num: bool = True) -> dict[str, HypersphereMobject]:
        return {spec.id: HypersphereMobject(spec, show_num=show_num) for spec in PRUNED_SPHERES_7}

    def build_pruned_points_group(self) -> VGroup:
        return VGroup(*[make_data_point(pt, is_center=False, opacity=0.75) for pt in PRUNED_POINTS_33])

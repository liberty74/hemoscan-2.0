"""Autofocus, serpentine planning and a full simulated scan."""

import hashlib

import numpy as np
import pytest

from hemoscan_edge.focus import FocusConfig, autofocus, sharpness
from hemoscan_edge.robot import RobotClient
from hemoscan_edge.scan import ScanConfig, Scanner, StageCalibration, plan_serpentine
from hemoscan_edge.sim import SimCamera, SimRobot
from hemoscan_edge.spool import Spool


def _rig():
    sim = SimRobot()
    return sim, RobotClient(sim), SimCamera(sim)


def test_sharpness_drops_with_blur():
    sim, robot, cam = _rig()
    robot.home()
    x, y = 5000, 5000
    zf = int(cam.z_focus(x, y))
    robot.move_abs(x, y, zf)
    sharp = sharpness(cam.capture())
    robot.move_abs(x, y, zf + 200)
    assert sharpness(cam.capture()) < 0.5 * sharp


def test_autofocus_finds_the_focal_plane():
    sim, robot, cam = _rig()
    robot.home()
    x, y = 6000, 4000
    true_z = cam.z_focus(x, y)
    r = autofocus(robot, cam, x, y, int(true_z) - 150, FocusConfig())
    assert r.ok, r.reason
    assert abs(r.z - true_z) <= 15
    assert sim.pos == [x, y, r.z]


class _BlankCamera:
    def capture(self):
        return np.full((480, 640, 3), 200, np.uint8)


def test_autofocus_reports_flat_curve_on_empty_field():
    sim = SimRobot()
    robot = RobotClient(sim)
    robot.home()
    r = autofocus(robot, _BlankCamera(), 5000, 5000, 3000)
    assert not r.ok and r.reason == "flat_curve"


def test_serpentine_plan():
    calib = StageCalibration(steps_per_um_x=2, steps_per_um_y=2, um_per_px=0.25, frame_px=(640, 480))
    plan = plan_serpentine((1000, 1000), (448, 336), calib, overlap=0.1)
    # field 160x120 um, pitch 144x108 um: 160 + 2*144 = 448, 120 + 2*108 = 336 → 3 x 3
    assert len(plan) == 9
    # one micrometre more and the grid grows instead of leaving an edge unscanned
    assert len(plan_serpentine((1000, 1000), (449, 336), calib, overlap=0.1)) == 12
    assert [f.col for f in plan[:6]] == [0, 1, 2, 2, 1, 0]
    assert plan[1].x - plan[0].x == round(144 * 2)
    assert plan[3].y - plan[0].y == round(108 * 2)
    with pytest.raises(ValueError):
        plan_serpentine((0, 0), (100, 100), calib, overlap=0.95)


def test_full_simulated_scan_follows_the_tilted_slide(tmp_path):
    sim, robot, cam = _rig()
    spool = Spool(tmp_path)
    scanner = Scanner(robot, cam, spool, StageCalibration())
    cfg = ScanConfig(origin=(4000, 4000), area_um=(448, 336), max_fields=9, z_start=3000)
    s = scanner.run(cfg, sample={"sample_id": "LAB-2026-0001"})
    assert s.status == "complete", s.error
    assert s.captured == s.planned == 9
    assert s.accepted == 9
    frames = spool.frames(s.scan_id)
    assert len(frames) == 9
    for f in frames:
        data = (tmp_path / f["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"]
        assert abs(f["z"] - cam.z_focus(f["x"], f["y"])) <= 20
    assert spool.scan(s.scan_id)["status"] == "complete"


def test_scan_stops_on_request_and_on_stop_when(tmp_path):
    sim, robot, cam = _rig()
    spool = Spool(tmp_path)
    scanner = Scanner(robot, cam, spool, StageCalibration())
    cfg = ScanConfig(origin=(4000, 4000), area_um=(900, 700), max_fields=30)
    s = scanner.run(cfg, stop_when=lambda s: s.accepted >= 3)
    assert s.status == "complete" and s.captured == 3
    scanner.request_stop()
    s2 = scanner.run(cfg)
    assert s2.status == "stopped" and s2.captured == 0


def test_scan_without_a_slide_fails_focus_instead_of_spooling_garbage(tmp_path):
    sim = SimRobot()
    robot = RobotClient(sim)
    spool = Spool(tmp_path)
    s = Scanner(robot, _BlankCamera(), spool, StageCalibration()).run(ScanConfig(max_fields=4))
    assert s.status == "failed_focus" and s.captured == 0


def test_frames_keep_the_camera_scale_unless_an_analysis_scale_is_set():
    from hemoscan_edge.scan import DETECTOR_UM_PER_PX, to_analysis_scale

    frame = np.zeros((48, 64, 3), np.uint8)
    assert to_analysis_scale(frame, StageCalibration()) is frame                     # off by default
    calib = StageCalibration(um_per_px=0.234, analysis_um_per_px=DETECTOR_UM_PER_PX)  # cells at half size
    assert calib.analysis_scale == pytest.approx(2.0, rel=0.01)
    assert to_analysis_scale(frame, calib).shape == (96, 128, 3)
    assert calib.frame_um_per_px == DETECTOR_UM_PER_PX


def test_scan_spools_resampled_frames_and_the_passport_says_their_scale(tmp_path):
    from hemoscan_edge.uploader import build_passport

    sim, robot, cam = _rig()
    spool = Spool(tmp_path)
    calib = StageCalibration(um_per_px=0.25, analysis_um_per_px=0.125)              # 2x
    s = Scanner(robot, cam, spool, calib).run(ScanConfig(origin=(4000, 4000), area_um=(160, 120), max_fields=1, z_start=3000))
    assert s.status == "complete", s.error
    frame = spool.frames(s.scan_id)[0]
    image = spool.read_frame(frame)
    from PIL import Image
    import io

    assert Image.open(io.BytesIO(image)).size == (1280, 960)                          # camera 640x480 at 2x
    assert hashlib.sha256(image).hexdigest() == frame["sha256"]
    assert build_passport(spool, s.scan_id, frame)["calibration"]["um_per_px"] == 0.125

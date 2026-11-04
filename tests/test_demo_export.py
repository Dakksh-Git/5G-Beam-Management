import importlib.util
from pathlib import Path

import numpy as np
import scipy.io as sio

_spec = importlib.util.spec_from_file_location(
    "export_demo_bundle", Path(__file__).resolve().parents[1] / "scripts" / "export_demo_bundle.py"
)
export = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export)


def test_lidar_2d_converts_polar_to_cm_and_drops_empty_returns(tmp_path):
    scan = np.array([[2.0, 0.0], [0.0, 1.0], [3.0, np.pi / 2], [1.5, np.pi]])  # (range m, angle rad); 0 = no return
    sio.savemat(tmp_path / "scan.mat", {"data": scan})
    xy = export.lidar_2d(tmp_path / "scan.mat")
    assert xy.dtype == np.int16
    np.testing.assert_array_equal(xy, [[200, 0], [0, 300], [-150, 0]])


def test_lidar_3d_reads_ply_crops_range_and_subsamples(tmp_path):
    rng = np.random.default_rng(0)
    near = np.c_[rng.uniform(-30, 30, (export.LIDAR3D_MAX_POINTS + 500, 3)), rng.integers(0, 300, export.LIDAR3D_MAX_POINTS + 500)]
    far = np.array([[export.LIDAR3D_MAX_RANGE_M + 5, 0.0, 1.0, 7]])
    pts = np.vstack([near, far])
    header = f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\nproperty double x\nproperty double y\nproperty double z\nproperty ushort intensity\nend_header\n"
    body = "\n".join(f"{x} {y} {z} {int(i)}" for x, y, z, i in pts)
    (tmp_path / "cloud.ply").write_text(header + body + "\n")

    out = export.lidar_3d(tmp_path / "cloud.ply", np.random.default_rng(1))
    assert out.shape == (export.LIDAR3D_MAX_POINTS, 4) and out.dtype == np.int16
    assert (np.hypot(out[:, 0], out[:, 1]) / 100 < export.LIDAR3D_MAX_RANGE_M).all()  # the far point is cropped
    assert out[:, 3].min() >= 0 and out[:, 3].max() <= 255  # intensity clipped to a byte
    kept = {tuple(r) for r in np.round(near[:, :3] * 100).astype(np.int16).tolist()}
    assert all(tuple(r) in kept for r in out[:, :3].tolist())  # subsampled rows are real points, in cm


def test_pick_passes_is_even_and_deterministic():
    seq = np.repeat([1, 2, 5, 9, 12, 20, 30], 3)
    assert export.pick_passes(seq, 3) == [1, 9, 30]
    assert export.pick_passes(seq, 50) == [1, 2, 5, 9, 12, 20, 30]


def test_quantise_maps_window_to_bytes_and_clips():
    q = export.quantise(np.array([-10.0, 0.0, 5.0, 10.0, 99.0]), 0.0, 10.0)
    np.testing.assert_array_equal(q, [0, 0, 128, 255, 255])

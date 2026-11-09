"""Drift monitor: PSI / KS, the flag, hysteresis and the one-sided loss check."""

import json

import numpy as np
import pytest

from beammgmt.v2.deploy.monitor import DriftMonitor, MonitorConfig, ks, psi


def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-9)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.5
    assert np.isnan(psi(a, np.array([np.nan])))


def test_ks_detects_shift():
    rng = np.random.default_rng(1)
    s0, p0 = ks(rng.normal(0, 1, 500), rng.normal(0, 1, 500))
    s1, p1 = ks(rng.normal(0, 1, 500), rng.normal(1, 1, 500))
    assert p0 > 0.01 > p1 and s1 > s0


def feed(mon: DriftMonitor, x: np.ndarray, y: np.ndarray | None = None) -> None:
    for i, v in enumerate(x):
        sample = {"a": float(v)}
        if y is not None:
            sample["loss_db"] = float(y[i])
        mon.update(sample)


def test_stable_stream_never_flags_and_shift_flags():
    rng = np.random.default_rng(2)
    mon = DriftMonitor(MonitorConfig(reference_size=300, window=200, check_every=10))
    feed(mon, rng.normal(0, 1, 300 + 400))
    assert not mon.drifting and mon.n_drift_checks > 0
    assert mon.snapshot()["reference_ready"]
    feed(mon, rng.normal(2.0, 1, 300))  # the window now holds shifted data
    assert mon.drifting and mon.snapshot()["streams"]["a"]["flagged"]


def test_hysteresis_recovers_only_after_calm_checks():
    rng = np.random.default_rng(3)
    mon = DriftMonitor(MonitorConfig(reference_size=300, window=200, check_every=10, recovery=3))
    feed(mon, rng.normal(0, 1, 500))
    feed(mon, rng.normal(3, 1, 250))
    assert mon.drifting
    feed(mon, rng.normal(0, 1, 600))
    assert not mon.drifting


def test_explicit_reference_and_mixed_streams():
    rng = np.random.default_rng(4)
    mon = DriftMonitor(MonitorConfig(reference_size=100, window=100, check_every=5, flag_streams=("loss_db",)))
    mon.set_reference({"a": rng.normal(0, 1, 2000)})
    feed(mon, rng.normal(5, 1, 300), rng.exponential(0.05, 300))  # input stream shifted, loss fine
    snap = mon.snapshot()
    assert snap["streams"]["a"]["flagged"] and not mon.drifting  # reported, but not a flag stream
    feed(mon, rng.normal(0, 1, 100), rng.exponential(0.05, 100) + 4.0)  # realised loss jumps by 4 dB
    assert mon.drifting


def test_loss_margin_is_one_sided():
    rng = np.random.default_rng(5)
    mon = DriftMonitor(MonitorConfig(reference_size=200, window=100, check_every=5, flag_streams=("loss_db",),
                                     psi_threshold=1e9))  # PSI off: only the mean-margin rule can fire
    for _ in range(200):
        mon.update({"loss_db": float(rng.uniform(3, 4))})
    for _ in range(150):
        mon.update({"loss_db": float(rng.uniform(0, 0.5))})  # loss got much better: not drift
    assert not mon.drifting
    for _ in range(150):
        mon.update({"loss_db": float(rng.uniform(7, 8))})  # +4 dB worse
    assert mon.drifting


def test_snapshot_serialises_and_reset_window():
    mon = DriftMonitor(MonitorConfig(reference_size=10, window=10, check_every=1))
    for i in range(40):
        mon.update({"a": float(i % 7)})
    json.dumps(mon.snapshot(), allow_nan=True)
    mon.reset_window()
    assert not mon.drifting and not mon.recent


def test_loss_monitor_flags_sustained_loss_clears_with_hysteresis_and_ignores_sparse_spikes():
    from beammgmt.v2.deploy.monitor import LossMonitor, LossMonitorConfig

    mon = LossMonitor(LossMonitorConfig(window=30, on_db=1.0, off_db=0.5))
    healthy = np.zeros(300)
    healthy[::20] = 6.0  # an occasional 6 dB miss: window mean 0.2-0.4 dB, never above 1 dB
    for x in healthy:
        assert not mon.update({"loss_db": float(x), "confidence": 0.3})
    for _ in range(40):
        mon.update({"loss_db": 3.0})
    assert mon.drifting and mon.n_raised == 1
    for _ in range(10):  # mean falls through 1.0 but not below 0.5: still flagged (hysteresis)
        mon.update({"loss_db": 0.6})
    assert mon.drifting
    for _ in range(30):
        mon.update({"loss_db": 0.0})
    assert not mon.drifting
    assert not mon.update({"loss_db": float("nan")}) and mon.snapshot()["n_raised"] == 1

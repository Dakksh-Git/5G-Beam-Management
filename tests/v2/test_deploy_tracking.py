"""E7 measurement model and non-learned closed-loop strategies (docs/v2/experiments/E7_baseline_suite.md)."""

import numpy as np
from test_deploy_replay import CFG, T, synthetic_drive

from beammgmt.v2.deploy.replay import FullSweep, Hold, ReplayConfig, drive_seed, nr_l1rsrp, observe, replay_drive
from beammgmt.v2.deploy.tracking import (
    GeoPointer,
    Geometry,
    Hierarchical,
    HoldTrigger,
    Popularity,
    RandomK,
    Tracker,
    nearest_beams,
)

GEO = Geometry(theta=0.0, b=31.5, a=45.3, boresight=0.0)
C1 = ReplayConfig(noise_floor=1e-3, meas_sigma_db=1.0, nr_quant=True, meas_seed=7)


def test_exact_config_leaves_powers_untouched():
    x = np.array([1e-3, 2e-3, 5e-2])
    assert CFG.exact and observe(x, None, CFG) is x
    assert not C1.exact


def test_nr_quantiser_grid():
    db = np.array([-71.3, -72.9, -80.1, -120.0])
    q = nr_l1rsrp(db)
    assert q[0] == -71.0  # strongest: 1 dB resolution
    assert np.all((q[0] - q[1:]) % 2 == 0) and np.all(q[0] - q[1:] <= 30)  # 2 dB differential, 30 dB range
    assert np.array_equal(nr_l1rsrp(q), q)  # its own grid is a fixed point


def test_common_random_numbers_and_scoring_on_true_powers():
    d = synthetic_drive()
    a = drive_seed(C1, d.name).normal(0, 1, (5, 64))
    b = drive_seed(C1, d.name).normal(0, 1, (5, 64))
    assert np.array_equal(a, b)  # every strategy of a drive draws the same errors
    exact = replay_drive(d, FullSweep(), CFG)
    noisy = replay_drive(d, FullSweep(), ReplayConfig(noise_floor=1e-3, meas_sigma_db=3.0, meas_seed=7))
    assert exact.mean_loss_db == 0.0 and noisy.mean_loss_db > 0.0  # served = best OBSERVED, scored on the truth
    assert noisy.mean_overhead == 1.0


def test_c0_replay_of_e5_strategies_is_unchanged_by_the_measurement_hooks():
    d = synthetic_drive()
    r = replay_drive(d, Hold(2), CFG)
    assert abs(r.mean_overhead - (79 * 5 + 64) / (80 * 64)) < 1e-9 and r.mean_loss_db < 0.05
    assert len(r.eval_served) == r.n_eval


def test_nearest_beams_and_pointer():
    assert nearest_beams(10.4, 3, 64).tolist() == [10, 11, 9]
    assert nearest_beams(-3.0, 2, 64).tolist() == [0, 1]
    assert abs(GEO.centre(np.array([0.0, 20.0])) - 31.5) < 1e-12  # on boresight -> the centre beam


def test_tracker_without_gain_or_extrapolation_is_the_pointer():
    d = synthetic_drive()
    geo = replay_drive(d, GeoPointer(GEO, 3), CFG)
    trk = replay_drive(d, Tracker(GEO, 3, alpha=0.0, extrapolate=False, label="trk0", anchor=False), CFG)
    assert geo.eval_served == trk.eval_served and geo.beams_swept == trk.beams_swept


def test_tracker_offset_learns_a_miscalibration():
    d = synthetic_drive(speed=0.2)
    wrong = Geometry(theta=0.0, b=31.5 + 6.0, a=45.3, boresight=0.0)  # pointer 6 beams off
    plain = replay_drive(d, GeoPointer(wrong, 3), CFG)
    trk = replay_drive(d, Tracker(wrong, 3, alpha=0.6), CFG)
    assert trk.mean_loss_db < plain.mean_loss_db


def test_pointer_falls_back_without_gps():
    r = replay_drive(synthetic_drive(valid=False), GeoPointer(GEO, 3), CFG)
    assert r.mean_overhead == 1.0 and r.reasons.get("no_gps", 0) == T - 1


def test_hierarchical_costs_16_beams_per_frame():
    d = synthetic_drive()
    r = replay_drive(d, Hierarchical(), CFG)
    assert r.beams_swept == 64 + 16 * (T - 1) and r.mean_loss_db < 0.5
    r1 = replay_drive(d, Hierarchical(), C1)
    assert r1.beams_swept == r.beams_swept


def test_trigger_sweeps_after_a_power_drop():
    d = synthetic_drive(speed=2.0)  # faster than hold +/-1 can follow
    r = replay_drive(d, HoldTrigger(1), CFG)
    plain = replay_drive(d, Hold(1), CFG)
    assert r.reasons.get("trigger", 0) > 0 and r.mean_loss_db < plain.mean_loss_db


def test_floors_are_deterministic():
    d = synthetic_drive()
    a, b = replay_drive(d, RandomK(3), CFG), replay_drive(d, RandomK(3), CFG)
    assert a.eval_served == b.eval_served
    p = replay_drive(d, Popularity(np.array([5, 6, 7])), CFG)
    assert p.beams_swept == 64 + 3 * (T - 1)

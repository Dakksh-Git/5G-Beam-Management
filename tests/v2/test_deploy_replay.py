"""Closed-loop replay on a synthetic drive: only swept beams are measured, errors compound, fallbacks count."""

import numpy as np

from beammgmt.v2.deploy.monitor import DriftMonitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import (
    Adaptive,
    Context,
    Drive,
    FullSweep,
    Hold,
    ReplayConfig,
    compare,
    pool,
    replay_drive,
)

T = 80
CFG = ReplayConfig(noise_floor=1e-3)


def synthetic_drive(speed: float = 0.5, valid: bool = True, name: str = "syn") -> Drive:
    """The best beam moves `speed` beams per frame from beam 5; Gaussian power profile, floor 1e-4."""
    centre = 5.0 + speed * np.arange(T)
    beams = np.arange(64)[None, :]
    powers = np.exp(-0.5 * ((beams - centre[:, None]) / 1.5) ** 2) + 1e-4
    t = np.arange(T) * 0.1
    pos = np.column_stack([centre, np.full(T, 20.0)])
    return Drive(name, powers, pos, np.full(T, valid), t, np.ones(T, bool))


def extrapolating_scorer(beam: np.ndarray, gps: np.ndarray) -> np.ndarray:
    """Peak at last + (last - previous) served beam: a stand-in learned model that tracks the motion."""
    pred = int(np.clip(beam[-1] + (beam[-1] - beam[-2]), 0, 63))
    s = np.zeros(64)
    s[pred], s[min(pred + 1, 63)], s[max(pred - 1, 0)] = 10.0, 8.0, 8.0
    return s


def test_full_sweep_is_the_oracle():
    r = replay_drive(synthetic_drive(), FullSweep(), CFG)
    assert r.mean_overhead == 1.0 and r.mean_loss_db == 0.0 and r.outage_frac == 0.0 and r.n_fallback == 0


def test_sample_and_hold_gets_stuck_and_local_sweep_tracks():
    drive = synthetic_drive(speed=0.5)
    hold = replay_drive(drive, Hold(0), CFG)
    local = replay_drive(drive, Hold(2), CFG)
    assert hold.mean_loss_db > 3.0 and hold.outage_frac > 0.2  # never re-measures: the error compounds
    assert local.mean_loss_db < 0.05 and local.outage_frac == 0.0  # +-2 beams per frame covers 0.5 beam/frame
    assert abs(local.mean_overhead - (79 * 5 + 64) / (80 * 64)) < 1e-9 and hold.mean_overhead < local.mean_overhead < 1.0
    assert hold.n_fallback == 1 and local.n_fallback == 1  # only the first frame has no history


def test_history_never_includes_the_frame_being_served():
    drive = synthetic_drive()
    served = np.arange(T, dtype=np.int64)
    ctx = Context(drive, CFG, 10, served)
    beams, pos, valid, age, lead = ctx.history()
    assert beams[-1] == 9 and len(beams) - lead <= CFG.seq_len and lead == 1 and age == 0.0
    assert pos[-1][0] == drive.pos[9][0]


def test_only_swept_beams_are_visible_and_served_beam_is_best_of_swept():
    seen: list[tuple[int, np.ndarray]] = []

    def stuck_scorer(beam: np.ndarray, gps: np.ndarray) -> np.ndarray:
        seen.append((int(beam[-1]), beam.copy()))
        s = np.zeros(64)
        s[40] = 20.0  # confidently wrong: always beam 40
        return s

    drive = synthetic_drive()
    r = replay_drive(drive, Adaptive(stuck_scorer, PolicyConfig()), CFG)
    # the model keeps seeing the beam it served (40 after the first sweep) -- never the genie best beam
    assert all(last == 40 for last, _ in seen[1:])
    assert r.mean_loss_db > 3.0 and r.mean_overhead < 0.05  # wrong and confident: error compounds, no recovery


def test_adaptive_policy_with_a_tracking_scorer_is_cheap_and_accurate():
    r = replay_drive(synthetic_drive(), Adaptive(extrapolating_scorer, PolicyConfig(min_conf=0.05)), CFG)
    assert r.mean_loss_db < 0.1 and r.mean_overhead < 0.25 and r.outage_frac == 0.0


def test_invalid_gps_forces_full_sweeps_after_the_first_frame():
    drive = synthetic_drive(valid=False)
    r = replay_drive(drive, Adaptive(extrapolating_scorer, PolicyConfig()), CFG)
    assert r.mean_overhead == 1.0 and r.mean_loss_db == 0.0
    assert r.n_fallback == T and r.reasons.get("no_gps_fix", 0) == T - 1  # frame 0: no history


def test_refresh_recovers_a_stuck_hold():
    drive = synthetic_drive(speed=0.5)
    plain = replay_drive(drive, Hold(0), CFG)
    fresh = replay_drive(drive, Hold(0, refresh_every=10), CFG)
    assert fresh.n_refresh == T // 10 - 1 and fresh.mean_loss_db < plain.mean_loss_db
    assert fresh.n_fallback == 1  # refreshes are scheduled, not fallbacks


def test_monitor_forced_fallback_is_a_full_sweep_and_counted():
    mon = DriftMonitor(MonitorConfig(reference_size=10, window=10, check_every=1, flag_streams=("loss_db",)))
    mon.set_reference({"loss_db": np.zeros(50)})
    for _ in range(10):
        mon.update({"loss_db": 9.0})
    assert mon.drifting
    r = replay_drive(synthetic_drive(), Adaptive(extrapolating_scorer, PolicyConfig(min_conf=0.05), monitor=mon), CFG)
    assert r.reasons.get("drift", 0) > 0 and r.mean_loss_db < 0.1


def test_compare_and_pool():
    drives = [synthetic_drive(0.5, name="a"), synthetic_drive(0.3, name="b")]
    per, pooled = compare(drives, [FullSweep(), Hold(2)], CFG)
    assert [p["strategy"] for p in pooled] == ["full_sweep", "hold_local_n2"]
    assert pooled[0]["n_frames"] == 2 * T and pooled[0]["mean_overhead"] == 1.0
    assert pool(per["hold_local_n2"])["mean_overhead"] < 0.1
    assert set(per["full_sweep"][0].as_dict()) >= {"mean_overhead", "mean_loss_db", "outage_frac", "n_fallback"}


def test_replay_inputs_equal_the_training_windows_with_gaps_and_low_rates(make_table):
    """The deployment input builder (replay history + build_model_inputs, true beams) reproduces the training
    window tensors exactly, also where the frame before the 1 s window is older than 1 s (5 Hz, gaps): its
    displacement still feeds the oldest step, as in training (regression, found by the E5 parity check)."""
    from beammgmt.v2.deploy.inputs import build_model_inputs
    from beammgmt.v2.deploy.replay import drives_from_table
    from beammgmt.v2.pipeline.features import build_inputs, make_windows

    rng = np.random.default_rng(0)
    times = {1: list(np.arange(30) * 0.2),  # 5 Hz: 6 frames per second, the 7th is outside the window
             2: list(np.arange(20) * 0.1) + list(2.0 + 0.6 + np.arange(20) * 0.1),  # a 0.6 s gap
             3: list(np.cumsum(rng.uniform(0.05, 0.3, 40)))}  # irregular
    tab = make_table({1_000_000 + p: ts for p, ts in times.items()}, num_beams=64)
    n = len(tab)
    tab.beam = rng.integers(0, 64, n)
    tab.pos_causal = np.column_stack([rng.uniform(-30, 30, n), rng.uniform(5, 40, n)])
    tab.gps_valid = rng.random(n) > 0.1
    for h in (0.1, 0.5):
        ws = make_windows(tab, h)
        inp = build_inputs(ws)
        checked = 0
        for uid in np.unique(tab.pass_uid):
            rows = np.flatnonzero(tab.pass_uid == uid)
            d = drives_from_table(tab, np.array([uid]))[0]
            for k in np.flatnonzero(ws.pass_ids == uid):
                j = int(np.searchsorted(rows, ws.target_idx[k]))
                cur = int(np.searchsorted(rows, ws.t_idx[k]))
                ctx = Context(d, ReplayConfig(lag=j - cur, seq_len=inp.seq_len), j, np.asarray(tab.beam[rows], np.int64))
                hb, hp, hv, _, lead = ctx.history()
                b, g = build_model_inputs(hb, hp, hv, inp.seq_len, lead=lead)
                np.testing.assert_array_equal(b, inp.beam_hist[k])
                np.testing.assert_allclose(g, inp.gps_side[inp.steps[k]], atol=1e-6)
                checked += 1
        assert checked > 20


def test_e6b_fault_rotates_positions_only():
    from beammgmt.v2.pipeline.runner_e6 import rotate_drive

    d = synthetic_drive()
    r = rotate_drive(d, 90.0)
    assert r.powers is d.powers and r.link is d.link and r.t_s is d.t_s and r.gps_valid is d.gps_valid
    # compass sense: a user due north (bearing 0) moves to due east (bearing 90)
    north = Drive("n", d.powers[:1], np.array([[0.0, 10.0]]), d.gps_valid[:1], d.t_s[:1], d.link[:1])
    np.testing.assert_allclose(rotate_drive(north, 90.0).pos, [[10.0, 0.0]], atol=1e-12)
    np.testing.assert_allclose(np.hypot(*r.pos.T), np.hypot(*d.pos.T))  # range unchanged

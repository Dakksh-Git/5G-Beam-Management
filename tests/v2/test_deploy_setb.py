"""E13 fixed Set-B strategy (docs/v2/experiments/E13_fixed_setb_case2.md section 7)."""

import numpy as np
from test_deploy_replay import CFG, T, synthetic_drive

from beammgmt.v2.deploy import setb as SB
from beammgmt.v2.deploy.replay import Context, ReplayConfig, replay_drive
from beammgmt.v2.eval.metrics import sanitize_powers


class Recorder:
    """A stand-in model: records the GPS+Set-B input it was given and prefers beams 30, 31, 33, ..."""

    def __init__(self) -> None:
        self.inputs: list[np.ndarray] = []

    def __call__(self, beam: np.ndarray, gps: np.ndarray) -> np.ndarray:
        self.inputs.append(gps.copy())
        s = np.zeros(64)
        s[[30, 31, 36, 33]] = [9.0, 8.0, 7.0, 6.0]  # 36 is in B8: skipped
        return s


def test_features_follow_the_definition() -> None:
    p = 10.0 ** (np.array([[0.0, -10.0, -30.0, -45.0]]) / 10.0)
    np.testing.assert_allclose(SB.setb_features(p)[0], [1.0, 2 / 3, 0.0, 0.0], atol=1e-6)
    pw = np.vstack([p[0].tolist() * 16, np.full(64, np.nan)])
    f = SB.table_features(pw, SB.SETS[8])
    assert f.shape == (2, 8) and not f[1].any()  # an unmeasurable frame reads zeros


def test_sweep_is_set_b_plus_k_new_beams() -> None:
    drive = synthetic_drive()
    for mode, k in (("model", 3), ("hold", 1), ("hold", 3), ("only", 0)):
        st = SB.SetB(SB.SETS[8], k, mode, Recorder() if mode == "model" else None)
        r = replay_drive(drive, st, CFG)
        assert r.frame_swept[0] == 64 and set(r.frame_swept[1:]) == {8 + k}  # frame 0: full sweep (no history)
    st = SB.SetB(SB.SETS[8], 3, "model", Recorder())
    d = st.decide(Context(drive, CFG, 5, np.full(T, 7, np.int64)))
    assert set(d.beams.tolist()) == set(SB.SETS[8].tolist()) | {30, 31, 33}


def test_inputs_are_the_observed_set_b_whatever_was_served() -> None:
    drive = synthetic_drive()
    rec = Recorder()
    replay_drive(drive, SB.SetB(SB.SETS[16], 1, "model", rec), CFG)
    truth = SB.setb_features(sanitize_powers(drive.powers)[:, SB.SETS[16]])
    # frame j's input ends at frame j - 1 (lag 1); under exact measurement it equals the true Set-B features
    last = np.array([x[-1, -16:] for x in rec.inputs])
    np.testing.assert_allclose(last, truth[: len(last)], atol=1e-6)
    noisy = ReplayConfig(noise_floor=1e-3, meas_sigma_db=1.0, nr_quant=True, meas_seed=1)
    rec2 = Recorder()
    replay_drive(drive, SB.SetB(SB.SETS[16], 1, "model", rec2), noisy)
    assert not np.allclose(np.array([x[-1, -16:] for x in rec2.inputs]), last)  # C1: the observed (noisy) values


def test_history_idx_matches_context_history() -> None:
    drive = synthetic_drive()
    served = np.arange(T, dtype=np.int64)
    for j in (1, 2, 5, 9, 30):
        ctx = Context(drive, CFG, j, served)
        beams, pos, _, _, lead = ctx.history()
        idx, ld = SB.history_idx(ctx)
        assert ld == lead and beams == idx.tolist()
        np.testing.assert_array_equal(pos, drive.pos[idx])

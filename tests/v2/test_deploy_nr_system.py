"""E9 3GPP mapping helpers (docs/v2/experiments/E9_system_replay.md section 8)."""

from __future__ import annotations

import numpy as np
import pytest

from beammgmt.v2.deploy import nr_system as NR
from beammgmt.v2.deploy.replay import Drive


def _drive(t: int = 20) -> Drive:
    rng = np.random.default_rng(0)
    valid = np.ones(t, bool)
    valid[3] = False
    pos = np.c_[np.arange(t, dtype=float), np.full(t, 10.0)]
    pos[~valid] = 0.0
    return Drive("pass7", rng.random((t, 64)), pos, valid, np.arange(t) * 0.1, np.ones(t, bool))


def test_report_bits_match_ts38212() -> None:
    assert NR.cri_bits(64) == 6 and NR.cri_bits(3) == 2 and NR.cri_bits(1) == 0
    assert NR.FULL_REPORT_BITS == 4 * 6 + 7 + 3 * 4
    bits, reports = NR.uci_bits(3, 0.0, ue_side=False)
    assert bits == 2 + 7 and reports == 1
    bits, reports = NR.uci_bits(5, 0.0, ue_side=True)  # predicted 5 beams need two report instances
    assert bits == 3 + 7 + 30 and reports == 1 + 2
    bits, _ = NR.uci_bits(3, 1.0, ue_side=True)
    assert bits == NR.FULL_REPORT_BITS


def test_airtime_and_crossovers() -> None:
    assert NR.airtime(64, 100) == pytest.approx(64 / 11200)
    assert NR.crossover_dl(3.2, 1) == 20  # 20 * 3.2 = 64
    assert NR.crossover_dl(4.0, 4) == 64
    assert NR.crossover_ul(3.0, 1) is None  # per-UE UL sweeps: prediction is cheaper at every N
    assert NR.crossover_ul(20.0, 4) is not None
    assert NR.shared_symbols("UL", 9, mux=4) == 64 * 3


def test_spectral_efficiency_bounds() -> None:
    se = NR.spectral_efficiency(np.array([10 ** -1.1, 1.0, 1e6]))
    assert se[0] == 0.0 and se[1] == pytest.approx(0.6) and se[2] == pytest.approx(NR.SE_MAX)
    snr = NR.snr_lin(np.array([1.0, 3.0]), 1.0, 10.0)
    assert snr[0] == pytest.approx(0.1) and snr[1] == pytest.approx(20.0)


def test_degrade_identity_and_delay() -> None:
    d = _drive()
    assert NR.degrade_gps(d, 0, 0.0) is d
    g = NR.degrade_gps(d, 2, 0.0)
    assert not g.gps_valid[:2].any() and np.array_equal(g.pos[2:], d.pos[:-2])
    assert np.array_equal(g.gps_valid[2:], d.gps_valid[:-2]) and np.array_equal(g.powers, d.powers)


def test_degrade_noise_common_draw_and_invalid_untouched() -> None:
    d = _drive()
    a, b = NR.degrade_gps(d, 0, 1.0), NR.degrade_gps(d, 0, 3.0)
    ea, eb = a.pos - d.pos, b.pos - d.pos
    assert np.allclose(eb, 3 * ea)  # one draw per drive, scaled by sigma
    assert np.all(ea[3] == 0)  # invalid fix unchanged
    bias = NR.degrade_gps(d, 0, 1.0, "bias").pos - d.pos
    assert np.allclose(bias[d.gps_valid], bias[0])
    with pytest.raises(ValueError):
        NR.degrade_gps(d, 0, 1.0, "pink")

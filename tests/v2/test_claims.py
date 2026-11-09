"""Claims as tests (roadmap v2.1, optional item 5): every v2 headline number in README.md and docs/v2/MODEL_CARD.md
is recomputed from the committed results file it comes from, and the sentence that states it must still be in the
document. A rerun that changes a result, or an edit that changes a sentence, fails here until both agree again.

The results files are committed (outputs/v2/<exp>/<exp>_results.json); a checkout without them skips.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v2"
ALL8 = {"tempe_s31", "tempe_s3_s4", "tempe_s5", "tempe_s6", "az_s7", "tempe_mcallister_s8s9", "S32+S33", "S34"}


def results(exp: str) -> dict[str, Any]:
    p = OUT / exp / f"{exp}_results.json"
    if not p.exists():
        pytest.skip(f"{p} is not in this checkout")
    return dict(json.loads(p.read_text()))


def text(rel: str) -> str:
    return " ".join((ROOT / rel).read_text(encoding="utf-8").split())


def stated(rel: str, *phrases: str) -> None:
    t = text(rel)
    for ph in phrases:
        assert " ".join(ph.split()) in t, f"{rel} no longer states: {ph!r}"


def r2(x: float) -> str:
    return f"{x:.2f}".replace("-", "−")


def test_e4_two_passes_recommended() -> None:
    sm = results("e4")["summary"]
    assert sm["recommended_n"] == 2
    assert len(sm["per_n"]["2"]["sites_benefit"]) == 7 and sm["per_n"]["2"]["sites_hurt"] == []
    assert sm["per_n"]["1"]["sites_hurt"]  # "One pass can hurt"
    stated("README.md", "7 of 8 sites benefit and none is hurt. One pass can hurt.")


def test_e5_closed_loop_beats_hold_at_all_sites() -> None:
    r = results("e5")
    assert set(r["summary"]["sites_better"]) == ALL8 and r["summary"]["sites_worse"] == []
    d = [x["verdict"] for s in r["sites"].values() for x in s["contrasts"] if x["family"] == "D"]
    assert (d.count("better"), len(d), d.count("worse")) == (22, 24, 0)
    p = r["sites"]["tempe_mcallister_s8s9"]["pooled"]
    assert f"{p['ft_2:K3']['loss_db']:.2f}" == "0.05" and f"{p['hold_local_n1']['loss_db']:.1f}" == "5.4"
    stated("README.md", "at all 8 unseen sites (22 of 24 cells better, none worse)",
           "At S8S9 with K=3 the loss is 0.05 dB, against 5.4 dB for hold + local")


def test_e6b_monitor_is_partial() -> None:
    sm = results("e6b")["summary"]
    assert len(sm["F_better_sites"]) == 6 and sm["M1_validated"]
    stated("README.md", "meets the pre-registered rule at 6 of 8 sites", "so it rescues 5")


def test_e7_learned_not_justified_over_tracking() -> None:
    sm = results("e7")["summary"]
    assert set(sm["rr1_sites_practically_better"]) == {"tempe_s3_s4", "tempe_mcallister_s8s9", "S32+S33", "S34"}
    assert not sm["rr1_learned_justified_over_tracking"]
    assert len(sm["rr2_sites_not_worse_vs_refresh"]) == 7 and sm["rr2_matches_resweeping_tracker"]
    stated("README.md", "practically better than a self-calibrating GPS tracker at 4 sites",
           "match or beat a hold that re-sweeps every 10 frames at 7 of 8 sites")


def test_e8b_union_hybrid_confirmed() -> None:
    r = results("e8b")
    assert r["confirmed"]
    c = {x["b"]: x for x in r["conds"]["C1"]["contrasts"]}
    ft, trk = c["ft_2:K3"], c["trk:K3"]
    assert r["conds"]["C1"]["drives"] == 26
    assert not ft["verdict"].startswith("worse") and ft["ci_adj_hi"] < 0.1 and trk["verdict"] == "better (practical)"
    phrase = (f"not worse than the model ({r2(ft['mean_db_diff'])} dB, CI upper +{ft['ci_adj_hi']:.2f}) and better "
              f"than the tracker ({r2(trk['mean_db_diff'])} dB)")
    stated("README.md", "26 drives, pooled, realistic measurement", phrase)
    stated("docs/v2/MODEL_CARD.md", f"better than the tracker ({r2(trk['mean_db_diff'])} dB)")


def test_e10_exposure_bias_diagnosed_not_fixed() -> None:
    r = results("e10")
    sm = r["summary"]
    assert set(sm["rr1_sites"]) == ALL8 and sm["rr1_exposure_bias_supported"]
    assert not sm["rr2_noise_2"]["mitigates"] and not sm["rr2_dagger_2"]["mitigates"]
    assert len(sm["rr2_dagger_2"]["k1_practically_better"]) == 5
    s89 = {(x["a"], x["b"]): x for x in r["sites"]["tempe_mcallister_s8s9"]["conds"]["C1"]["contrasts"]}
    d3 = s89[("dagger_2:K3", "ft_2:K3")]
    assert d3["verdict"].startswith("worse")
    stated("README.md", "practically better at 5 sites", f"regresses at K=3 at S8S9 (+{d3['mean_db_diff']:.2f} dB)")


def test_e11_conformal_valid_not_efficient() -> None:
    r = results("e11")
    sm = r["summary"]
    assert set(sm["rr1_valid_sites"]["a10"]) == ALL8 and set(sm["rr1_valid_sites"]["a05"]) == ALL8 and sm["rr1_valid"]
    assert len(sm["rr2_efficient_sites"]) == 3 and not sm["rr2_efficient"]
    cov = [v["arms"]["ft_2m:K3"]["coverage"] for v in r["sites"].values()]
    ratios = [v["rr2"]["aci_overhead"] / v["rr2"]["comparator_overhead"] for v in r["sites"].values()
              if v["rr2"]["comparator_overhead"]]
    stated("README.md", f"fixed K=3 ranges from {100 * min(cov):.0f}% to {100 * max(cov):.0f}%",
           f"It costs {min(ratios):.1f}-{max(ratios):.1f} times the beams of a fixed K with the same coverage",
           "the efficiency rule failed (3 of 8 sites)")


def test_e12_union_hybrid_survives_spatial_grouping() -> None:
    r = results("e12")
    sm = r["summary"]
    assert sm["rr2_union_default_without_neighbours"] and sm["rr4_one_session_suffices"]
    assert not sm["rr1_robust_to_spatial_grouping"] and not sm["rr3_adaptation_transfers"]
    p = {x["b"]: x for x in r["pooled_spatial"]["C1"]["P"]}
    g = {s: {x["a"]: x for x in v["conds"]["C1"]["G"]} for s, v in r["sites"].items() if "G" in v["conds"]["C1"]}
    lg = {s: g[s]["losog:K3"]["mean_db_diff"] for s in g}
    hy = max(abs(g[s]["hybug:K3"]["mean_db_diff"]) for s in g)
    stated("README.md", f"better than the model alone ({r2(p['ft2g:K3']['mean_db_diff'])} dB) and the tracker "
           f"({r2(p['trk:K3']['mean_db_diff'])} dB)", f"within ±{hy:.2f} dB but mostly unresolved",
           f"(S5 +{lg['tempe_s5']:.2f}, S8S9 {r2(lg['tempe_mcallister_s8s9'])} dB)",
           "not worse on other sessions at 3 of 4 sites")


def test_e13_set_b_adds_value_but_does_not_beat_the_hybrid() -> None:
    r = results("e13")
    sm = r["summary"]
    assert len(sm["rr1_sb8k3_better_than_sb8hold3"]) == 7 and sm["rr1_ai_adds_value_over_set_b"]
    assert len(sm["rr2_sb8k3_not_worse_than_hybu_k11"]) == 4 and not sm["rr2_case2_matches_hybrid_at_equal_beams"]
    assert all(v["max_abs_setb_feature_diff"] == 0.0 for v in r["parity"].values())
    a = [x for v in r["sites"].values() for x in v["conds"]["C1"]["A"] if x["a"] == "sb8:K3"]
    prac = sorted(-x["mean_db_diff"] for x in a if x["verdict"] == "better (practical)")
    stated("README.md", f"practically better by {prac[0]:.2f}-{prac[-1]:.2f} dB at {len(prac)})",
           "at 7 of 8 sites", "matches the union hybrid at only 4 of 8 sites")

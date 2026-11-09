"""configs/v2/experiments.yaml lists the settings the v2 experiments ran with; it must agree with the code."""

from pathlib import Path

import yaml

from beammgmt.v2.deploy.monitor import LossMonitor, LossMonitorConfig
from beammgmt.v2.models import zoo
from beammgmt.v2.pipeline import (
    analysis,
    analysis_e2,
    analysis_e4,
    fit,
    runner_e2,
    runner_e4,
    runner_e5,
    runner_e6,
    sites,
)

CFG = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "v2" / "experiments.yaml").read_text())


def test_common_settings_match_the_code():
    c = CFG["common"]
    assert c["num_beams"] == fit.NUM_BEAMS
    assert tuple(c["horizons_s"]) == sites.HORIZONS == analysis.HORIZONS
    assert c["window"] == {"seq_len": sites.SEQ_LEN, "window_s": sites.WINDOW_S}
    assert c["seeds"] == sites.N_SEEDS
    t = c["training"]
    assert (t["lr"], t["weight_decay"], t["batch"], t["grad_clip"]) == (fit.LR, fit.WEIGHT_DECAY, fit.BATCH, fit.GRAD_CLIP)
    assert (t["inner_select_frac"], t["inner_seed_base"]) == (sites.SELECT_FRAC, sites.INNER_SEED_BASE)
    s = c["statistics"]
    assert (s["bootstrap_resamples"], s["alpha"], s["tie_mde_db"]) == (analysis.N_BOOT, analysis.ALPHA, analysis.TIE_MDE_DB)


def test_e1_to_e3_settings_match_the_code():
    e1 = CFG["e1"]
    assert (e1["folds"], e1["fold_seed"]) == (sites.N_FOLDS, sites.FOLD_SEED)
    assert tuple(e1["models"]) == analysis.LEARNED and tuple(e1["baselines"]) == analysis.BASELINE_ORDER
    assert tuple(e1["primary_k"]) == analysis.PRIMARY_KS
    assert {k: (tuple(v["scenarios"]), tuple(v["budget_grid"])) for k, v in e1["sites"].items()} == {
        k: (v.scenarios, v.budgets) for k, v in sites.SITES.items()}
    e2 = CFG["e2"]
    assert tuple(e2["budget_grid"]) == runner_e2.BUDGET_GRID and tuple(e2["k"]) == analysis_e2.KS
    assert tuple(e2["models"]) == runner_e2.MODELS and e2["family_sizes"] == analysis_e2.FAMILY_SIZES
    from beammgmt.v2.pipeline.siteagnostic import A_CODEBOOK
    assert e2["calibration_slope_a"] == A_CODEBOOK
    e2b = CFG["e2b"]
    assert {k: tuple(v) for k, v in e2b["sites"].items()} == {k: v.scenarios for k, v in sites.SITES_E2B.items()}
    assert set(e2b["flagged"]) == set(sites.E2B_FLAGGED)
    e3 = CFG["e3"]
    assert {a: {k: v for k, v in vars(spec).items() if v} for a, spec in zoo.ARMS.items()} == e3["arms"]
    assert e3["a2_ce_weight"] == zoo.EDB_CE_WEIGHT and e3["angle_frequencies"] == zoo.ANGLE_FREQS
    assert e3["a3"] == {"dropout": zoo.A3_DROPOUT, "weight_decay": zoo.A3_WEIGHT_DECAY}


def test_e4_to_e6_settings_match_the_code():
    e4 = CFG["e4"]
    assert tuple(e4["adaptation_passes_per_scenario"]) == runner_e4.N_GRID
    assert e4["fine_tune"] == {"lr": runner_e4.FT_LR, "steps": runner_e4.FT_STEPS}
    assert e4["scratch"] == {"lr": runner_e4.SCRATCH_LR, "steps": runner_e4.SCRATCH_STEPS}
    assert (e4["min_sites_benefit"], e4["bootstrap_seed"]) == (analysis_e4.MIN_SITES_BENEFIT, analysis_e4.SEED)
    e5 = CFG["e5"]
    assert (e5["horizon_s"], e5["adaptation_passes_per_scenario"], tuple(e5["k"])) == (runner_e5.H, runner_e5.N_ADAPT, runner_e5.KS)
    assert e5["hold_local_neighbours"] == runner_e5.HOLD_N and e5["operating_point_A"] == runner_e5.OP_A
    assert (e5["min_sites"], e5["bootstrap_seed"]) == (runner_e5.MIN_SITES, runner_e5.SEED)
    assert runner_e5.E5Config(out_dir=Path("."), e4_dir=Path("."), e2b_dir=Path(".")).ft_steps == e4["fine_tune"]["steps"]
    e6 = CFG["e6"]
    m0 = runner_e6.make_monitor("M0")
    assert {k: getattr(m0.cfg, k) for k in ("reference_size", "window", "n_bins", "check_every")} == {  # type: ignore[union-attr]
        k: v for k, v in e6["m0"].items() if k != "flag_streams"}
    assert tuple(e6["m0"]["flag_streams"]) == m0.cfg.flag_streams  # type: ignore[union-attr]
    c = LossMonitorConfig()
    assert e6["m1"] == {"window": c.window, "on_db": c.on_db, "off_db": c.off_db}
    assert e6["rule"] == {"min_sites_rescued": runner_e6.MIN_B, "max_healthy_overhead_increase": runner_e6.MAX_OVERHEAD_PP,
                          "min_sites_overhead_ok": runner_e6.MIN_OVERHEAD_SITES}
    assert e6["bootstrap_seed"] == runner_e6.SEED


def test_e6b_settings_match_the_code():
    e6b = CFG["e6b"]
    assert e6b["rule"] == {"min_sites_rescued": runner_e6.MIN_F} and e6b["bootstrap_seed"] == runner_e6.SEED_B
    assert e6b["monitor"] == "m1" and isinstance(runner_e6.make_monitor("M1"), LossMonitor)

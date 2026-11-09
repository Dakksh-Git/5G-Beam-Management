"""ONNX export (parity, INT8), model-input builder and the FastAPI service, on an untrained tiny-budget model."""

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from beammgmt.v2.deploy import export as ex
from beammgmt.v2.deploy.inputs import build_model_inputs, gps_dim
from beammgmt.v2.deploy.monitor import DriftMonitor, MonitorConfig
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.runtime import OnnxScorer, TorchScorer
from beammgmt.v2.deploy.service import create_app
from beammgmt.v2.models.zoo import MODEL_MODALITIES, build_model

L = 8
D = gps_dim()


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    root = tmp_path_factory.mktemp("onnx")
    for name in ("tf_gps", "tf_beam_gps"):
        model = build_model(name, 64, L, D, seed=0).eval()
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():  # the 3 cloned encoder layers start identical (ONNX would dedupe them): make weights distinct
            for prm in model.parameters():
                prm.add_(0.02 * torch.randn(prm.shape, generator=g))
        p = root / f"{name}.onnx"
        ex.export_onnx(model, MODEL_MODALITIES[name], p, L, D)
        q = root / f"{name}.int8.onnx"
        ex.quantize_int8(p, q)
        out[name] = {"model": model, "fp32": p, "int8": q, "mods": MODEL_MODALITIES[name]}
    return out


def windows(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 64, (n, L)), rng.normal(0, 1, (n, L, D)).astype(np.float32)


@pytest.mark.parametrize("name", ["tf_gps", "tf_beam_gps"])
def test_onnx_matches_torch_and_batch_is_dynamic(exported, name):
    e = exported[name]
    beam, gps = windows()
    rep = ex.verify_onnx(e["model"], e["mods"], e["fp32"], beam, gps)
    assert rep["max_abs_diff"] < 1e-4
    sc = OnnxScorer(e["fp32"])
    full = sc.batch(beam, gps)
    assert full.shape == (40, 64)
    np.testing.assert_allclose(sc.batch(beam[:1], gps[:1])[0], full[0], atol=1e-4)  # batch 1 == row of batch 40
    np.testing.assert_allclose(sc(beam[3], gps[3]), full[3], atol=1e-4)


@pytest.mark.parametrize("name", ["tf_gps", "tf_beam_gps"])
def test_int8_is_smaller_and_close(exported, name):
    e = exported[name]
    assert Path(e["int8"]).stat().st_size < 0.7 * Path(e["fp32"]).stat().st_size
    beam, gps = windows()
    cmp = ex.compare_logits(OnnxScorer(e["fp32"]).batch(beam, gps), OnnxScorer(e["int8"]).batch(beam, gps))
    assert cmp["mean_abs_diff"] < 0.2 and 0.0 <= cmp["top1_agree"] <= 1.0 and cmp["top8_set_agree"] > 0.3


def test_compare_logits_golden():
    a = np.array([[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0]])
    same = ex.compare_logits(a, a, ks=(1, 2))
    assert same["max_abs_diff"] == 0 and same["top1_agree"] == 1 and same["top2_set_agree"] == 1
    swapped = np.array([[2.0, 3.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0]])
    c = ex.compare_logits(a, swapped, ks=(1, 2))
    assert c["top1_agree"] == 0.5 and c["top1_in_top2"] == 1.0 and c["top2_set_agree"] == 1.0


def test_flops_params_and_latency(exported):
    e = exported["tf_beam_gps"]
    assert ex.param_count(e["model"]) > 100_000
    f_both = ex.flops_per_inference(e["model"], e["mods"], L, D)
    f_gps = ex.flops_per_inference(exported["tf_gps"]["model"], exported["tf_gps"]["mods"], L, D)
    assert f_both > f_gps > 1e6  # twice the tokens, about twice the FLOPs
    beam, gps = windows()
    lat = ex.measure_latency(e["int8"], beam, gps, batch=4, threads=1, n_iter=10, warmup=2)
    assert 0 < lat.p50_ms <= lat.p95_ms <= lat.p99_ms and lat.n == 10


def test_build_model_inputs_padding_and_shapes():
    beam, gps = build_model_inputs([5, 6], [[3, 20], [4, 20]], [True, True], L)
    assert beam.shape == (L,) and gps.shape == (L, D)
    assert beam[:6].tolist() == [5] * 6 and beam[6:].tolist() == [5, 6]  # early steps repeat the first real beam
    assert not gps[:6].any() and gps[6:, -1].tolist() == [1.0, 1.0]  # pad rows are zero with validity flag 0
    assert gps[7, -3] == pytest.approx(1.0) and gps[6, -3] == 0.0  # displacement of the newest step: 1 m east
    b2, g2 = build_model_inputs(list(range(12)), [[i, 0] for i in range(12)], [True] * 12, L)
    assert b2.tolist() == list(range(4, 12)) and g2.shape == (L, D)


def test_build_model_inputs_invalid_fix_is_zeroed():
    _, g = build_model_inputs([1, 2, 3], [[1, 2], [np.nan, np.nan], [3, 4]], [True, False, True], L)
    assert not g[L - 2, :-1].any() and g[L - 2, -1] == 0.0 and g[L - 1, -1] == 1.0


GOOD = {"beams": [10, 11, 11], "positions": [[3.0, 20.0], [3.4, 20.0], [3.9, 20.0]],
        "gps_valid": [True, True, True], "gps_age_s": 0.05}


def client(exported, name: str = "tf_gps", variant: str = "fp32", **kw) -> TestClient:
    pol = PolicyConfig(min_conf=0.0, **kw)
    return TestClient(create_app(exported[name][variant], pol, seq_len=L, model_name=name))


def test_health(exported):
    h = client(exported).get("/health").json()
    assert h["status"] == "ok" and h["inputs"] == ["gps"] and h["num_beams"] == 64 and h["model"] == "tf_gps"
    assert client(exported, "tf_beam_gps").get("/health").json()["inputs"] == ["beam", "gps"]


@pytest.mark.parametrize("name,variant", [("tf_gps", "fp32"), ("tf_beam_gps", "int8")])
def test_predict_valid_window(exported, name, variant):
    c = client(exported, name, variant, mass=0.5, k_max=12)
    r = c.post("/predict", json=GOOD)
    assert r.status_code == 200
    j = r.json()
    assert not j["fallback"] and j["reason"] == "" and 1 <= j["k"] <= 12 and len(j["beams"]) == j["k"]
    assert len(set(j["beams"])) == j["k"] and all(0 <= b < 64 for b in j["beams"]) and 0 < j["confidence"] <= 1
    # same answer as scoring the window directly
    b, g = build_model_inputs(GOOD["beams"], GOOD["positions"], GOOD["gps_valid"], L)
    top = np.argsort(-OnnxScorer(exported[name][variant])(b, g), kind="stable")[: j["k"]]
    assert j["beams"] == top.tolist()


def test_boresight_rotation_puts_east_north_into_the_model_frame(exported):
    """The E5 models take positions rotated to the scenario's calibrated boresight. With ``boresight_deg`` the
    service rotates east/north itself: its answer must equal scoring the rotated window directly, and differ from
    scoring raw east/north (the silent frame mismatch this contract prevents)."""
    from beammgmt.v2.pipeline.siteagnostic import rotate_positions
    pol = PolicyConfig(min_conf=0.0, mass=0.5, k_max=12)
    bore = 153.0
    c = TestClient(create_app(exported["tf_beam_gps"]["fp32"], pol, seq_len=L, boresight_deg=bore))
    j = c.post("/predict", json=GOOD).json()
    assert not j["fallback"]
    rot = rotate_positions(np.asarray(GOOD["positions"], float), np.asarray(GOOD["gps_valid"], bool), np.radians(bore))
    scorer = OnnxScorer(exported["tf_beam_gps"]["fp32"])
    s_rot = scorer(*build_model_inputs(GOOD["beams"], rot.tolist(), GOOD["gps_valid"], L))
    s_raw = scorer(*build_model_inputs(GOOD["beams"], GOOD["positions"], GOOD["gps_valid"], L))
    assert j["beams"] == np.argsort(-s_rot, kind="stable")[: j["k"]].tolist()
    assert not np.allclose(s_rot, s_raw)
    assert "153.00" in c.get("/health").json()["positions"]


@pytest.mark.parametrize("body", [
    None, {}, [], "garbage", 7, {"beams": "abc"}, {"beams": []}, {"beams": [99], "positions": [[0, 0]], "gps_valid": [True]},
    {**GOOD, "gps_valid": [True, True, False]}, {**GOOD, "gps_age_s": 30.0}, {**GOOD, "gps_age_s": None},
    {**GOOD, "positions": [[3.0, 20.0], [None, None], [3.9, 20.0]]}, {**GOOD, "positions": [[1, 2]]},
    {**GOOD, "beams": [10.5, 11, 11]}, {**GOOD, "gps_valid": [False] * 3}, {"beams": [1] * 30},
])
def test_predict_invalid_input_is_always_a_full_sweep(exported, body):
    r = client(exported).post("/predict", json=body)
    assert r.status_code == 200
    j = r.json()
    assert j["fallback"] and j["k"] == 64 and sorted(j["beams"]) == list(range(64)) and j["reason"]


def test_predict_low_confidence_falls_back(exported):
    pol = PolicyConfig(min_conf=0.999)
    c = TestClient(create_app(exported["tf_gps"]["fp32"], pol, seq_len=L))
    j = c.post("/predict", json=GOOD).json()
    assert j["fallback"] and j["reason"] == "low_confidence" and j["k"] == 64 and j["confidence"] is not None


def test_beam_only_policy_ignores_gps(exported):
    # a beam-history-only model needs no GPS fields; the tf_beam_gps export is used with requires_gps=False
    # only via a policy flag, so this test builds a real beam-only export
    model = build_model("tf_beam", 64, L, D, seed=0).eval()
    p = Path(exported["tf_gps"]["fp32"]).parent / "tf_beam.onnx"
    ex.export_onnx(model, MODEL_MODALITIES["tf_beam"], p, L, D)
    c = TestClient(create_app(p, PolicyConfig(min_conf=0.0, requires_gps=False), seq_len=L))
    j = c.post("/predict", json={"beams": [4, 5, 5]}).json()
    assert not j["fallback"] and j["k"] >= 1
    assert TorchScorer(model, MODEL_MODALITIES["tf_beam"]).batch(*windows(2)).shape == (2, 64)


def test_metrics_count_requests_fallbacks_and_latency(exported):
    c = client(exported, mass=0.5)
    for _ in range(3):
        c.post("/predict", json=GOOD)
    c.post("/predict", json={"beams": []})
    m = c.get("/metrics").json()
    assert m["requests"] == 4 and m["fallbacks"] == 1 and m["fallback_reasons"] == {"no_history": 1}
    assert m["fallback_rate"] == pytest.approx(0.25)
    lat = m["latency_ms"]
    assert lat["count"] == 4 and lat["cumulative"][-1] == 4 and len(lat["cumulative"]) == len(lat["buckets_le"])
    assert sum(m["k_histogram"].values()) == 4 and "64" in m["k_histogram"]
    assert m["drift"] == {"enabled": False, "drifting": False}  # no monitor unless one is passed (E6)
    fb = c.post("/feedback", json={"top1": 3, "swept": {"3": 1e-4, "4": 1.0}}).json()
    assert fb["accepted"] and fb["monitor"] == "off" and not c.post("/predict", json=GOOD).json()["reason"] == "drift"


def test_feedback_updates_monitor_and_drift_forces_full_sweep(exported):
    mon = DriftMonitor(MonitorConfig(reference_size=10, window=10, check_every=1, flag_streams=("loss_db",)))
    mon.set_reference({"loss_db": np.zeros(40)})
    c = TestClient(create_app(exported["tf_gps"]["fp32"], PolicyConfig(min_conf=0.0), mon, seq_len=L))
    assert not c.post("/predict", json=GOOD).json()["fallback"]
    bad = c.post("/feedback", json={"top1": 3, "swept": {"3": 1.0, "4": 1e-6}}).json()
    assert bad["accepted"] and bad["loss_db"] == 0.0
    for _ in range(12):  # the predicted top-1 keeps being 40 dB below the best swept beam
        c.post("/feedback", json={"top1": 3, "swept": {"3": 1e-4, "4": 1.0}})
    j = c.post("/predict", json=GOOD).json()
    assert j["fallback"] and j["reason"] == "drift" and j["k"] == 64
    m = c.get("/metrics").json()
    assert m["drift"]["drifting"] and m["fallback_reasons"]["drift"] == 1
    assert c.post("/feedback", json={"top1": 9, "swept": {"3": 1.0}}).json()["accepted"] is False

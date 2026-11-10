"""Per-UE sessions and model life-cycle management (deploy.session, deploy.lcm, the /ue API of the service)."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_deploy_replay import CFG, T, extrapolating_scorer, synthetic_drive
from test_deploy_service import exported  # noqa: F401  (module-scoped ONNX fixture)
from test_deploy_tracking import C1, GEO

from beammgmt.v2.deploy import lcm
from beammgmt.v2.deploy.inputs import gps_dim
from beammgmt.v2.deploy.policy import PolicyConfig
from beammgmt.v2.deploy.replay import Drive, ReplayConfig, drive_seed, observe, replay_drive
from beammgmt.v2.deploy.service import SessionSetup, create_app
from beammgmt.v2.deploy.session import UESession, make_strategy
from beammgmt.v2.eval.metrics import sanitize_powers, valid_frames


def run_session(drive: Drive, level: str, cfg: ReplayConfig, **kw) -> list[int]:
    """Drive a session frame by frame with what a UE would report (observed powers of the swept beams)."""
    s = UESession("ue", make_strategy(level, **kw), ReplayConfig(seq_len=cfg.seq_len, num_beams=cfg.num_beams))
    p = sanitize_powers(drive.powers)
    ok = valid_frames(drive.powers)
    err = None if cfg.meas_sigma_db == 0 else drive_seed(cfg, drive.name).normal(0.0, cfg.meas_sigma_db, (len(drive), 64))
    for j in range(len(drive)):
        dec = s.decide(float(drive.t_s[j]))
        sw = None
        if ok[j]:
            obs = observe(p[j, dec.beams], None if err is None else err[j, dec.beams], cfg)
            sw = {int(b): float(v) for b, v in zip(dec.beams, obs, strict=True)}
        s.report(drive.pos[j].tolist(), bool(drive.gps_valid[j]), sw)
    return s.served[: len(drive)].tolist()


@pytest.mark.parametrize("cfg", [CFG, C1], ids=["C0", "C1"])
@pytest.mark.parametrize("level", ["hybu", "model", "tracker", "hold"])
def test_session_reproduces_the_replay_exactly(level, cfg) -> None:
    drive = synthetic_drive(speed=0.7)
    drive.powers[17] = np.nan  # one unmeasurable frame
    drive.gps_valid[30:33] = False  # a GPS gap
    kw = {"scorer": extrapolating_scorer, "geometry": GEO, "alpha": 0.3}
    r = replay_drive(drive, make_strategy(level, **kw), cfg)
    served = run_session(drive, level, cfg, **kw)
    assert [served[j] for j in r.eval_frames] == r.eval_served


def test_session_protocol_errors_and_unreported_frames() -> None:
    s = UESession("ue", make_strategy("hold"), ReplayConfig())
    with pytest.raises(ValueError):
        s.report([0.0, 1.0], True, {1: 1.0})  # nothing pending
    d = s.decide(0.0)
    assert d.fallback and d.reason == "no_history"
    with pytest.raises(ValueError):
        s.report([0.0, 1.0], True, {0: 1.0})  # powers missing for the other swept beams
    s.decide(0.1)  # never reported: frame 0 counts as unmeasurable, frame 1 is pending
    with pytest.raises(ValueError):
        s.decide(0.05)  # time went backwards
    assert s.n == 2


def test_ladder_and_applicability(tmp_path: Path) -> None:
    m = tmp_path / "m.onnx"
    m.write_bytes(b"model")
    meta = {"arch": "tf_beam_gps", "inputs": ["beam", "gps"], "seq_len": 8, "gps_dim": gps_dim(), "num_beams": 64,
            "horizon_s": 0.1, "site": "S34",
            "scenarios": {"S34": {"theta_deg": 141.0, "a": 45.3, "b": 21.7, "boresight_deg": 153.5, "tracker_alpha": 0.1}}}
    lcm.write(m, meta)
    sc = lcm.load(m)
    ok = lcm.check(sc, m, ["beam", "gps"], "S34", 64, 8, gps_dim())
    assert ok.ok and not ok.reasons
    bad = lcm.check(sc, m, ["beam"], "S9", 32, 8, gps_dim())
    assert not bad.ok and len(bad.reasons) == 3  # codebook, inputs, scenario outside the site
    m.write_bytes(b"tampered")
    assert any("hash" in r for r in lcm.check(sc, m, ["beam", "gps"], "S34", 64, 8, gps_dim()).reasons)
    assert lcm.check(None, m, [], "S34", 64, 8, 1).reasons == ["no sidecar"]
    g = lcm.geometry_for(sc["scenarios"]["S34"])
    assert g is not None and abs(g[1] - 0.1) < 1e-12
    assert lcm.geometry_for({"theta_deg": 1.0}) is None
    assert lcm.select_level(True, True) == "hybu"
    assert lcm.select_level(True, False) == "model"
    assert lcm.select_level(False, True) == "tracker"
    assert lcm.select_level(False, False) == "hold"
    assert lcm.select_level(True, True, "tracker") == "tracker"


def test_service_ue_api_matches_the_session(exported) -> None:  # noqa: F811
    e = exported["tf_beam_gps"]
    setup = SessionSetup("hybu", 3, GEO, 0.3, {"managed": True, "model_id": "x"})
    app = create_app(e["int8"], PolicyConfig(requires_gps=True), session=setup, cors_origins=["http://127.0.0.1:8791"])
    c = TestClient(app)
    h = c.get("/health").json()
    assert h["session_policy"]["level"] == "hybu" and h["lcm"]["model_id"] == "x"
    drive = synthetic_drive(speed=0.4)
    ref = UESession("ref", make_strategy("hybu", 3, app.state.service.scorer, GEO, 0.3), ReplayConfig())
    p = sanitize_powers(drive.powers)
    n_trk = 0
    for j in range(25):
        r = c.post("/ue/car1/decide", json={"t_s": float(drive.t_s[j])}).json()
        d = ref.decide(float(drive.t_s[j]))
        assert r["beams"] == d.beams.tolist() and r["frame"] == j
        trk = ref.strategy.last_tracker  # the union's head: the tracker's beam, reported for display
        assert r["tracker_beam"] == trk and (trk is None or (not r["fallback"] and r["beams"][0] == trk))
        n_trk += trk is not None
        sw = {str(b): float(p[j, b]) for b in r["beams"]}
        out = c.post("/ue/car1/report", json={"position": drive.pos[j].tolist(), "gps_valid": True, "swept": sw}).json()
        assert out["served"] == ref.report(drive.pos[j].tolist(), True, {int(k): v for k, v in sw.items()})["served"]
    assert c.post("/ue/car1/report", json={"gps_valid": False}).status_code == 409  # nothing pending
    assert n_trk >= 20  # after the first full sweep the tracker contributes a beam on (almost) every frame
    assert c.post("/ue/car1/decide", json={"t_s": 0.0}).status_code == 422  # time went backwards
    assert c.delete("/ue/car1").json()["dropped"]
    pre = c.options("/ue/car2/decide", headers={"Origin": "http://127.0.0.1:8791", "Access-Control-Request-Method": "POST"})
    assert pre.headers.get("access-control-allow-origin") == "http://127.0.0.1:8791"
    assert json.loads(json.dumps(c.get("/metrics").json()))["requests"] >= 25
    assert T > 25

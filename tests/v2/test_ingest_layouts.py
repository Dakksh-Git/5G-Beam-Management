"""New CSV layouts (S1-S8, S35): synthetic-parsing tests, S4 beam derivation, and golden bit-identity of the
five scenarios that existed before the ingest (S9, S31-S34) against hashes taken from the unchanged loader."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from golden_hashes import GOLDEN_PATH, table_hashes

from beammgmt.v2.data.registry import load_registry
from beammgmt.v2.data.table import load_scenario, parse_timestamp, parse_timestamp_seconds, spread_subseconds

EXISTING = ["S9", "S31", "S32", "S33", "S34"]
MANIFEST = Path(__file__).resolve().parents[2] / "docs" / "v2" / "data_manifest.json"


@pytest.mark.parametrize("sid", EXISTING)
def test_existing_scenarios_load_bit_identically(sid):
    spec = load_registry()[sid]
    if not spec.available():
        pytest.skip(f"{sid} raw data not found under BEAMMGMT_DATA_ROOT")
    gold = json.loads(GOLDEN_PATH.read_text())[sid]
    t = load_scenario(sid, use_cache=False)
    got = table_hashes(t)
    assert got == gold["arrays"], [k for k in got if got[k] != gold["arrays"][k]]
    m = t.meta[sid]
    for k, v in gold["meta"].items():
        assert m[k] == v, k
    man = json.loads(MANIFEST.read_text())["scenarios"][sid]
    assert (m["csv_sha256"], m["powers_sha256"], len(t)) == (man["csv_sha256"], man["powers_sha256"], man["frames"])
    assert len(np.unique(t.pass_uid)) == man["passes"]


def test_existing_registry_site_ids_unchanged():
    reg = load_registry()
    assert {s: reg[s].site for s in EXISTING} == {
        "S9": "tempe_mcallister_s8s9", "S31": "tempe_s31", "S32": "tempe_s32_s33", "S33": "tempe_s32_s33", "S34": "tempe_s34"}
    assert all(reg[s].layout == "csv_v1" and reg[s].beam_base == 1 and reg[s].timestamp_resolution == "fraction" for s in EXISTING)


def test_timestamp_variants():
    assert parse_timestamp("['00-42-15-0']") == pytest.approx(42 * 60 + 15.0)
    assert parse_timestamp("['00-42-15-125']") == pytest.approx(42 * 60 + 15.125)
    assert parse_timestamp("17:04:11-700000") == pytest.approx(17 * 3600 + 4 * 60 + 11.7)
    assert np.isnan(parse_timestamp("['20-20-21']"))  # S6: no fraction -> needs the seconds path
    assert parse_timestamp_seconds("['20-20-21']") == 20 * 3600 + 20 * 60 + 21


def test_spread_subseconds_within_pass_only():
    tod = np.array([5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0])
    seq = np.array([1, 1, 2, 2, 2, 2, 2])
    out = spread_subseconds(tod, seq)
    assert np.allclose(out[:4], [5.0, 5.5, 5.0, 5.5])
    assert np.allclose(out[4:], [6.0, 6.0 + 1 / 3, 6.0 + 2 / 3])


def _write_scenario(root: Path, name: str, layout: str, n: int = 12, drop_beam: bool = False, seconds_only: bool = False,
                    beam_base: int = 1) -> Path:
    d = root / name
    (d / "unit1").mkdir(parents=True)
    (d / "unit2").mkdir()
    rng = np.random.default_rng(0)
    bs = np.array([33.4, -111.9])
    np.savetxt(d / "unit1" / "bs.txt", bs)
    rows = []
    for i in range(n):
        p = rng.random(64) + 0.01
        p[(i * 5) % 64] += 5.0  # unique argmax
        np.savetxt(d / "unit1" / f"p{i}.txt", p)
        np.savetxt(d / "unit2" / f"g{i}.txt", bs + [0.0002 * (i + 1), 0.0003])
        seq = 1 if i < n // 2 else 2
        if layout == "csv_s35":
            ts = f"17:04:{11 + i // 10:02d}-{(i % 10) * 100000:06d}"
            rows.append([i + 1, seq, ts, "./unit1/bs.txt", f"./unit1/p{i}.txt", f"./unit2/g{i}.txt", (i * 5) % 64 + beam_base])
        else:
            ts = f"['00-42-{15 + i // 10:02d}']" if seconds_only else f"['00-42-{15 + i // 10:02d}-{(i % 10) * 100}']"
            r = [i + 1, f"./unit1/p{i}.txt", "./unit1/bs.txt", f"./unit2/g{i}.txt", seq, ts]
            if not drop_beam:
                r.append((i * 5) % 64 + beam_base)
            rows.append(r)
    if layout == "csv_s35":
        head = "abs_idx,seq_index,timestamp,unit1_gps,unit1_pwr,unit2_gps,best_beam"
    else:
        head = "index,unit1_pwr_60ghz,unit1_loc,unit2_loc,seq_index,time_stamp[UTC]" + ("" if drop_beam else ",unit1_beam_index")
    (d / f"{name}.csv").write_text(head + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return d


def _registry(tmp_path: Path, monkeypatch, **entries) -> Path:
    monkeypatch.setenv("BEAMMGMT_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("BEAMMGMT_CACHE_ROOT", str(tmp_path / "cache"))
    reg = {"scenarios": {sid: {"number": int(sid[1:]), "path": f"{sid}d", "csv": f"{sid}d.csv", "testbed": 1, "site": f"site_{sid}",
                                "site_assumed": False, "nominal_hz": 10, **cfg} for sid, cfg in entries.items()}}
    p = tmp_path / "reg.yaml"
    p.write_text(yaml.safe_dump(reg))
    return p


def test_s35_layout_parses(tmp_path, monkeypatch):
    _write_scenario(tmp_path, "S35d", "csv_s35")
    reg = _registry(tmp_path, monkeypatch, S35={"layout": "csv_s35", "beam_base": 1})
    t = load_scenario("S35", reg)
    assert len(t) == 12 and set(t.seq_index) == {1, 2} and t.pass_uid[0] == 35_000_001
    assert t.meta["S35"]["anomalies"]["n_published_beam_relabelled"] == 0 and t.meta["S35"]["published_beam_available"]
    assert np.allclose(np.diff(t.t_s)[:5], 0.1)
    assert np.array_equal(t.beam, (np.arange(12) * 5) % 64)


def test_s35_zero_based_beam_column(tmp_path, monkeypatch):
    _write_scenario(tmp_path, "S35d", "csv_s35", beam_base=0)
    reg = _registry(tmp_path, monkeypatch, S35={"layout": "csv_s35", "beam_base": 0})
    assert load_scenario("S35", reg).meta["S35"]["anomalies"]["n_published_beam_relabelled"] == 0
    reg2 = _registry(tmp_path, monkeypatch, S35={"layout": "csv_s35", "beam_base": 1})
    assert load_scenario("S35", reg2, use_cache=False).meta["S35"]["anomalies"]["n_published_beam_relabelled"] == 12


def test_s4_no_beam_column_derives_beam_from_power(tmp_path, monkeypatch):
    _write_scenario(tmp_path, "S4d", "csv_v1", drop_beam=True)
    reg = _registry(tmp_path, monkeypatch, S4={})
    t = load_scenario("S4", reg)
    assert np.array_equal(t.beam, (np.arange(12) * 5) % 64)
    assert t.meta["S4"]["published_beam_available"] is False and t.meta["S4"]["anomalies"]["n_published_beam_relabelled"] is None


def test_seconds_only_timestamps_are_spread(tmp_path, monkeypatch):
    _write_scenario(tmp_path, "S6d", "csv_v1", seconds_only=True)
    reg = _registry(tmp_path, monkeypatch, S6={"timestamp_resolution": "seconds"})
    t = load_scenario("S6", reg)
    same = t.pass_uid[1:] == t.pass_uid[:-1]
    dt = np.diff(t.t_s)[same]
    assert (dt > 0).all() and t.meta["S6"]["timestamp_resolution"] == "seconds"
    assert t.meta["S6"]["median_dt_s"] == pytest.approx(1 / 6 + 0.0417, abs=0.01)  # 6 frames in the first second, then 4+2


def test_ue_loc_column_override(tmp_path, monkeypatch):
    _write_scenario(tmp_path, "S8d", "csv_v1")
    reg = _registry(tmp_path, monkeypatch, S8={"ue_loc_column": "unit2_loc"})
    assert load_scenario("S8", reg).meta["S8"]["ue_loc_column"] == "unit2_loc"

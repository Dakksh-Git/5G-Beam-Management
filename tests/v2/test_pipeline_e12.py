"""E12 grouped hold-out folds (docs/v2/experiments/E12_spatial_session.md section 3) on synthetic sites (CPU)."""

import numpy as np
import pytest

from beammgmt.v2.data.table import FrameTable, pool
from beammgmt.v2.pipeline import runner_e12 as R
from beammgmt.v2.pipeline.features import make_windows
from beammgmt.v2.pipeline.folds_e2 import make_loso_folds
from beammgmt.v2.pipeline.siteagnostic import build_site_features

from test_pipeline_e2 import SITE_THETA, synthetic_site


@pytest.fixture
def sites(make_table) -> dict[str, FrameTable]:
    return {s: synthetic_site(make_table, 1_000_000 * (i + 1), th, i) for i, (s, th) in enumerate(SITE_THETA.items())}


def test_group_folds_exclude_the_whole_group_and_equal_loso_for_singletons(sites, monkeypatch) -> None:
    monkeypatch.setattr(R, "GROUPS", {"g": ("A", "B")})
    pooled = pool(list(sites.values()))
    site_of_frame = np.repeat(np.array(list(sites)), [len(t) for t in sites.values()])
    sf = build_site_features(pooled, site_of_frame)
    ws = make_windows(pooled, 0.5)
    sw = site_of_frame[ws.t_idx]
    held = list(sites)
    folds = R.make_group_folds(ws, sw, held, sf.cal_passes)
    R.check_group_folds(ws, sw, folds, held, sf.cal_passes)
    for fd, s in zip(folds[:2], held[:2], strict=True):  # A and B: trained on C only
        assert set(sw[fd.train].tolist()) == {"C"} and set(sw[fd.select].tolist()) == {"C"}
    loso = make_loso_folds(ws, sw, held, sf.cal_passes)
    for a, b in zip(folds, loso, strict=True):
        assert np.array_equal(a.test, b.test)
    assert np.array_equal(folds[2].train, loso[2].train)  # C is a singleton: plain LOSO
    bad = R.make_group_folds(ws, sw, held, sf.cal_passes)
    bad[0].train = np.concatenate([bad[0].train, np.flatnonzero(sw == "B")[:1]])
    with pytest.raises(AssertionError):
        R.check_group_folds(ws, sw, bad, held, sf.cal_passes)


def test_groups_follow_the_200m_rule() -> None:
    assert R.group_of("tempe_s5") == ("tempe_s31", "tempe_s5", "tempe_mcallister_s8s9")
    assert R.group_of("S34") == ("S32+S33", "S34")
    assert R.group_of("tempe_s3_s4") == ("tempe_s3_s4",)

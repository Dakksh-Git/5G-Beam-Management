import numpy as np
import pytest

from beammgmt.v2.data.table import FrameTable


def _table(passes, site_of=None, period=0.1, num_beams=4):
    """passes: {pass_uid: list of times (s)}; site_of: {pass_uid: site}. Frames contiguous per pass."""
    uid, t, site = [], [], []
    for p, times in passes.items():
        uid += [p] * len(times)
        t += list(times)
        site += [(site_of or {}).get(p, "siteX")] * len(times)
    n = len(t)
    z = np.zeros(n)
    return FrameTable(
        scenario=np.array(["SYN"] * n), site=np.array(site), row=np.arange(n), t_s=np.array(t, dtype=float),
        seq_index=np.array(uid) % 1_000_000, pass_uid=np.array(uid, dtype=np.int64),
        powers=np.ones((n, num_beams), np.float32), beam=np.zeros(n, np.int64), snr_db=z.astype(np.float32),
        link=np.ones(n, bool), pos_en=np.zeros((n, 2)), pos_causal=np.zeros((n, 2)), gps_valid=np.ones(n, bool),
        gps_interp=np.zeros(n, bool), speed_mps=z, speed_reported_mps=z, heading_deg=z, range_m=z, bearing_rad=z,
        steer_u=z, period_s=np.full(n, period),
    )


@pytest.fixture
def make_table():
    return _table

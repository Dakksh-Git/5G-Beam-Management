import numpy as np

from beammgmt.data.splitting import kfold_indices
from beammgmt.v2.data.windows import build_windows, leave_one_site_out, pass_kfold

A = 1_000_001
B = 1_000_002


def test_horizon_alignment_hand_computed(make_table):
    # pass A times, horizon 0.2 s, tolerance 0.05 s (half of the 0.1 s period)
    #  i0 t=0.00 want 0.20 -> t=0.24 (err .04)           keep, target row 2
    #  i1 t=0.10 want 0.30 -> t=0.30 (err 0)             keep, target row 3
    #  i2 t=0.24 want 0.44 -> nearest 0.30 (err .14)     drop (gap)
    #  i3 t=0.30 want 0.50 -> nearest 0.30/0.90          drop (gap)
    #  i4 t=0.90 want 1.10 -> beyond 1.00+tol            drop (past end)
    #  i5 t=1.00 want 1.20 -> beyond                      drop (past end)
    # pass B times 0, .1, .2 (rows 6..8): i0 want .2 -> row 8; i1, i2 past end; never a frame of pass A
    tab = make_table({A: [0, 0.10, 0.24, 0.30, 0.90, 1.00], B: [0, 0.10, 0.20]})
    ws = build_windows(tab, 0.2)
    assert ws.t_idx.tolist() == [0, 1, 6]
    assert ws.target_idx.tolist() == [2, 3, 8]
    assert ws.stats["candidates"] == 9 and ws.stats["kept"] == 3 and ws.stats["dropped"] == 6
    assert ws.stats["dropped_gap"] == 2 and ws.stats["dropped_past_pass_end"] == 4
    assert (tab.pass_uid[ws.t_idx] == tab.pass_uid[ws.target_idx]).all()


def test_nearest_not_next_and_target_after_current(make_table):
    tab = make_table({A: [0, 0.04, 0.10, 0.16]})
    ws = build_windows(tab, 0.1)
    # i0 want .10 -> row 2 (not row 1); i1 want .14 -> .16 (err .02) row 3; i2 want .20 -> .16 (err .04) row 3; i3 dropped
    assert ws.t_idx.tolist() == [0, 1, 2] and ws.target_idx.tolist() == [2, 3, 3]


def test_window_is_causal_in_pass_and_up_to_one_second(make_table):
    tab = make_table({A: [0, 0.1, 0.2, 0.3, 0.4, 1.3, 1.4], B: [0, 0.1, 0.2]})
    ws = build_windows(tab, 0.1, window_s=0.25, min_frames=1)
    k = ws.t_idx.tolist().index(3)  # t=0.3: frames with t >= 0.05 -> rows 1..3
    assert ws.window_frames(k).tolist() == [1, 2, 3]
    kb = ws.t_idx.tolist().index(7)  # first frame of B: window is itself only, not the end of A
    assert ws.window_frames(kb).tolist() == [7]
    assert (tab.t_s[ws.t_idx] - tab.t_s[ws.win_start] <= 0.25 + 1e-9).all()
    ws8 = build_windows(tab, 0.1, window_s=1.0, min_frames=3)
    assert (ws8.t_idx - ws8.win_start + 1 >= 3).all()
    wsm = build_windows(tab, 0.1, window_s=1.0, max_frames=2)
    assert ((wsm.t_idx - wsm.win_start + 1) <= 2).all()


def test_duplicate_timestamps_do_not_break(make_table):
    tab = make_table({A: [0, 0.1, 0.1, 0.2, 0.3]})
    ws = build_windows(tab, 0.1)
    assert (ws.target_idx > ws.t_idx).all()


def _many_passes(make_table, n_passes=12, sites=None):
    passes = {1_000_000 + p: list(np.arange(20) * 0.1) for p in range(1, n_passes + 1)}
    return make_table(passes, site_of=sites)


def test_pass_folds_never_mix_passes_and_partition(make_table):
    ws = build_windows(_many_passes(make_table), 0.1)
    folds = pass_kfold(ws, 5, seed=3)
    seen = []
    for tr, va in folds:
        assert not set(ws.pass_ids[tr]) & set(ws.pass_ids[va])
        assert len(tr) + len(va) == len(ws)
        seen.append(va)
    allv = np.concatenate(seen)
    assert len(allv) == len(ws) and len(np.unique(allv)) == len(ws)


def test_pass_folds_match_v1_kfold(make_table):
    ws = build_windows(_many_passes(make_table), 0.1)

    class Shim:
        group_ids = ws.pass_ids

    for (tr, va), (tr1, va1) in zip(pass_kfold(ws, 5, seed=7), kfold_indices(Shim, 5, 7)):
        assert np.array_equal(tr, tr1) and np.array_equal(va, va1)


def test_leave_one_site_out_never_leaks(make_table):
    sites = {1_000_000 + p: "a" if p <= 4 else ("b" if p <= 8 else "c") for p in range(1, 13)}
    ws = build_windows(_many_passes(make_table, sites=sites), 0.1)
    out = leave_one_site_out(ws)
    assert set(out) == {"a", "b", "c"}
    for s, (tr, te) in out.items():
        assert set(ws.sites[te]) == {s}
        assert s not in set(ws.sites[tr])
        assert not set(ws.pass_ids[tr]) & set(ws.pass_ids[te])
        assert len(tr) + len(te) == len(ws)

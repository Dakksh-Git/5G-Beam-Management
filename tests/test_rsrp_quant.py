import numpy as np
import torch

from beammgmt.eval.case2 import closed_loop, quantise_inputs, quantise_reports


def test_quantise_reports_rounds_db_and_keeps_zeros():
    p = np.array([[10 ** 0.34, 10 ** 0.26, 0.0]], dtype=np.float32)  # 3.4 dB, 2.6 dB, unmeasured
    q = quantise_reports(p)
    assert np.allclose(10 * np.log10(q[0, :2]), [3.0, 3.0], atol=1e-4) and q[0, 2] == 0


def test_quantise_inputs_diff2_steps_and_floor():
    db = np.array([[10.2, 7.1, 9.4, -40.0]])
    q = quantise_inputs((10 ** (db / 10)).astype(np.float32), np.array([0, 1, 2, 3]), "diff2")
    out = 10 * np.log10(q[0])
    # top 10.2 -> 10; diffs -3.1 -> -4, -0.8 -> -0 (round to even step), -50.2 -> floor -30
    assert np.allclose(out, [10.0, 6.0, 10.0, -20.0], atol=1e-4)


def test_closed_loop_select_changes_choice_not_scoring():
    powers = torch.tensor([[1.0, 1.1, 0.5]])
    select = torch.tensor([[1.0, 1.0, 0.5]])  # tie after rounding: lower index wins
    loss_exact, _, served_exact = closed_loop(None, powers, np.array([0, 1, 2]), 0)
    loss_q, _, served_q = closed_loop(None, powers, np.array([0, 1, 2]), 0, select)
    assert served_exact.item() == 1 and loss_exact.item() == 0
    assert served_q.item() == 0 and abs(loss_q.item() - 10 * np.log10(1.1)) < 1e-5


def test_quantised_tie_goes_to_scheme_preference():
    powers = torch.tensor([[1.0, 1.1, 0.5, 0.2]])
    select = torch.tensor([[1.0, 1.0, 0.5, 0.2]])
    logits = torch.tensor([[0.0, 5.0, 1.0, 2.0]])  # model prefers beam 1 among the tied pair
    loss, _, served = closed_loop(logits, powers, np.array([0, 2]), 1, select)  # measures {0, 2} + top-1 = 1
    assert served.item() == 1 and loss.item() == 0

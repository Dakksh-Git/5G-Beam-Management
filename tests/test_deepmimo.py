import numpy as np

from beammgmt.data.deepmimo import _build_dft_codebook, _optimal_beam_indices


def test_codebook_shape_and_normalization():
    codebook = _build_dft_codebook(num_antennas=32, num_beams=64)
    assert codebook.shape == (64, 32)
    norms = np.linalg.norm(codebook, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-6)


def test_optimal_beam_index_matches_aligned_channel():
    codebook = _build_dft_codebook(num_antennas=16, num_beams=32)
    target_beam = 5

    # channel exactly aligned with one codebook beam should select that beam
    h = codebook[target_beam][None, None, :, None]  # (n_ue=1, n_rx_ant=1, n_bs_ant, taps=1)
    predicted = _optimal_beam_indices(h, codebook)
    assert predicted[0] == target_beam

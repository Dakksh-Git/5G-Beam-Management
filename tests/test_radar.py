import numpy as np

from beammgmt.data.radar import NUM_CHIRPS, NUM_RX, NUM_SAMPLES, range_angle_map, range_velocity_map


def _point_target(range_bin: int, angle_bin_in_64: int, doppler_bin: int) -> np.ndarray:
    """Ideal complex FMCW cube for one moving point reflector (beat frequency, Rx phase ramp, Doppler)."""
    n = np.arange(NUM_SAMPLES)[None, :, None]
    m = np.arange(NUM_RX)[:, None, None]
    c = np.arange(NUM_CHIRPS)[None, None, :]
    spatial = (angle_bin_in_64 - 32) / 64  # cycles per antenna after fftshift
    return np.exp(2j * np.pi * (range_bin * n / NUM_SAMPLES + spatial * m + doppler_bin * c / NUM_CHIRPS)).astype(np.complex64)


def test_range_angle_map_puts_a_point_target_in_its_bin():
    cube = _point_target(range_bin=40, angle_bin_in_64=44, doppler_bin=5)
    ra = range_angle_map(cube)
    assert ra.shape == (NUM_SAMPLES, 64)
    assert np.unravel_index(ra.argmax(), ra.shape) == (40, 44)


def test_clutter_removal_erases_a_static_reflector():
    static = _point_target(range_bin=30, angle_bin_in_64=20, doppler_bin=0)  # no Doppler = constant over chirps
    moving = _point_target(range_bin=60, angle_bin_in_64=50, doppler_bin=7)
    ra = range_angle_map(static + moving)
    assert np.unravel_index(ra.argmax(), ra.shape) == (60, 50)
    assert ra[30, 20] < 1e-3 * ra.max()


def test_range_velocity_map_finds_range_and_doppler():
    rv = range_velocity_map(_point_target(range_bin=25, angle_bin_in_64=32, doppler_bin=9))
    assert rv.shape == (NUM_SAMPLES, NUM_CHIRPS)
    assert np.unravel_index(rv.argmax(), rv.shape) == (25, 64 + 9)  # fftshift moves zero Doppler to bin 64

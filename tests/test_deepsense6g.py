import numpy as np
import pandas as pd
import pytest
import torch

from beammgmt.data.deepsense6g import DeepSense6GBeamDataset, _build_windows, image_feature_path
from beammgmt.data.splitting import split_dataset

NUM_BEAMS = 8


def _write_scenario(root, seq_lengths, rng):
    """Tiny on-disk scenario in DeepSense6G's layout: one text file per sample + a CSV."""
    for sub in ("unit1/mmWave_data", "unit1/GPS_data", "unit2/GPS_data_calibrated"):
        (root / sub).mkdir(parents=True)
    np.savetxt(root / "unit1/GPS_data/gps_location.txt", [33.4, -111.9])

    rows, beams = [], []
    sample = 0
    for seq, length in enumerate(seq_lengths, start=1):
        for _ in range(length):
            power = rng.uniform(0, 0.5, NUM_BEAMS)
            best = int(rng.integers(NUM_BEAMS))
            power[best] = 1.0
            np.savetxt(root / f"unit1/mmWave_data/mmWave_power_{sample}.txt", power)
            np.savetxt(root / f"unit2/GPS_data_calibrated/gps_location_{sample}.txt", [33.4 + sample * 1e-5, -111.9 + sample * 1e-6])
            rows.append(
                {
                    "index": sample + 1,
                    "unit1_rgb": f"./unit1/camera_data/image_{sample}.jpg",
                    "unit1_pwr_60ghz": f"./unit1/mmWave_data/mmWave_power_{sample}.txt",
                    "unit1_loc": "./unit1/GPS_data/gps_location.txt",
                    "unit2_loc_cal": f"./unit2/GPS_data_calibrated/gps_location_{sample}.txt",
                    "unit1_beam_index": best + 1,  # the real CSV is 1-based
                    "seq_index": seq,
                }
            )
            beams.append(best)
            sample += 1
    pd.DataFrame(rows).to_csv(root / "scenario9.csv", index=False)
    return np.array(beams)


@pytest.fixture
def scenario(tmp_path):
    seq_lengths = [12, 5, 9, 20]
    beams = _write_scenario(tmp_path, seq_lengths, np.random.default_rng(0))
    dataset = DeepSense6GBeamDataset(scenario_dir=str(tmp_path), num_beams=NUM_BEAMS, seq_len=4, cache_dir=None)
    return dataset, beams, seq_lengths


def test_build_windows_stay_inside_one_pass():
    seq_index = np.array([1, 1, 1, 1, 2, 2, 3, 3, 3])
    starts = _build_windows(seq_index, 2)
    assert starts.tolist() == [0, 1, 6]  # pass 2 is too short for a window of 3
    for start in starts:
        assert len(set(seq_index[start : start + 3])) == 1


def test_beam_labels_are_zero_based_and_match_power_argmax(scenario):
    dataset, beams, _ = scenario
    np.testing.assert_array_equal(dataset.beams, beams)
    np.testing.assert_array_equal(dataset.beams, dataset.powers.argmax(axis=1))
    assert dataset.beams.min() >= 0 and dataset.beams.max() < NUM_BEAMS


def test_window_count_and_item_shape(scenario):
    dataset, beams, seq_lengths = scenario
    assert len(dataset) == sum(max(0, n - 4) for n in seq_lengths)

    history, target = dataset[0]
    assert history.shape == (4,)
    assert history.dtype == torch.int64
    np.testing.assert_array_equal(history.numpy(), beams[:4])
    assert target.item() == beams[4]


def test_windows_never_cross_passes(scenario):
    dataset, _, _ = scenario
    for start, group in zip(dataset.window_starts, dataset.group_ids):
        assert (dataset.seq_index[start : start + dataset.seq_len + 1] == group).all()


def test_per_sample_modalities_are_aligned(scenario):
    dataset, beams, _ = scenario
    assert dataset.powers.shape == (len(beams), NUM_BEAMS)
    assert dataset.ue_positions.shape == (len(beams), 2)
    assert dataset.bs_position.shape == (2,)
    assert len(dataset.image_paths) == len(beams)


def test_split_keeps_whole_passes_together(scenario):
    dataset, _, _ = scenario
    train_set, val_set = split_dataset(dataset, val_split=0.34, seed=0)
    train_groups = set(dataset.group_ids[train_set.indices])
    val_groups = set(dataset.group_ids[val_set.indices])
    assert train_groups.isdisjoint(val_groups)
    assert len(train_set) + len(val_set) == len(dataset)


def test_mismatched_label_is_rejected(tmp_path):
    _write_scenario(tmp_path, [6], np.random.default_rng(1))
    df = pd.read_csv(tmp_path / "scenario9.csv")
    df.loc[0, "unit1_beam_index"] = df.loc[0, "unit1_beam_index"] % NUM_BEAMS + 1
    df.to_csv(tmp_path / "scenario9.csv", index=False)
    with pytest.raises(ValueError, match="disagrees"):
        DeepSense6GBeamDataset(scenario_dir=str(tmp_path), num_beams=NUM_BEAMS, seq_len=4, cache_dir=None)


def test_scenario31_column_names_and_nan_rows(tmp_path):
    """Scenario 31 layout: `unit1_beam` / `unit2_loc` columns, and NaNs in some power
    vectors whose published label is the first NaN's position (argmax-over-NaN)."""
    beams = _write_scenario(tmp_path, [10], np.random.default_rng(3))
    df = pd.read_csv(tmp_path / "scenario9.csv").rename(
        columns={"unit1_beam_index": "unit1_beam", "unit2_loc_cal": "unit2_loc"}
    )
    power_file = tmp_path / df.loc[2, "unit1_pwr_60ghz"]
    power = np.loadtxt(power_file)
    nan_at = (beams[2] + 1) % NUM_BEAMS
    power[nan_at] = np.nan
    np.savetxt(power_file, power)
    df.loc[2, "unit1_beam"] = nan_at + 1  # what argmax over NaN publishes
    df.to_csv(tmp_path / "scenario31_dev.csv", index=False)

    dataset = DeepSense6GBeamDataset(
        scenario_dir=str(tmp_path), csv_name="scenario31_dev.csv", num_beams=NUM_BEAMS, seq_len=4, cache_dir=None
    )
    assert not np.isnan(dataset.powers).any()
    assert dataset.powers[2, nan_at] == 0.0
    assert np.array_equal(dataset.beams, beams)  # row 2 relabelled to the true strongest beam
    assert dataset.relabelled.tolist() == [2]


def test_horizon_moves_the_target_further_ahead(tmp_path):
    beams = _write_scenario(tmp_path, [12, 5], np.random.default_rng(2))
    dataset = DeepSense6GBeamDataset(
        scenario_dir=str(tmp_path), num_beams=NUM_BEAMS, seq_len=4, horizon=3, cache_dir=None
    )
    assert len(dataset) == 12 - 4 - 2  # the 5-sample pass can't fit 4 history steps + 3 ahead
    history, target = dataset[0]
    np.testing.assert_array_equal(history.numpy(), beams[:4])
    assert target.item() == beams[6]


def test_multimodal_items_are_aligned_with_history_steps(tmp_path):
    beams = _write_scenario(tmp_path, [12], np.random.default_rng(3))
    features = np.arange(12 * 2 * 3, dtype=np.float16).reshape(12, 2, 3)
    np.save(image_feature_path(tmp_path, str(tmp_path), 2), features)

    dataset = DeepSense6GBeamDataset(
        scenario_dir=str(tmp_path),
        num_beams=NUM_BEAMS,
        seq_len=4,
        horizon=2,
        modalities=("beam", "gps", "image"),
        image_width_bins=2,
        cache_dir=str(tmp_path),
    )
    inputs, target = dataset[3]
    np.testing.assert_array_equal(inputs["beam"].numpy(), beams[3:7])
    np.testing.assert_array_equal(inputs["image"].numpy(), features[3:7].astype(np.float32))
    assert inputs["gps"].shape == (4, 2)
    # the fixture's UE moves steadily north: standardised northing must increase step to step
    assert (np.diff(inputs["gps"][:, 1].numpy()) > 0).all()
    assert target.item() == beams[8]


def test_image_modality_without_extracted_features_fails_clearly(tmp_path):
    _write_scenario(tmp_path, [8], np.random.default_rng(4))
    with pytest.raises(FileNotFoundError, match="extract_image_features"):
        DeepSense6GBeamDataset(
            scenario_dir=str(tmp_path),
            num_beams=NUM_BEAMS,
            seq_len=4,
            modalities=("beam", "image"),
            cache_dir=str(tmp_path),
        )

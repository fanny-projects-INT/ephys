from pathlib import Path

import numpy as np
import pytest

from spikepack_trial import compress_alf_spikes, dense_cluster_labels, load_alf_spikes


def test_dense_cluster_labels_preserves_original_ids():
    clusters = np.array([10, 10, 42, 100, 42], dtype=np.int32)

    labels, cluster_ids = dense_cluster_labels(clusters)

    np.testing.assert_array_equal(labels, [0, 0, 1, 2, 1])
    np.testing.assert_array_equal(cluster_ids[labels], clusters)


def test_load_alf_spikes_rejects_unsorted_times(tmp_path: Path):
    np.save(tmp_path / "spikes.times.npy", np.array([0.2, 0.1]))
    np.save(tmp_path / "spikes.clusters.npy", np.array([0, 1]))

    with pytest.raises(ValueError, match="sorted"):
        load_alf_spikes(tmp_path)


def test_compress_alf_spikes_round_trip(tmp_path: Path):
    pytest.importorskip("spikepack")
    alf_folder = tmp_path / "alf" / "probe00"
    alf_folder.mkdir(parents=True)
    times = np.array([0.0, 0.00123, 0.00251, 1.5], dtype=np.float64)
    clusters = np.array([10, 42, 10, 100], dtype=np.int32)
    np.save(alf_folder / "spikes.times.npy", times)
    np.save(alf_folder / "spikes.clusters.npy", clusters)

    output = tmp_path / "spikepack" / "probe00"
    summary = compress_alf_spikes(alf_folder, output, quantization_us=100)

    assert summary["cluster_labels_exact"] is True
    assert summary["max_timing_error_us"] <= 50
    assert (output / "validation.json").is_file()

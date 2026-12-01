from pathlib import Path

import numpy as np
import pytest

from spikepack_worker import compress_alf_spikes, load_alf_spikes, select_good_spikes


def test_load_alf_spikes_rejects_unsorted_times(tmp_path: Path):
    np.save(tmp_path / "spikes.times.npy", np.array([0.2, 0.1]))
    np.save(tmp_path / "spikes.clusters.npy", np.array([0, 1]))

    with pytest.raises(ValueError, match="sorted"):
        load_alf_spikes(tmp_path)


def test_select_good_spikes_includes_non_somatic_good(tmp_path: Path):
    labels_path = tmp_path / "bombcell_labels.csv"
    labels_path.write_text(
        ",bombcell_label\n10,good\n20,mua\n30,non_soma_good\n40,noise\n",
        encoding="utf-8",
    )
    times = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    clusters = np.array([10, 20, 30, 40, 10], dtype=np.int32)

    selected_times, selected_clusters, good_ids = select_good_spikes(
        times, clusters, labels_path
    )

    np.testing.assert_array_equal(selected_times, [0.1, 0.3, 0.5])
    np.testing.assert_array_equal(selected_clusters, [10, 30, 10])
    np.testing.assert_array_equal(good_ids, [10, 30])


def test_compress_alf_spikes_round_trip(tmp_path: Path):
    pytest.importorskip("spikepack")
    pytest.importorskip("zarr", minversion="3")
    alf_folder = tmp_path / "alf" / "probe00"
    alf_folder.mkdir(parents=True)
    times = np.array([0.0, 0.00123, 0.00251, 1.5], dtype=np.float64)
    clusters = np.array([10, 42, 10, 100], dtype=np.int32)
    np.save(alf_folder / "spikes.times.npy", times)
    np.save(alf_folder / "spikes.clusters.npy", clusters)
    bombcell_labels = tmp_path / "bombcell_labels.csv"
    bombcell_labels.write_text(
        ",bombcell_label\n10,good\n42,mua\n100,non_soma_good\n",
        encoding="utf-8",
    )

    output = tmp_path / "spikepack" / "probe00.zarr"
    summary = compress_alf_spikes(
        alf_folder,
        output,
        quantization_us=100,
        chunk_size=2,
        good_only=True,
        bombcell_labels_path=bombcell_labels,
    )

    assert summary["cluster_labels_exact"] is True
    assert summary["container"] == "zarr"
    assert summary["unit_filter"] == "good_only"
    assert summary["n_source_spikes"] == 4
    assert summary["n_spikes"] == 3
    assert summary["n_clusters"] == 2
    assert summary["max_timing_error_us"] <= 50
    assert (output / "validation.json").is_file()

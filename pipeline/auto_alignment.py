"""Compute IBL features, decoders, and official histology auto-alignment."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


XGB_REPO = "int-brain-lab/ea-decoder-channel-xgboost"
TRANSFORMER_REPO = "int-brain-lab/ea-decoder-channel-transformer"


def _find_recording_files(folder: Path) -> tuple[Path, Path]:
    """Find the unique AP/LF pair, preferring compressed SpikeGLX files."""
    def by_stem(band: str) -> dict[str, Path]:
        found = sorted(folder.rglob(f"*.{band}.cbin")) + sorted(folder.rglob(f"*.{band}.bin"))
        result = {}
        for path in found:
            suffix = f".{band}{path.suffix}"
            result.setdefault(path.name[: -len(suffix)], path)
        return result
    ap, lf = by_stem("ap"), by_stem("lf")
    common = sorted(set(ap) & set(lf))
    if len(common) != 1:
        raise ValueError(f"Expected one AP/LF pair in {folder}; found: {common}")
    return ap[common[0]], lf[common[0]]


def compute_features(*, rec_folder: Path, output_folder: Path, name: str,
                     neuropixel_version: int = 1, n_snippets: int = 5,
                     duration_ap: float = 5, duration_lf: float = 25,
                     n_jobs: int = 1, overwrite: bool = False) -> dict:
    """Compute the released ibleatools feature table and XGBoost predictions."""
    import torch
    from ephysatlas import load_pretrained
    from ephysatlas.feature_calculators import SpikeGLXFileFeatureCalculator

    output_folder.mkdir(parents=True, exist_ok=True)
    features_path = output_folder / "channel_features.pqt"
    predictions_path = output_folder / "channel_predictions.pqt"
    if features_path.exists() and predictions_path.exists() and not overwrite:
        return {"status": "skipped", "features_path": str(features_path)}
    ap_file, lf_file = _find_recording_files(rec_folder)
    calculator = SpikeGLXFileFeatureCalculator(
        ap_file=ap_file, lf_file=lf_file, name=name, neuropixel_version=neuropixel_version
    )
    features = calculator.compute_denoised_features(
        n_snippets=n_snippets, duration_ap=duration_ap, duration_lf=duration_lf, n_jobs=n_jobs
    )
    features["outside"] = features["channel_labels"].eq(3)
    model = load_pretrained(XGB_REPO, revision="2026_W42")
    predictions = model.predict(features)
    features.to_parquet(features_path)
    predictions.to_parquet(predictions_path)
    metadata = {
        "status": "completed", "recording_name": name, "n_channels": len(features),
        "n_snippets": n_snippets, "duration_ap_s": duration_ap, "duration_lf_s": duration_lf,
        "n_jobs": n_jobs, "compute_device": "cuda" if torch.cuda.is_available() else "cpu",
        "features_path": str(features_path.resolve()), "predictions_path": str(predictions_path.resolve()),
    }
    _json_write(metadata, output_folder / "auto_alignment_metadata.json")
    return metadata


def _json_write(value: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, default=str)
    os.replace(temporary, path)


def _segments(depth: np.ndarray, labels: np.ndarray) -> list[tuple[float, float, str]]:
    order = np.argsort(depth)
    depth, labels = depth[order], labels[order]
    levels = np.unique(depth)
    chosen = np.array([pd.Series(labels[depth == value]).mode().iloc[0] for value in levels])
    mids = (levels[:-1] + levels[1:]) / 2
    edges = np.r_[levels[0] - 10, mids, levels[-1] + 10]
    starts = np.r_[0, np.flatnonzero(chosen[1:] != chosen[:-1]) + 1]
    ends = np.r_[starts[1:], len(levels)]
    return [(float(edges[a]), float(edges[b]), str(chosen[a])) for a, b in zip(starts, ends)]


def _cosmos_labels(atlas, ids: np.ndarray) -> np.ndarray:
    cosmos = atlas.regions.remap(ids.astype(int), source_map="Allen", target_map="Cosmos")
    return np.asarray(atlas.regions.get(cosmos).acronym, dtype=str)


def _locations_profile(path: Path, atlas) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    rows = [v for k, v in data.items() if k.startswith("channel_")]
    return (
        np.asarray([r["axial"] for r in rows], dtype=float),
        _cosmos_labels(atlas, np.asarray([r["brain_region_id"] for r in rows])),
    )


def _colours() -> dict[str, str]:
    return {
        "void": "#000000", "void_fluid": "#ffffff", "root": "#e5e7eb",
        "Isocortex": "#66f566", "CNU": "#87ceeb", "TH": "#f5d547",
        "HY": "#ef4136", "MB": "#e85ebc", "HB": "#f59e42", "CB": "#22c1a3",
        "HPF": "#70d6ff", "OLF": "#8dd3c7", "CTXsp": "#d95fca",
    }


def _draw_regions(axis, depth, labels, colours) -> None:
    for bottom, top, label in _segments(depth, labels):
        axis.axhspan(bottom, top, color=colours.get(label, "#bdbdbd"))
        axis.axhline(bottom, color="white", linewidth=0.6)
        if top - bottom >= 80:
            axis.text(.5, (bottom + top) / 2, label, ha="center", va="center",
                      rotation=90, fontsize=6)
    axis.set_xlim(0, 1)
    axis.set_xticks([])


def _depth_probabilities(features, prediction):
    frame = prediction.reset_index(drop=True).copy()
    frame["depth"] = features["axial_um"].to_numpy(float)
    return frame.groupby("depth", as_index=False).mean(numeric_only=True).sort_values("depth")


def _current_xyz(locations: dict, channels) -> np.ndarray:
    """Manual-alignment channel positions in metres; NaN for absent channels."""
    nan = {"x": np.nan, "y": np.nan, "z": np.nan}
    return np.asarray([
        [locations.get(f"channel_{int(channel)}", nan)[axis] for axis in ("x", "y", "z")]
        for channel in channels
    ], dtype=float) / 1e6


def _plot(*, features, xgb, transformer, current_path, atlas, result, ordered,
          output_path, delta_offset_um, title_note="official IBL alignment") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = _colours()
    current_depth, current_labels = _locations_profile(current_path, atlas)
    auto_ids = atlas.get_labels(result.channel_xyz, mapping="Allen", mode="clip")
    auto_labels = _cosmos_labels(atlas, np.asarray(auto_ids))
    auto_depth = ordered["axial_um"].to_numpy(float)

    fig, axes = plt.subplots(1, 10, figsize=(21, 10), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, .72, 1.6, 1, .72, 1.6, 1, .72, 2.0]})
    _draw_regions(axes[0], current_depth, current_labels, colours)

    for start, prediction, prefix in ((1, xgb, "XGBoost"), (4, transformer, "ProbeTransformer")):
        pred_labels = prediction["predicted_acronym"].to_numpy(str)
        pred_depth = features["axial_um"].to_numpy(float)
        _draw_regions(axes[start], pred_depth, pred_labels, colours)
        probability_columns = [c for c in prediction if c.startswith("p_")]
        profile = _depth_probabilities(features, prediction[probability_columns])
        values = profile[probability_columns].to_numpy(float)
        depth = profile["depth"].to_numpy(float)
        axes[start + 1].plot(values.max(axis=1), depth, color="#111827", linewidth=1)
        axes[start + 1].set_xlim(0, 1)
        cumulative = np.zeros(len(depth))
        for column in probability_columns:
            p = profile[column].to_numpy(float)
            axes[start + 2].fill_betweenx(depth, cumulative, cumulative + p,
                                          color=colours.get(column[2:], "#bdbdbd"), linewidth=0)
            cumulative += p
        axes[start + 2].set_xlim(0, 1)
        axes[start].set_title(f"{prefix}\nprediction", fontsize=9)
        axes[start + 1].set_title(f"{prefix}\nprobability", fontsize=9)
        axes[start + 2].set_title(f"{prefix}\nall classes", fontsize=9)
        axes[start + 1].set_xlabel("p")
        axes[start + 2].set_xlabel("cumulative p")

    _draw_regions(axes[7], auto_depth, auto_labels, colours)
    confidence = pd.DataFrame({"depth": auto_depth, "p": result.p_good}).groupby("depth").mean().reset_index()
    axes[8].plot(confidence["p"], confidence["depth"], color="#111827", linewidth=1)
    axes[8].set_xlim(0, 1)
    axes[8].set_xlabel("p(good)")
    axes[0].set_title("Existing alignment\n(Cosmos)", fontsize=9)
    axes[7].set_title("Auto-alignment\n(Cosmos)", fontsize=9)
    axes[8].set_title(f"Auto-alignment confidence\nmean p(good) {np.nanmean(result.p_good):.1%}", fontsize=9)
    axes[0].set_ylabel("Depth from probe tip (µm)")
    probe_bottom = float(np.nanmin(features["axial_um"])) - 20
    probe_top = float(np.nanmax(features["axial_um"])) + 20
    for index, axis in enumerate(axes[:9]):
        axis.set_ylim(probe_bottom, probe_top)
        if index:
            axis.tick_params(labelleft=False)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=7)

    # Anatomical slice: the full histology trace plus the occupied channel
    # segment before and after official alignment, with explicit tip/top ends.
    from iblatlas.plots import plot_points_on_slice
    with current_path.open("r", encoding="utf-8") as stream:
        current_json = json.load(stream)
    current_xyz = _current_xyz(current_json, ordered["channel"])
    proposed_xyz = np.asarray(result.channel_xyz, dtype=float)
    all_xyz_um = np.vstack([result.trace_xyz, current_xyz, proposed_xyz]) * 1e6
    centre = np.nanmean(all_xyz_um, axis=0)
    half = float(np.nanmax(np.abs(all_xyz_um[:, [0, 2]] - centre[[0, 2]])) + 500)
    slice_axis = axes[9]
    plot_points_on_slice(
        np.zeros((0, 3)), coord=float(centre[1]), slice="coronal", ax=slice_axis,
        brain_atlas=atlas, background="boundary", show_cbar=False,
    )
    trace_um = np.asarray(result.trace_xyz) * 1e6
    current_um = current_xyz * 1e6
    proposed_um = proposed_xyz * 1e6
    slice_axis.plot(trace_um[:, 0], trace_um[:, 2], color="#6b7280", lw=3, alpha=.45,
                    label="Histology trace")
    slice_axis.plot(current_um[:, 0], current_um[:, 2], color="#2563eb", lw=5, alpha=.85,
                    label="Before")
    slice_axis.plot(proposed_um[:, 0], proposed_um[:, 2], color="#dc2626", lw=4, alpha=.9,
                    label="After")
    for xyz, colour in ((current_um, "#2563eb"), (proposed_um, "#dc2626")):
        slice_axis.scatter(xyz[-1, 0], xyz[-1, 2], s=45, marker="o", color=colour,
                           edgecolor="white", linewidth=.7, zorder=5)
        slice_axis.scatter(xyz[0, 0], xyz[0, 2], s=55, marker="^", color=colour,
                           edgecolor="white", linewidth=.7, zorder=5)
    slice_axis.text(.03, .03, "○ tip   △ top", transform=slice_axis.transAxes, fontsize=7,
                    bbox=dict(facecolor="white", alpha=.75, edgecolor="none"))
    slice_axis.set_xlim(centre[0] - half, centre[0] + half)
    slice_axis.set_ylim(centre[2] - half, centre[2] + half)
    slice_axis.set_aspect("equal", adjustable="box")
    slice_axis.set_title("Probe position\nbefore vs after", fontsize=9)
    slice_axis.set_xticks([])
    slice_axis.set_yticks([])
    slice_axis.legend(loc="upper right", fontsize=7, frameon=True)
    pid = str(features.index.get_level_values(0)[0])
    fig.suptitle(f"{pid}: region predictions along the probe\n"
                 f"{title_note} — descriptive delta offset {delta_offset_um:+.1f} µm",
                 fontsize=13, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_official_alignment(*, features_path: Path, xyz_picks_path: Path,
                           current_channel_locations_path: Path, output_folder: Path | None = None,
                           current_alignment_path: Path | None = None, overwrite: bool = False) -> dict:
    from ephysatlas import load_pretrained
    from ephysatlas.models import DECODER_VINTAGES
    from ephysatlas.alignment import (ChannelModel, CHANNEL_MODEL_REPO_ID,
                                     CHANNEL_MODEL_REVISION, align_histology)
    from iblatlas.atlas import AllenAtlas
    from ibllib.pipes.ephys_alignment import EphysAlignment

    output_folder = output_folder or features_path.parent
    metadata_path = output_folder / "alignment_proposal.json"
    if metadata_path.exists() and not overwrite:
        return {"status": "skipped", "metadata_path": str(metadata_path)}
    features = pd.read_parquet(features_path)
    ordered = features.reset_index().sort_values(["axial_um", "channel"], ascending=False).reset_index(drop=True)
    pid = str(features.index.get_level_values(0)[0])

    xgb_model = load_pretrained(XGB_REPO, revision=DECODER_VINTAGES[XGB_REPO])
    transformer_model = load_pretrained(TRANSFORMER_REPO, revision=DECODER_VINTAGES[TRANSFORMER_REPO])
    xgb = xgb_model.predict(features)
    transformer = transformer_model.predict(features)
    xgb.to_parquet(output_folder / "channel_predictions.pqt")
    transformer.to_parquet(output_folder / "channel_predictions.transformer.pqt")

    model = ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_REVISION, device="cuda")
    recorded = ordered[model.features].to_numpy(np.float32, copy=True)
    recorded[~np.isfinite(recorded)] = 0
    with xyz_picks_path.open("r", encoding="utf-8") as stream:
        xyz_picks = np.asarray(json.load(stream)["xyz_picks"], dtype=float) / 1e6
    atlas = AllenAtlas(25)
    ephys_alignment = EphysAlignment(xyz_picks, chn_depths=ordered["axial_um"].to_numpy(), brain_atlas=atlas)
    trace_top_to_bottom = np.asarray(ephys_alignment.xyz_samples[::-1], dtype=np.float32).copy()
    result = align_histology(model, recorded, trace_top_to_bottom, pid=pid)
    result.save(output_folder / "official_alignment_result.npz")

    # Summarise the non-linear warp for display by projecting both the current
    # and official channel coordinates onto the same sampled histology track.
    distances = np.linalg.norm(result.channel_xyz[:, None, :] - ephys_alignment.xyz_samples[None, :, :], axis=2)
    mapped_track = ephys_alignment.sampling_trk[np.argmin(distances, axis=1)]
    with current_channel_locations_path.open("r", encoding="utf-8") as stream:
        current_locations = json.load(stream)
    current_xyz = _current_xyz(current_locations, ordered["channel"])
    # Channels absent from the manual alignment (e.g. the reference channel)
    # are left out of this descriptive before/after comparison.
    known = np.isfinite(current_xyz).all(axis=1)
    current_distances = np.linalg.norm(
        current_xyz[known, None, :] - ephys_alignment.xyz_samples[None, :, :], axis=2
    )
    current_track = ephys_alignment.sampling_trk[np.argmin(current_distances, axis=1)]
    delta_offset_um = float(np.median(mapped_track[known] - current_track) * 1e6)
    fitted_scale, _ = np.polyfit(current_track, mapped_track[known], 1)

    fine_ids = atlas.get_labels(result.channel_xyz, mapping="Allen", mode="clip")
    fine = atlas.regions.get(fine_ids)
    locations = {}
    for index, row in ordered.iterrows():
        channel = int(row["channel"])
        locations[f"channel_{channel}"] = {
            "x": float(result.channel_xyz[index, 0] * 1e6), "y": float(result.channel_xyz[index, 1] * 1e6),
            "z": float(result.channel_xyz[index, 2] * 1e6), "axial": float(row["axial_um"]),
            "lateral": float(row["lateral_um"]), "brain_region_id": int(fine.id[index]),
            "brain_region": str(fine.acronym[index]), "alignment_p_good": float(result.p_good[index]),
        }
    locations["origin"] = current_locations.get("origin", {"bregma": [5739, 5400, 332]})
    _json_write(locations, output_folder / "channel_locations.proposed.json")
    _plot(features=features, xgb=xgb, transformer=transformer,
          current_path=current_channel_locations_path, atlas=atlas, result=result, ordered=ordered,
          output_path=output_folder / "alignment_comparison.png", delta_offset_um=delta_offset_um)
    metadata = {
        "status": "completed", "review_required": True, "method": "official_ibl_align_histology_dtw",
        "pid": pid, "models": {"xgboost": DECODER_VINTAGES[XGB_REPO],
        "probe_transformer": DECODER_VINTAGES[TRANSFORMER_REPO],
        "alignment": CHANNEL_MODEL_REVISION}, "mean_p_good": float(np.nanmean(result.p_good)),
        "valid_fraction": float(np.mean(result.valid)), "descriptive_delta_offset_um": float(delta_offset_um),
        "descriptive_affine_scale": float(fitted_scale),
    }
    _json_write(metadata, metadata_path)
    return metadata


def run_batch(*, data_root: Path, recordings: list[str], neuropixel_version: int = 1,
              n_snippets: int = 5, duration_ap: float = 5, duration_lf: float = 25,
              n_jobs: int = 1, overwrite: bool = False) -> dict:
    """Compute features and histology proposals for explicitly selected probes."""
    results = {}
    failures = {}
    for item in dict.fromkeys(recordings):
        try:
            session, probe = item.split("/", 1)
            mouse, date = session.split("_", 1)
            if probe not in ("probe00", "probe01"):
                raise ValueError("probe must be probe00 or probe01")
            base = data_root / mouse / date
            rec = base / "rec" / probe
            if not rec.is_dir():
                rec = base / "Rec" / probe
            hist = base / "alf" / probe
            picks = hist / "xyz_picks.json"
            locations = hist / "channel_locations.json"
            for path in (rec, picks, locations):
                if not path.exists():
                    raise FileNotFoundError(path)
            output = base / "auto_alignment" / probe
            name = f"{session}_{probe}"
            feature_result = compute_features(
                rec_folder=rec, output_folder=output, name=name,
                neuropixel_version=neuropixel_version, n_snippets=n_snippets,
                duration_ap=duration_ap, duration_lf=duration_lf,
                n_jobs=n_jobs, overwrite=overwrite,
            )
            alignment_result = run_official_alignment(
                features_path=output / "channel_features.pqt",
                xyz_picks_path=picks, current_channel_locations_path=locations,
                output_folder=output, overwrite=overwrite,
            )
            results[item] = {"features": feature_result, "alignment": alignment_result}
            # The features now exist: (re)write the session YAML so the GUI finds them.
            from alignment_gui_yaml import write_session_yaml_safely
            write_session_yaml_safely(base)
        except Exception as exc:
            failures[item] = str(exc)
            print(f"ERROR {item}: {exc}")
    return {"completed": results, "failed": failures}


def main() -> int:
    parser = argparse.ArgumentParser(description="IBL channel features and official auto-alignment")
    commands = parser.add_subparsers(dest="command", required=True)
    features = commands.add_parser("features", help="Compute features and XGBoost predictions")
    features.add_argument("--rec-folder", required=True, type=Path)
    features.add_argument("--output-folder", required=True, type=Path)
    features.add_argument("--name", required=True)
    features.add_argument("--neuropixel-version", type=int, choices=(1, 2), default=1)
    features.add_argument("--n-snippets", type=int, default=5)
    features.add_argument("--duration-ap", type=float, default=5)
    features.add_argument("--duration-lf", type=float, default=25)
    features.add_argument("--n-jobs", type=int, default=1)
    features.add_argument("--overwrite", action="store_true")
    align = commands.add_parser("align", help="Run official IBL DTW alignment and QC figure")
    align.add_argument("--features", required=True, type=Path, dest="features_path")
    align.add_argument("--xyz-picks", required=True, type=Path, dest="xyz_picks_path")
    align.add_argument("--current-channel-locations", required=True, type=Path,
                       dest="current_channel_locations_path")
    align.add_argument("--current-alignment", type=Path, dest="current_alignment_path")
    align.add_argument("--output-folder", type=Path)
    align.add_argument("--overwrite", action="store_true")
    batch = commands.add_parser("batch", help="Run features and alignment for selected recordings")
    batch.add_argument("--data-root", required=True, type=Path)
    batch.add_argument("--recording", required=True, action="append",
                       help="SESSION/probeXX; repeat for each recording")
    batch.add_argument("--neuropixel-version", type=int, choices=(1, 2), default=1)
    batch.add_argument("--n-snippets", type=int, default=5)
    batch.add_argument("--duration-ap", type=float, default=5)
    batch.add_argument("--duration-lf", type=float, default=25)
    batch.add_argument("--n-jobs", type=int, default=1)
    batch.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.command == "features":
        result = compute_features(**{key: value for key, value in vars(args).items() if key != "command"})
    elif args.command == "align":
        result = run_official_alignment(**{key: value for key, value in vars(args).items() if key != "command"})
    else:
        result = run_batch(
            data_root=args.data_root, recordings=args.recording,
            neuropixel_version=args.neuropixel_version, n_snippets=args.n_snippets,
            duration_ap=args.duration_ap, duration_lf=args.duration_lf,
            n_jobs=args.n_jobs, overwrite=args.overwrite,
        )
    print(json.dumps(result, indent=2, default=str))
    return 1 if args.command == "batch" and result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

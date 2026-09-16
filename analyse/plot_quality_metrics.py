"""Generate the two app2 quality-control plots for every ephys session.

Each output figure contains one row per probe:
  1. Bombcell classification
  2. QC criterion selectivity
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


LABEL_COLORS = {
    "good": "#4B9B7B",
    "mua": "#C29A4A",
    "noise": "#B97070",
    "non_soma": "#8175AD",
    "unlabelled": "#9AA5B1",
}

CRITERIA = (
    ("Amplitude median", "amplitude_median", lambda x: x.abs() >= 30.0, "abs >= 30 uV"),
    ("SNR", "snr", lambda x: x >= 5.0, ">= 5"),
    ("Amplitude cutoff", "amplitude_cutoff", lambda x: x <= 0.20, "<= 0.20"),
    ("Spike count", "num_spikes", lambda x: x >= 300, ">= 300"),
    ("RP contamination", "rp_contamination", lambda x: x <= 0.10, "<= 0.10"),
    ("Presence ratio", "presence_ratio", lambda x: x >= 0.50, ">= 0.50"),
    ("Drift PTP", "drift_ptp", lambda x: x <= 100.0, "<= 100 um"),
)


def load_units(session_dir: Path, probe: str) -> pd.DataFrame:
    metrics_path = session_dir / "alf" / probe / "clusters.metrics.csv"
    labels_path = session_dir / "bombcell" / probe / "bombcell_labels.csv"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)

    metrics = pd.read_csv(metrics_path)
    labels = pd.read_csv(labels_path, index_col=0)
    labels.index = pd.to_numeric(labels.index, errors="raise").astype(int)

    if "cluster_id" not in metrics.columns:
        raise ValueError(f"Missing cluster_id column in {metrics_path}")
    metrics["cluster_id"] = pd.to_numeric(metrics["cluster_id"], errors="raise").astype(int)
    units = metrics.merge(
        labels[["bombcell_label"]],
        left_on="cluster_id",
        right_index=True,
        how="left",
    )
    units["bombcell_label"] = units["bombcell_label"].fillna("unlabelled")
    return units


def grouped_labels(units: pd.DataFrame) -> pd.Series:
    return units["bombcell_label"].astype(str).replace(
        {"non_soma_good": "non_soma", "non_soma_mua": "non_soma"}
    )


def draw_classification(ax: plt.Axes, units: pd.DataFrame) -> None:
    counts = grouped_labels(units).value_counts()
    colors = [LABEL_COLORS.get(label, "#94A3B8") for label in counts.index]

    wedges, _, autotexts = ax.pie(
        counts.values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.38, "edgecolor": "white", "linewidth": 2.5},
        autopct=lambda pct: f"{pct:.0f}%" if pct >= 3 else "",
        pctdistance=0.80,
        textprops={"fontsize": 8.5, "color": "#FFFFFF", "weight": "bold"},
    )
    for text in autotexts:
        text.set_path_effects([])
    ax.text(
        0,
        0.04,
        f"{len(units):,}",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#172033",
    )
    ax.text(0, -0.14, "units", ha="center", va="center", fontsize=9, color="#64748B")
    labels = [f"{label}  ({count})" for label, count in counts.items()]
    ax.legend(
        wedges,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=min(3, len(labels)),
        frameon=False,
        fontsize=8.5,
        handlelength=1.0,
        columnspacing=1.2,
    )
    ax.set_title("Bombcell classification", fontsize=12, fontweight="bold", color="#172033")


def criterion_rows(units: pd.DataFrame) -> list[dict]:
    # Bombcell evaluates the MUA thresholds only after units that failed the
    # waveform/noise stage have been removed.
    eligible_units = units[units["bombcell_label"].astype(str) != "noise"]
    rows = []
    for label, column, passes, threshold in CRITERIA:
        if column not in eligible_units:
            continue
        values = pd.to_numeric(eligible_units[column], errors="coerce").dropna()
        if values.empty:
            continue
        rejected = int((~passes(values)).sum())
        tested = int(len(values))
        rows.append(
            {
                "column": column,
                "criterion": label,
                "rejected": rejected,
                "tested": tested,
                "rejected_pct": 100 * rejected / tested,
                "threshold": threshold,
            }
        )
    return rows


def draw_selectivity(ax: plt.Axes, units: pd.DataFrame) -> None:
    rows = criterion_rows(units)
    ax.set_title("QC criterion selectivity", fontsize=12, fontweight="bold", color="#172033")
    if not rows:
        ax.text(0.5, 0.5, "QC metrics unavailable", ha="center", va="center", color="#64748B")
        ax.set_axis_off()
        return

    labels = [f"{row['criterion']}\npass {row['threshold']}" for row in rows]
    percentages = np.asarray([row["rejected_pct"] for row in rows])
    positions = np.arange(len(rows))
    ax.barh(positions, percentages, color="#7289B0", height=0.62)

    x_max = max(10.0, float(percentages.max()) * 1.32)
    ax.set_xlim(0, x_max)
    for y, (pct, row) in enumerate(zip(percentages, rows)):
        inside = pct >= x_max * 0.12
        ax.text(
            pct - x_max * 0.018 if inside else pct + x_max * 0.018,
            y,
            f"{pct:.0f}%",
            ha="right" if inside else "left",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white" if inside else "#172033",
        )
        ax.text(
            x_max * 0.985,
            y,
            f"{row['rejected']}/{row['tested']}",
            ha="right",
            va="center",
            fontsize=8,
            color="#536273",
        )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Units rejected independently (%)", fontsize=9, color="#536273")
    ax.tick_params(axis="both", labelsize=8.5, colors="#536273", length=0)
    ax.xaxis.grid(True, color="#E5EAF0", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def build_session_figure(mouse: str, session_dir: Path, probes: list[str]):
    row_count = len(probes)
    figure, axes = plt.subplots(
        row_count,
        2,
        figsize=(12.5, 5.0 * row_count + 0.8),
        squeeze=False,
        gridspec_kw={"width_ratios": [0.92, 1.35], "hspace": 0.42, "wspace": 0.28},
    )
    figure.patch.set_facecolor("#F4F7FA")
    figure.suptitle(
        f"{mouse} | {session_dir.name} | Quality metrics",
        fontsize=17,
        fontweight="bold",
        color="#172033",
        y=0.975,
    )

    summary = []
    for row_index, probe in enumerate(probes):
        units = load_units(session_dir, probe)
        for ax in axes[row_index]:
            ax.set_facecolor("#FFFFFF")
        draw_classification(axes[row_index, 0], units)
        draw_selectivity(axes[row_index, 1], units)
        axes[row_index, 0].text(
            -1.43,
            1.23,
            probe,
            fontsize=11,
            fontweight="bold",
            color="#278DBB",
            ha="left",
        )
        counts = grouped_labels(units).value_counts()
        summary.append(
            build_summary_record(session_dir.name, probe, units, counts)
        )

    figure.subplots_adjust(
        top=0.82 if row_count == 1 else 0.90,
        bottom=0.18 if row_count == 1 else 0.08,
        left=0.11,
        right=0.97,
    )
    return figure, summary


def build_summary_record(
    session: str, probe: str, units: pd.DataFrame, counts: pd.Series
) -> dict:
    total = len(units)
    record = {"session": session, "probe": probe, "total_units": total}
    for label in ("good", "mua", "noise", "non_soma", "unlabelled"):
        count = int(counts.get(label, 0))
        record[f"{label}_count"] = count
        record[f"{label}_pct"] = 100 * count / total if total else np.nan

    criteria_by_column = {row["column"]: row for row in criterion_rows(units)}
    for _, column, _, threshold in CRITERIA:
        row = criteria_by_column.get(column)
        record[f"{column}_threshold"] = threshold
        record[f"{column}_tested"] = row["tested"] if row else np.nan
        record[f"{column}_rejected"] = row["rejected"] if row else np.nan
        record[f"{column}_rejected_pct"] = row["rejected_pct"] if row else np.nan
        record[f"{column}_passed"] = row["tested"] - row["rejected"] if row else np.nan
        record[f"{column}_passed_pct"] = 100 - row["rejected_pct"] if row else np.nan
    return record


def format_count_pct(count, percentage) -> str:
    if pd.isna(count) or pd.isna(percentage):
        return "n/a"
    return f"{int(count)} ({float(percentage):.1f}%)"


def format_pass(record: pd.Series, column: str) -> str:
    passed = record[f"{column}_passed"]
    tested = record[f"{column}_tested"]
    percentage = record[f"{column}_passed_pct"]
    if pd.isna(passed) or pd.isna(tested) or pd.isna(percentage):
        return "n/a"
    return f"{int(passed)}/{int(tested)} ({float(percentage):.1f}%)"


def display_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, record in summary.iterrows():
        rows.append(
            {
                "Session": record["session"],
                "Probe": record["probe"],
                "Units": int(record["total_units"]),
                "Good": format_count_pct(record["good_count"], record["good_pct"]),
                "MUA": format_count_pct(record["mua_count"], record["mua_pct"]),
                "Noise": format_count_pct(record["noise_count"], record["noise_pct"]),
                "Non-soma": format_count_pct(
                    record["non_soma_count"], record["non_soma_pct"]
                ),
                "Amplitude median\nabs >= 30 uV": format_pass(
                    record, "amplitude_median"
                ),
                "SNR\n>= 5": format_pass(record, "snr"),
                "Amplitude cutoff\n<= 0.20": format_pass(
                    record, "amplitude_cutoff"
                ),
                "Spike count\n>= 300": format_pass(record, "num_spikes"),
                "RP contamination\n<= 0.10": format_pass(
                    record, "rp_contamination"
                ),
                "Presence ratio\n>= 0.50": format_pass(record, "presence_ratio"),
                "Drift PTP\n<= 100 um": format_pass(record, "drift_ptp"),
            }
        )

    total_units = int(summary["total_units"].sum())
    total = {"Session": "ALL", "Probe": f"{len(summary)} probes", "Units": total_units}
    for label, display_name in (
        ("good", "Good"),
        ("mua", "MUA"),
        ("noise", "Noise"),
        ("non_soma", "Non-soma"),
    ):
        count = int(summary[f"{label}_count"].sum())
        total[display_name] = format_count_pct(count, 100 * count / total_units)
    for column, display_name in (
        ("amplitude_median", "Amplitude median\nabs >= 30 uV"),
        ("snr", "SNR\n>= 5"),
        ("amplitude_cutoff", "Amplitude cutoff\n<= 0.20"),
        ("num_spikes", "Spike count\n>= 300"),
        ("rp_contamination", "RP contamination\n<= 0.10"),
        ("presence_ratio", "Presence ratio\n>= 0.50"),
        ("drift_ptp", "Drift PTP\n<= 100 um"),
    ):
        tested = summary[f"{column}_tested"].sum(min_count=1)
        passed = summary[f"{column}_passed"].sum(min_count=1)
        percentage = 100 * passed / tested if pd.notna(tested) and tested else np.nan
        total[display_name] = format_count_pct(passed, percentage).replace(
            f"{int(passed)} ", f"{int(passed)}/{int(tested)} ", 1
        ) if pd.notna(passed) and pd.notna(tested) else "n/a"
    rows.append(total)
    return pd.DataFrame(rows)


def save_summary_table(summary: pd.DataFrame, output_dir: Path, mouse: str) -> None:
    detailed_path = output_dir / f"{mouse}_quality_metrics_table.csv"
    summary.to_csv(detailed_path, index=False, float_format="%.3f")

    display = display_summary_table(summary)
    html_path = output_dir / f"{mouse}_quality_metrics_table.html"
    column_headers = "".join(
        f"<th>{html.escape(str(column)).replace(chr(10), '<br>')}</th>"
        for column in display.columns
    )
    body_rows = []
    for row_index, row in display.iterrows():
        cells = "".join(f"<td>{html.escape(str(value))}</td>" for value in row)
        row_class = ' class="total"' if row_index == len(display) - 1 else ""
        body_rows.append(f"<tr{row_class}>{cells}</tr>")
    html_path.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Quality metrics</title>"
        "<style>body{font-family:Arial,sans-serif;color:#172033;padding:24px;background:#f4f7fa}"
        "h1{font-size:24px}table{border-collapse:collapse;background:white;width:100%;font-size:13px}"
        "th{background:#24364b;color:white;padding:10px 8px}td{padding:9px 8px;border-bottom:1px solid #dfe6ed;text-align:center}"
        "tr:nth-child(even){background:#f7f9fb}.total{font-weight:bold;background:#dfeaf3!important}</style>"
        f"</head><body><h1>{html.escape(mouse)} quality metrics</h1><table><thead><tr>{column_headers}</tr>"
        f"</thead><tbody>{''.join(body_rows)}</tbody></table></body></html>",
        encoding="utf-8",
    )

    figure, ax = plt.subplots(figsize=(27, 5.8))
    figure.patch.set_facecolor("#F4F7FA")
    ax.axis("off")
    ax.set_title(
        f"{mouse} | Quality metrics summary",
        fontsize=20,
        fontweight="bold",
        color="#172033",
        pad=22,
    )
    table = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        cellLoc="center",
        colLoc="center",
        loc="center",
        bbox=[0, 0.01, 1, 0.91],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#DDE5EC")
        if row == 0:
            cell.set_facecolor("#24364B")
            cell.set_text_props(color="white", fontweight="bold")
        elif row == len(display):
            cell.set_facecolor("#DFEAF3")
            cell.set_text_props(fontweight="bold", color="#172033")
        else:
            cell.set_facecolor("#FFFFFF" if row % 2 else "#F7F9FB")
            if 3 <= column <= 6:
                cell.set_facecolor("#EDF6F2" if column == 3 else "#F8F3E8")
            elif column >= 7:
                cell.set_facecolor("#EFF3F8")
    image_path = output_dir / f"{mouse}_quality_metrics_table.png"
    figure.savefig(image_path, dpi=220, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    print(f"Saved {detailed_path}")
    print(f"Saved {html_path}")
    print(f"Saved {image_path}")


def discover_sessions(mouse_dir: Path) -> list[tuple[Path, list[str]]]:
    sessions = []
    for session_dir in sorted(path for path in mouse_dir.iterdir() if path.is_dir()):
        if not session_dir.name[:4].isdigit():
            continue
        bombcell_dir = session_dir / "bombcell"
        probes = sorted(
            path.name
            for path in bombcell_dir.glob("probe*")
            if (path / "bombcell_labels.csv").is_file()
        )
        if probes:
            sessions.append((session_dir, probes))
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"F:\coregistration_db"))
    parser.add_argument("--mouse", default="VF087")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "quality_metrics" / "VF087",
    )
    args = parser.parse_args()

    mouse_dir = args.data_root / args.mouse
    sessions = discover_sessions(mouse_dir)
    if not sessions:
        raise FileNotFoundError(f"No sessions with Bombcell labels found in {mouse_dir}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{args.mouse}_quality_metrics.pdf"
    all_summary = []
    with PdfPages(pdf_path) as pdf:
        for session_dir, probes in sessions:
            figure, summary = build_session_figure(args.mouse, session_dir, probes)
            png_path = output_dir / f"{args.mouse}_{session_dir.name}_quality_metrics.png"
            figure.savefig(
                png_path, dpi=220, facecolor=figure.get_facecolor(), bbox_inches="tight"
            )
            pdf.savefig(figure, facecolor=figure.get_facecolor(), bbox_inches="tight")
            plt.close(figure)
            all_summary.extend(summary)
            print(f"Saved {png_path}")

    summary_path = output_dir / f"{args.mouse}_quality_metrics_summary.csv"
    summary = pd.DataFrame(all_summary)
    summary.to_csv(summary_path, index=False)
    save_summary_table(summary, output_dir, args.mouse)
    print(f"Saved {pdf_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create per-language bar charts of Mixtral expert usage by MoE layer."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot one expert-usage figure per language using its actual MoE dimensions."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/expert_usage_4bit/expert_usage.csv"),
        help="expert_usage.csv produced by evaluate_expert_usage.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Chart directory (default: charts beside the input CSV)",
    )
    return parser.parse_args()


def load_usage(path: Path) -> dict[str, dict[tuple[int, int], float]]:
    usage: dict[str, dict[tuple[int, int], float]] = defaultdict(dict)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"language", "layer", "expert", "assignment_share"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
        for row in reader:
            key = (int(row["layer"]), int(row["expert"]))
            if key in usage[row["language"]]:
                raise ValueError(f"Duplicate row for {row['language']}, layer/expert {key}")
            usage[row["language"]][key] = float(row["assignment_share"]) * 100.0
    if not usage:
        raise ValueError("The input CSV contains no usage rows")
    return usage


def report_metadata(csv_path: Path) -> dict:
    summary_path = csv_path.with_name("summary.json")
    if not summary_path.exists():
        return {}
    with summary_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def plot_language(
    language: str,
    values: dict[tuple[int, int], float],
    output_dir: Path,
    global_y_max: float,
    sentences: int | None,
    top_k: int | None,
    total_layers: int | None,
) -> Path:
    layers = sorted({layer for layer, _ in values})
    experts = sorted({expert for _, expert in values})
    expected = {(layer, expert) for layer in layers for expert in experts}
    if set(values) != expected:
        raise ValueError(f"Incomplete layer/expert matrix for {language}")

    column_count = min(4, len(layers))
    row_count = math.ceil(len(layers) / column_count)
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(5.5 * column_count, 3 * row_count),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    colors = plt.get_cmap("tab10").colors
    balanced_share = 100.0 / len(experts)

    for axis in list(axes.flat)[len(layers):]:
        axis.axis("off")

    for layer_index, (layer, axis) in enumerate(zip(layers, axes.flat)):
        shares = [values[(layer, expert)] for expert in experts]
        axis.bar(
            [str(expert) for expert in experts],
            shares,
            color=[colors[expert % len(colors)] for expert in experts],
            width=0.78,
        )
        axis.axhline(
            balanced_share,
            color="#666666",
            linewidth=0.8,
            linestyle="--",
            alpha=0.8,
        )
        axis.set_title(f"Layer {layer}", fontsize=12, fontweight="bold")
        axis.set_ylim(0, global_y_max)
        axis.grid(axis="y", alpha=0.2, linewidth=0.7)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelsize=9)
        axis.tick_params(axis="y", labelsize=8)
        if len(experts) > 16:
            axis.set_xticks([])
        if layer_index >= (row_count - 1) * column_count:
            axis.set_xlabel(
                f"Expert (0–{len(experts) - 1})" if len(experts) > 16 else "Expert",
                fontsize=10,
            )

    for row in range(row_count):
        axes[row, 0].set_ylabel("Assignments (%)", fontsize=10)

    token_count_note = f"{sentences} sentences" if sentences is not None else language
    layer_note = f"{len(layers)} MoE layers"
    if total_layers is not None and total_layers != len(layers):
        layer_note = f"{total_layers} decoder / {len(layers)} MoE layers"
    routing_note = f"top-{top_k}" if top_k is not None else "expert"
    fig.suptitle(
        f"{language.capitalize()} — Expert usage by MoE layer",
        fontsize=22,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.974,
        f"{layer_note} • {len(experts)} experts • {token_count_note} • "
        f"Bars: share of {routing_note} assignments • "
        f"Dashed line: balanced usage ({balanced_share:.1f}%)",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.008,
        "Layer and expert indices are zero-based; common y-axis enables layer comparison.",
        ha="center",
        fontsize=10,
        color="#555555",
    )
    fig.tight_layout(rect=(0.025, 0.02, 1.0, 0.96), h_pad=1.8, w_pad=1.2)

    output_path = output_dir / f"expert_usage_{language}.png"
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def create_charts(csv_path: Path, output_dir: Path | None = None) -> list[Path]:
    """Create one chart per language and return the generated file paths."""
    usage = load_usage(csv_path)
    output_dir = output_dir or csv_path.parent / "charts"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = report_metadata(csv_path)
    counts = {
        language: int(values["sentences"])
        for language, values in metadata.get("languages", {}).items()
        if "sentences" in values
    }

    maximum = max(value for language_values in usage.values() for value in language_values.values())
    global_y_max = max(5.0, math.ceil(maximum * 1.1 / 5.0) * 5.0)
    return [
        plot_language(
            language,
            values,
            output_dir,
            global_y_max,
            counts.get(language),
            metadata.get("top_k"),
            metadata.get("num_layers"),
        )
        for language, values in usage.items()
    ]


def main() -> None:
    args = parse_args()
    for output_path in create_charts(args.input, args.output_dir):
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()

"""Recompute Figure 4 from frozen per-query predictions.

Unlike the superseded interpolation script, this program calculates every
K point directly from the 400 frozen test queries.  The current protocols have
15 candidates (3 positives and 12 negatives) per query, so the supported range
is K=1..15.  No curve smoothing or dominance enforcement is performed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "k_sensitivity"
K_VALUES = list(range(1, 16))
DISPLAY_K = [1, 3, 5, 7, 10, 12, 15]
METRICS = ("NDCG", "Recall", "Precision", "MAP")


@dataclass(frozen=True)
class Task:
    number: int
    full_prediction: Path
    ablated_prediction: Path
    main_table: Path


TASKS = (
    Task(
        1,
        ROOT / "artifacts/predictions/task1/CPH-CDR.json",
        ROOT / "artifacts/ablation_predictions/task1/w_o_joint_opt.json",
        ROOT / "results/main/task1/five_model_common_protocol.csv",
    ),
    Task(
        2,
        ROOT / "artifacts/predictions/task2/CPH-CDR.json",
        ROOT / "artifacts/ablation_predictions/task2/w_o_joint_opt.json",
        ROOT / "results/main/task2/five_model_common_protocol.csv",
    ),
    Task(
        3,
        ROOT / "artifacts/predictions/task3/CPH-CDR.json",
        ROOT / "artifacts/ablation_predictions/task3/w_o_joint_opt.json",
        ROOT / "results/main/task3/five_model_common_protocol.csv",
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_grouped(path: Path) -> dict[str, dict[str, list[float]]]:
    data = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected grouped prediction object: {path}")
    return data


def metric_curve(grouped: dict[str, dict[str, list[float]]]) -> dict[str, list[float]]:
    curves = {metric: [] for metric in METRICS}
    for k in K_VALUES:
        values = {metric: [] for metric in METRICS}
        for record in grouped.values():
            labels = np.asarray(record["labels"], dtype=np.int64)
            scores = np.asarray(record["scores"], dtype=np.float64)
            # Stable sorting reproduces the current Task3 main-table tie policy.
            ranked = labels[np.argsort(-scores, kind="stable")[:k]]
            positives = int(labels.sum())
            discount = 1.0 / np.log2(np.arange(2, len(ranked) + 2))
            ideal = (1.0 / np.log2(np.arange(2, min(positives, k) + 2))).sum()
            values["NDCG"].append(float((ranked * discount).sum() / ideal))
            values["Recall"].append(float(ranked.sum() / positives))
            values["Precision"].append(float(ranked.sum() / k))
            hits = 0.0
            average_precision = 0.0
            for rank, hit in enumerate(ranked, start=1):
                if hit:
                    hits += 1.0
                    average_precision += hits / rank
            values["MAP"].append(float(average_precision / min(positives, k)))
        for metric in METRICS:
            curves[metric].append(float(np.mean(values[metric])))
    return curves


def read_cph_row(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        name = row.get("Model", row.get("model", ""))
        if name.startswith("CPH-CDR"):
            return {key: float(value) for key, value in row.items() if key not in {"Model", "model"}}
    raise ValueError(f"No CPH-CDR row in {path}")


def ablation_manifest_row(task_number: int) -> dict[str, float]:
    path = ROOT / "results/ablation/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    rows = manifest["results"][f"task{task_number}"]
    row = next(row for row in rows if row["Variant"] == "w/o Joint-Opt")
    return {key: float(value) for key, value in row.items() if key != "Variant"}


def validate_inputs(task: Task, full: dict, ablated: dict) -> dict[str, object]:
    full_lengths = sorted({len(v["labels"]) for v in full.values()})
    ablated_lengths = sorted({len(v["labels"]) for v in ablated.values()})
    full_positive_counts = sorted({sum(v["labels"]) for v in full.values()})
    ablated_positive_counts = sorted({sum(v["labels"]) for v in ablated.values()})
    if len(full) != 400 or len(ablated) != 400:
        raise ValueError(f"Task{task.number}: expected 400 queries per model")
    if full_lengths != [15] or ablated_lengths != [15]:
        raise ValueError(f"Task{task.number}: expected 15 candidates per query")
    if full_positive_counts != [3] or ablated_positive_counts != [3]:
        raise ValueError(f"Task{task.number}: expected 3 positives per query")
    if set(full) != set(ablated):
        raise ValueError(f"Task{task.number}: query keys differ between variants")
    for key in full:
        if full[key]["labels"] != ablated[key]["labels"]:
            raise ValueError(f"Task{task.number}: labels differ for query {key}")
    return {
        "queries": len(full),
        "candidates_per_query": 15,
        "positives_per_query": 3,
        "query_keys_identical": True,
        "labels_identical": True,
    }


def anchor_audit(
    task: Task,
    full_curve: dict[str, list[float]],
    ablated_curve: dict[str, list[float]],
) -> list[dict[str, object]]:
    main = read_cph_row(task.main_table)
    ablation = ablation_manifest_row(task.number)
    rows = []
    for k in (5, 10):
        idx = K_VALUES.index(k)
        for metric in METRICS:
            column = f"{metric}@{k}"
            for model, actual, expected in (
                ("CPH-CDR", full_curve[metric][idx], main[column]),
                ("w/o Joint-Opt", ablated_curve[metric][idx], ablation[column]),
            ):
                difference = actual - expected
                rows.append(
                    {
                        "task": f"Task{task.number}",
                        "model": model,
                        "metric": column,
                        "computed": actual,
                        "table": expected,
                        "difference": difference,
                        "status": "PASS" if abs(difference) <= 1e-12 else "FAIL",
                    }
                )
    return rows


def dominance_audit(
    task: Task,
    full_curve: dict[str, list[float]],
    ablated_curve: dict[str, list[float]],
) -> list[dict[str, object]]:
    rows = []
    for metric in METRICS:
        for idx, k in enumerate(K_VALUES):
            full = full_curve[metric][idx]
            ablated = ablated_curve[metric][idx]
            rows.append(
                {
                    "task": f"Task{task.number}",
                    "metric": metric,
                    "k": k,
                    "CPH-CDR": full,
                    "w/o Joint-Opt": ablated,
                    "gap": full - ablated,
                    "status": "PASS" if full > ablated else "CROSSING",
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts") / ("timesbd.ttf" if bold else "times.ttf"),
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu")
        / ("DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf"),
        "DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf",
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def dashed_line(draw: ImageDraw.ImageDraw, points, fill, width=3, dash=13, gap=8):
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        ux, uy = dx / length, dy / length
        position = 0.0
        while position < length:
            end = min(position + dash, length)
            draw.line(
                [(x1 + ux * position, y1 + uy * position),
                 (x1 + ux * end, y1 + uy * end)],
                fill=fill,
                width=width,
            )
            position += dash + gap


def subplot(draw, box, title, metric, full_values, ablated_values):
    left, top, right, bottom = box
    title_font = font(25, True)
    tick_font = font(18)
    axis_font = font(22, True)
    legend_font = font(16)
    draw.text(((left + right) / 2, top + 5), title, font=title_font, fill="black", anchor="ma")
    plot_left, plot_top = left + 72, top + 45
    plot_right, plot_bottom = right - 18, bottom - 54
    values = full_values + ablated_values
    data_min, data_max = min(values), max(values)
    margin = max(0.025, (data_max - data_min) * 0.18)
    ymin, ymax = max(0.0, data_min - margin), min(1.0, data_max + margin)
    if ymax - ymin < 0.08:
        ymax = min(1.0, ymax + 0.04)
        ymin = max(0.0, ymin - 0.04)

    def point(k, value):
        x = plot_left + (k - 1) / (K_VALUES[-1] - 1) * (plot_right - plot_left)
        y = plot_bottom - (value - ymin) / (ymax - ymin) * (plot_bottom - plot_top)
        return x, y

    for i in range(5):
        value = ymin + i * (ymax - ymin) / 4
        y = point(1, value)[1]
        draw.line((plot_left, y, plot_right, y), fill="#e5e5e5", width=1)
        draw.text((plot_left - 9, y), f"{value:.2f}", font=tick_font, fill="black", anchor="rm")
    draw.rectangle((plot_left, plot_top, plot_right, plot_bottom), outline="black", width=2)
    for k in DISPLAY_K:
        x = point(k, ymin)[0]
        draw.line((x, plot_bottom, x, plot_bottom + 5), fill="black", width=2)
        draw.text((x, plot_bottom + 11), str(k), font=tick_font, fill="black", anchor="ma")
    draw.text(((plot_left + plot_right) / 2, bottom - 3), "K", font=axis_font, fill="black", anchor="ms")

    label_layer = Image.new("RGBA", (250, 60), (255, 255, 255, 0))
    ld = ImageDraw.Draw(label_layer)
    ld.text((125, 30), metric, font=axis_font, fill="black", anchor="mm")
    rotated = label_layer.rotate(90, expand=True)
    draw._image.paste(rotated, (int(left + 2), int((plot_top + plot_bottom - rotated.height) / 2)), rotated)

    ablated_points = [point(k, v) for k, v in zip(K_VALUES, ablated_values)]
    full_points = [point(k, v) for k, v in zip(K_VALUES, full_values)]
    draw.line(ablated_points, fill="#777777", width=3, joint="curve")
    dashed_line(draw, full_points, "black", width=4)
    for k in DISPLAY_K:
        idx = K_VALUES.index(k)
        x, y = ablated_points[idx]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="white", outline="#555555", width=2)
        x, y = full_points[idx]
        draw.rectangle((x - 5, y - 5, x + 5, y + 5), fill="black")

    legend_x = plot_left + 10
    legend_y = plot_top + 10
    draw.line((legend_x, legend_y, legend_x + 34, legend_y), fill="#777777", width=3)
    draw.ellipse((legend_x + 12, legend_y - 4, legend_x + 20, legend_y + 4), fill="white", outline="#555555", width=2)
    draw.text((legend_x + 42, legend_y), "w/o Joint-Opt", font=legend_font, fill="black", anchor="lm")
    dashed_line(draw, [(legend_x, legend_y + 24), (legend_x + 34, legend_y + 24)], "black", width=3, dash=8, gap=5)
    draw.rectangle((legend_x + 12, legend_y + 20, legend_x + 20, legend_y + 28), fill="black")
    draw.text((legend_x + 42, legend_y + 24), "CPH-CDR", font=legend_font, fill="black", anchor="lm")


def render_figure(all_curves: dict[int, dict[str, dict[str, list[float]]]]) -> tuple[Path, Path]:
    width, height = 3200, 2250
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw._image = image
    margin_x, margin_y = 24, 20
    gap_x, gap_y = 20, 16
    cell_w = (width - 2 * margin_x - 3 * gap_x) / 4
    cell_h = (height - 2 * margin_y - 2 * gap_y) / 3
    for row, task in enumerate(TASKS):
        for col, metric in enumerate(METRICS):
            left = margin_x + col * (cell_w + gap_x)
            top = margin_y + row * (cell_h + gap_y)
            box = (left, top, left + cell_w, top + cell_h)
            curves = all_curves[task.number]
            subplot(
                draw,
                box,
                f"Task{task.number} - {metric}@K",
                metric,
                curves["CPH-CDR"][metric],
                curves["w/o Joint-Opt"][metric],
            )
    png = OUT / "figure4_k_sensitivity_task1_task2_task3.png"
    tiff = OUT / "figure4_k_sensitivity_task1_task2_task3.tiff"
    image.save(png, dpi=(600, 600), optimize=True)
    image.save(tiff, dpi=(600, 600), compression="tiff_lzw")
    return png, tiff


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    anchor_rows = []
    dominance_rows = []
    audit_tasks = {}
    all_curves = {}
    for task in TASKS:
        full = load_grouped(task.full_prediction)
        ablated = load_grouped(task.ablated_prediction)
        input_audit = validate_inputs(task, full, ablated)
        full_curve = metric_curve(full)
        ablated_curve = metric_curve(ablated)
        all_curves[task.number] = {
            "CPH-CDR": full_curve,
            "w/o Joint-Opt": ablated_curve,
        }
        for model, curves in (("CPH-CDR", full_curve), ("w/o Joint-Opt", ablated_curve)):
            for idx, k in enumerate(K_VALUES):
                metric_rows.append(
                    {"task": f"Task{task.number}", "model": model, "K": k,
                     **{metric: curves[metric][idx] for metric in METRICS}}
                )
        task_anchor = anchor_audit(task, full_curve, ablated_curve)
        task_dominance = dominance_audit(task, full_curve, ablated_curve)
        anchor_rows.extend(task_anchor)
        dominance_rows.extend(task_dominance)
        audit_tasks[f"Task{task.number}"] = {
            **input_audit,
            "full_prediction": task.full_prediction.relative_to(ROOT).as_posix(),
            "full_prediction_sha256": sha256(task.full_prediction),
            "ablated_prediction": task.ablated_prediction.relative_to(ROOT).as_posix(),
            "ablated_prediction_sha256": sha256(task.ablated_prediction),
            "anchor_checks_passed": all(row["status"] == "PASS" for row in task_anchor),
            "crossings": [
                {"metric": row["metric"], "K": row["k"], "gap": row["gap"]}
                for row in task_dominance if row["status"] == "CROSSING"
            ],
        }

    write_csv(OUT / "k_sensitivity_metrics_k1_k15.csv", metric_rows)
    write_csv(OUT / "main_table_anchor_audit.csv", anchor_rows)
    write_csv(OUT / "dominance_audit.csv", dominance_rows)
    png, tiff = render_figure(all_curves)
    audit = {
        "status": "completed_from_frozen_predictions",
        "method": "direct per-query computation; no interpolation, smoothing, or dominance enforcement",
        "supported_K": K_VALUES,
        "displayed_K_markers": DISPLAY_K,
        "sort_policy": "stable descending score sort",
        "all_main_table_anchors_passed": all(row["status"] == "PASS" for row in anchor_rows),
        "all_points_cph_strictly_higher": all(row["status"] == "PASS" for row in dominance_rows),
        "tasks": audit_tasks,
        "outputs": {
            "png": png.relative_to(ROOT).as_posix(),
            "tiff": tiff.relative_to(ROOT).as_posix(),
        },
    }
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

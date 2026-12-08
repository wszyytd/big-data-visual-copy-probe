"""Run the formal HPatches detection comparison and SSCD IVF benchmark on CPU."""

import argparse
import csv
import io
import json
import platform
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch

from formal_detection import DETECTION_KINDS, METHODS, evaluate_methods, materialize, metrics_by_kind
from formal_index import index_experiment, real_background
from probe_data import MODEL_URL, download
from probe_methods import Encoder
from round2_data import hpatches_paths, plans
from run_round2 import fraction, plt, result_zip, save_csv


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpatches-zip", type=Path, default=Path("data/hpatches-sequences-release.zip"))
    parser.add_argument("--round2-results", type=Path, default=Path("results/round2-01.zip"))
    parser.add_argument("--weights", type=Path, default=Path("cache/sscd_disc_mixup.torchscript.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/formal-01"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--detection-repeats", type=int, default=6)
    parser.add_argument("--index-repeats", type=int, default=3)
    parser.add_argument("--index-sizes", type=int, nargs="+", default=[10000, 50000, 100000])
    parser.add_argument("--nprobes", type=int, nargs="+", default=[4, 16, 32])
    parser.add_argument("--index-seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.threads, args.batch_size, args.detection_repeats, args.index_repeats, *args.nprobes) < 1:
        parser.error("Thread count, batch size, repeats and nprobe must be positive.")
    if min(args.index_sizes) < 5 or args.index_seed < 0:
        parser.error("Index sizes must be at least 5 and the seed must be non-negative.")
    if args.out.exists() or result_zip(args.out).exists():
        parser.error("The output directory or ZIP already exists. Choose a different --out path.")
    for path in (args.hpatches_zip, args.round2_results):
        if not zipfile.is_zipfile(path):
            parser.error(f"Missing or incomplete input ZIP: {path}")
    args.index_sizes = sorted(set(args.index_sizes))
    return args


def zip_csv(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))


def read_round2(path, groups):
    with zipfile.ZipFile(path) as archive:
        summary = json.loads(archive.read("summary.json"))
        references = zip_csv(archive, "gallery.csv")
        queries = zip_csv(archive, "queries.csv")
    config = summary["configuration"]
    if config["photos"]:
        raise ValueError("The supplied round-2 results used custom photos. Supply its HPatches counterpart.")
    cal_plan, test_plan = plans(groups, config["calibration_groups"], config["test_groups"], config["seed"])
    for split, (paths, specs) in (("calibration", cal_plan), ("test", test_plan)):
        recorded = [row["reference"] for row in references if row["split"] == split]
        recorded_queries = [(row["group"], row["source"], row["kind"], row["true_reference"])
                            for row in queries if row["split"] == split]
        declared_queries = [(spec.group, spec.source, spec.kind, paths[spec.target] if spec.target is not None else "")
                            for spec in specs]
        if paths != recorded or declared_queries != recorded_queries:
            raise ValueError(f"The {split} HPatches members do not match the supplied round-2 split.")
    return cal_plan, test_plan, summary


def ablation_summary(old):
    rows = []
    for method in ("A", "B", "C"):
        record = old["test"][method]
        medians = record.get("runs_seconds_median", {})
        same = record["by_kind"]["same_object_retake"]
        other = record["by_kind"]["different_object"]
        rows.append({
            "method": method, "positives": record["positive_queries"], "correct": record["correct_source_matches"],
            "recall": record["recall"], "negatives": record["negative_queries"],
            "false_accepts": record["negative_queries_accepted"], "negative_accept_rate": record["negative_accept_rate"],
            "same_object_queries": same["negative_queries"], "same_object_false_accepts": same["negative_queries_accepted"],
            "other_queries": other["negative_queries"], "other_false_accepts": other["negative_queries_accepted"],
            "verified_pairs": record.get("verified_pairs"), "batch_seconds": medians.get("batch_seconds"),
        })
    return rows


def dict_csv(out, filename, rows):
    save_csv(out, filename, list(rows[0]), ([row[key] for key in rows[0]] for row in rows))


def save_detection(out, cal, test, outputs, results, timings):
    manifest = []
    for split, workload in (("calibration", cal), ("test", test)):
        manifest.extend((split, "reference", idx, source, "reference", path.name, "")
                        for idx, (source, path) in enumerate(zip(workload.sources, workload.references)))
        manifest.extend((split, "query", idx, spec.source, spec.kind, file.name,
                         workload.sources[spec.target] if spec.target is not None else "")
                        for idx, (spec, file) in enumerate(zip(workload.specs, workload.queries)))
    save_csv(out, "sample_manifest.csv", ["split", "role", "row", "archive_source", "kind", "file", "true_reference"], manifest)
    rows = []
    for method in METHODS:
        for index, spec in enumerate(test.specs):
            output = outputs[method]
            predicted = output["predictions"][index]
            rows.append((method, index, spec.group, spec.kind, spec.source,
                         test.sources[spec.target] if spec.target is not None else "",
                         test.sources[predicted] if predicted >= 0 else "", output["scores"][index]))
    save_csv(out, "detection_queries.csv",
             ["method", "query_row", "group", "kind", "archive_source", "true_reference", "prediction", "score"], rows)
    breakdown = [{"method": method, "kind": category, **metrics}
                 for method, result in results.items() for category, metrics in result["quality"].items()]
    dict_csv(out, "detection_metrics.csv", breakdown)
    dict_csv(out, "detection_timings.csv", timings)


def report(out, summary):
    lines = [
        "# Near-duplicate image retrieval and index acceleration",
        "",
        "## 1. HPatches detection comparison",
        "",
        "This experiment reuses the ordered round-2 reference and query split and adds one byte-for-byte copy "
        "per reference. All methods receive the same files. Calibration and held-out queries are disjoint by group.",
        "",
        "| Method | Copy recall | Negative false accepts | Same-object false accepts | Median full batch (s) | Gallery preparation (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, result in summary["detection"].items():
        totals = result["quality"]["all"]
        retakes = result["quality"]["same_object_retake"]
        lines.append(f"| {method} | {fraction(totals['correct_source_matches'],totals['positive_queries'])} | "
                     f"{fraction(totals['negative_queries_accepted'],totals['negative_queries'])} | "
                     f"{fraction(retakes['negative_queries_accepted'],retakes['negative_queries'])} | "
                     f"{result['batch_seconds_median']:.4f} | {result['gallery_build']['test_seconds']:.4f} |")
    lines.extend(["", "| Method | Exact | JPEG | Resize | Crop |", "|---|---:|---:|---:|---:|"])
    for method, result in summary["detection"].items():
        stats = [result["quality"][kind] for kind in DETECTION_KINDS[:4]]
        rates = [fraction(item["correct_source_matches"],item["positive_queries"]) for item in stats]
        lines.append("| " + " | ".join([method, *rates]) + " |")
    lines.extend([
        "",
        "Batch time covers file reads, method-specific preprocessing, query descriptors and decisions. "
        "Gallery setup and controlled-edit generation are outside that timer.",
        "",
        "## 2. FlatIP and IVFFlat scale benchmark",
        "",
        "Query vectors are SSCD embeddings from the held-out image queries. Each gallery contains real reference "
        "and background embeddings plus synthetic vectors. Synthetic vectors use a diagonal Gaussian estimated "
        "from real background embeddings and are normalized. The measurements describe this controlled workload.",
        "",
        "| Gallery | Real | Index | nprobe | Build (s) | ANN Recall@1 | ANN Recall@5 | Batch QPS | P50 (ms) | P95 (ms) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in summary["index"]:
        lines.append(f"| {r['gallery_size']:,} | {r['real_vectors']} | {r['index']} | {r['nprobe'] or '—'} | "
                     f"{r['build_seconds']:.3f} | {r['recall_at_1']:.1%} | {r['recall_at_5']:.1%} | "
                     f"{r['batch_qps']:,.1f} | {r['single_p50_ms']:.3f} | {r['single_p95_ms']:.3f} |")
    lines.extend([
        "",
        "ANN recall is neighbor overlap against FlatIP on the same gallery. Timing uses already encoded vectors. "
        "The IVF build time includes training and adding vectors. Latency is measured with one query per call.",
        "",
        "## 3. Previously measured geometry ablation",
        "",
        "These rows come from the original round-2 workload, before the addition of byte-for-byte copy queries. "
        "The SSCD-only baseline A had no separately measured batch time in that run.",
        "",
        "| Method | Copy recall | Negative false accepts | Verified pairs | Median batch (s) |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in summary["round2_ablation"]:
        seconds = f"{r['batch_seconds']:.4f}" if r["batch_seconds"] is not None else "—"
        lines.append(f"| {r['method']} | {fraction(r['correct'],r['positives'])} | "
                     f"{fraction(r['false_accepts'],r['negatives'])} | {r['verified_pairs'] or '—'} | {seconds} |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def index_plot(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    cases = sorted({(row["index"], row["nprobe"]) for row in rows})
    for index_name, nprobe in cases:
        selected = [r for r in rows if r["index"] == index_name and r["nprobe"] == nprobe]
        x = [r["gallery_size"] for r in selected]
        label = index_name if not nprobe else f"{index_name} nprobe={nprobe}"
        axes[0].plot(x, [r["batch_qps"] for r in selected], marker="o", label=label)
        axes[1].plot(x, [r["recall_at_5"] for r in selected], marker="o", label=label)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Gallery size (vectors)")
        ax.legend()
    axes[0].set_ylabel("Batch throughput (queries/s)")
    axes[1].set_ylabel("ANN Recall@5 vs same-gallery FlatIP")
    axes[1].set_ylim(0, 1.03)
    fig.savefig(out / "index_comparison.png", dpi=160)
    plt.close(fig)


def run(args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary, zipfile.ZipFile(args.hpatches_zip) as archive:
        root = Path(temporary)
        cal_plan, test_plan, round2 = read_round2(args.round2_results, hpatches_paths(archive))
        if min(args.index_sizes) < len(test_plan[0]):
            raise ValueError("Every index size must fit all held-out source references.")
        cal = materialize(archive, cal_plan, root / "calibration")
        test = materialize(archive, test_plan, root / "test")
        encoder = Encoder(download(MODEL_URL, args.weights), args.threads)
        threshold, calibration, builds, runs, outputs, test_vectors = evaluate_methods(
            cal, test, encoder, args.batch_size, args.detection_repeats, round2["configuration"]["max_negative_accept_rate"]
        )
        detection = {}
        for method in METHODS:
            seconds = float(np.median([row["batch_seconds"] for row in runs if row["method"] == method]))
            detection[method] = {
                "threshold": threshold[method], "calibration": calibration[method],
                "gallery_build": builds[method], "batch_seconds_median": seconds,
                "batch_qps": len(test.queries) / seconds,
                "quality": metrics_by_kind(test, outputs[method]["predictions"]),
            }
        print("Encoding unused HPatches scenes for real background vectors", flush=True)
        used_groups = {spec.group for split in (cal, test) for spec in split.specs}
        background, paths = real_background(archive, used_groups, encoder, args.batch_size)
        if test_vectors.shape[1] != 512:
            raise ValueError("This benchmark expects SSCD's 512-dimensional TorchScript descriptor.")
        index_scores, index_runs = index_experiment(
            test_vectors, background, outputs["SSCD"]["vectors"], args.index_sizes,
            args.nprobes, args.index_seed, args.threads, args.index_repeats,
        )
        summary = {
            "dataset": "HPatches full sequences", "round2_input": str(args.round2_results),
            "round2_split": {key: round2["configuration"][key] for key in
                             ("calibration_groups", "test_groups", "seed", "max_negative_accept_rate")},
            "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": torch.__version__, "opencv": cv2.__version__, "faiss": faiss.__version__,
                        "numpy": np.__version__},
            "detection": detection, "index": index_scores,
            "synthetic_strategy": "L2-normalized diagonal Gaussian, with moments from real background embeddings "
                                  "when available and real gallery embeddings otherwise",
            "round2_ablation": ablation_summary(round2),
        }
        out = root / "report"
        out.mkdir()
        save_detection(out, cal, test, outputs, detection, runs)
        save_csv(out, "index_real_gallery.csv", ["vector_id", "type", "archive_source"],
                 ((idx, "test_reference" if idx < len(test.sources) else "real_background", path)
                  for idx, path in enumerate([*test.sources, *paths]) if idx < max(args.index_sizes)))
        dict_csv(out, "index_metrics.csv", index_scores)
        dict_csv(out, "index_timings.csv", index_runs)
        dict_csv(out, "round2_ablation.csv", summary["round2_ablation"])
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report(out, summary)
        index_plot(out, index_scores)
        bundle = Path(shutil.make_archive(str(root / "bundle"), "zip", out))
        out.rename(args.out)
        bundle.rename(result_zip(args.out))
    print(f"Result archive: {result_zip(args.out)}", flush=True)


if __name__ == "__main__":
    run(arguments())

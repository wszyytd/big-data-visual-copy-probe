"""Run the CPU-only preliminary image copy detection experiment."""

import argparse
import csv
import json
import platform
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import __version__ as pillow_version

from probe_data import COIL_URL, MODEL_URL, coil_groups, download, photo_groups, prepare_splits
from probe_methods import Encoder, Verifier, calibrate, geometry, gray, predict, quality, retrieve, timed_pipeline


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, help="Grouped photos; default is the public COIL-100 benchmark.")
    parser.add_argument("--coil-zip", type=Path, help="Path to an existing COIL-100 ZIP.")
    parser.add_argument("--weights", type=Path, help="Path to the official SSCD TorchScript model.")
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--out", type=Path, default=Path("results/probe"))
    parser.add_argument("--calibration-groups", type=int, default=10)
    parser.add_argument("--test-groups", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-negative-accept-rate", type=float, default=0.10)
    args = parser.parse_args()
    if args.photos and args.coil_zip:
        parser.error("--photos and --coil-zip are mutually exclusive.")
    if min(args.calibration_groups, args.test_groups, args.top_k, args.threads, args.repeats) < 1:
        parser.error("Group counts, top K, thread count, and repeat count must be positive.")
    if not 0 <= args.max_negative_accept_rate <= 1:
        parser.error("--max-negative-accept-rate must be between 0 and 1.")
    if args.top_k > min(args.calibration_groups, args.test_groups):
        parser.error("--top-k must be no larger than either reference-group count.")
    if args.out.exists() or zip_path(args.out).exists():
        parser.error(f"{args.out} or its ZIP already exists; choose a new --out path.")
    for path in (args.coil_zip, args.weights):
        if path is not None and not path.is_file():
            parser.error(f"File does not exist: {path}")
    return args


def zip_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.zip")


def assemble(references, queries, encoder, top_k):
    started = perf_counter()
    reference_vectors = encoder.encode(references)
    query_vectors = encoder.encode([query.photo for query in queries])
    encoding_seconds = perf_counter() - started
    started = perf_counter()
    verifier = Verifier(references)
    geometry_index_seconds = perf_counter() - started
    indices, scores = retrieve(query_vectors, reference_vectors, top_k)
    inliers, coverage = geometry(queries, indices, verifier, np.ones(indices.shape, dtype=bool))
    targets = np.array([query.target if query.target is not None else -1 for query in queries])
    return {
        "references": references, "queries": queries, "targets": targets,
        "reference_vectors": reference_vectors, "query_vectors": query_vectors, "verifier": verifier,
        "indices": indices, "scores": scores, "inliers": inliers, "coverage": coverage,
        "encoding_seconds": encoding_seconds, "sift_gallery_seconds": geometry_index_seconds,
    }


def group_metrics(split, predictions):
    kinds = np.array([query.kind for query in split["queries"]])
    return {
        str(kind): quality(split["targets"][kinds == kind], predictions[kinds == kind])
        for kind in np.unique(kinds)
    }


def save_tables(out, splits, rules):
    with (out / "queries.csv").open("w", newline="", encoding="utf-8-sig") as query_file, (
        out / "candidates.csv"
    ).open("w", newline="", encoding="utf-8-sig") as candidate_file:
        query_writer = csv.writer(query_file)
        candidate_writer = csv.writer(candidate_file)
        query_writer.writerow(["split", "group", "query", "kind", "true_reference", "A", "B", "C"])
        candidate_writer.writerow(
            ["split", "query", "kind", "rank", "reference", "correct_source", "cosine",
             "ransac_inliers", "query_coverage", "C_verifies"]
        )
        for name, split in splits.items():
            indices, scores = split["indices"], split["scores"]
            inliers, coverage = split["inliers"], split["coverage"]
            predicted = [predict(indices, scores, inliers, coverage, rule) for rule in rules.values()]
            c_selected = gray(scores, rules["C"])
            filenames = [photo.identifier for photo in split["references"]]
            for row, query in enumerate(split["queries"]):
                target_name = "" if query.target is None else filenames[query.target]
                accepted = [filenames[items[row]] if items[row] >= 0 else "" for items in predicted]
                query_writer.writerow([name, query.group, query.photo.identifier, query.kind, target_name, *accepted])
                for column, index in enumerate(indices[row]):
                    candidate_writer.writerow([
                        name, query.photo.identifier, query.kind, column + 1, filenames[index],
                        int(index == query.target), float(scores[row, column]), int(inliers[row, column]),
                        float(coverage[row, column]), int(c_selected[row, column]),
                    ])


def save_plots(out, split, rule):
    targets, queries = split["targets"], split["queries"]
    present = split["indices"] == targets[:, None]
    selected = gray(split["scores"], rule)
    negative_kinds = ["same_object_retake", "different_object"]
    kinds = np.array([query.kind for query in queries])
    distributions = {
        "Copy / true source": np.sum(
            split["query_vectors"][targets >= 0] * split["reference_vectors"][targets[targets >= 0]], axis=1
        ),
        "Same object, new photo / top 1": split["scores"][kinds == negative_kinds[0], 0],
        "Different object / top 1": split["scores"][kinds == negative_kinds[1], 0],
    }
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    for label, values in distributions.items():
        ax.hist(values, bins=np.linspace(-1, 1, 41), histtype="step", linewidth=1.8,
                label=f"{label} (n={len(values)})")
    if rule.low < rule.high:
        ax.axvspan(max(-1.0, rule.low), min(1.0, rule.high), alpha=0.12, color="grey", label="C verification region")
    ax.set(xlim=(-1, 1), xlabel="SSCD cosine similarity", ylabel="Queries", title="Held-out similarity scores")
    ax.legend(loc="upper left")
    fig.savefig(out / "similarity.png", dpi=160)
    plt.close(fig)

    comparison = {
        "Copy / true source": selected & present,
        "Same object, new photo / candidates": selected & (kinds == negative_kinds[0])[:, None],
        "Different object / candidates": selected & (kinds == negative_kinds[1])[:, None],
    }
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout="constrained")
    for (label, subset), marker in zip(comparison.items(), ("o", "x", "^")):
        ax.scatter(split["inliers"][subset], split["coverage"][subset], alpha=0.57, marker=marker,
                   label=f"{label} (n={int(subset.sum())})")
    ax.set(xlabel="RANSAC inliers", ylabel="Fraction of query image covered by inlier convex hull",
           title="Held-out candidates in the verification region")
    if not any(subset.any() for subset in comparison.values()):
        ax.text(0.5, 0.5, "No selected candidates in these groups", transform=ax.transAxes, ha="center")
    ax.legend()
    fig.savefig(out / "geometry.png", dpi=160)
    plt.close(fig)


def fraction(numerator, denominator):
    return f"{numerator}/{denominator} ({numerator / denominator:.1%})" if denominator else "n/a"


def save_report(out, summary):
    rows = [
        "# Visual copy detection probe",
        "",
        f"Source: {summary['dataset']}. Top K: {summary['configuration']['top_k']}.",
        f"Candidate recall ceiling: {fraction(summary['candidate_correct'], summary['candidate_positive_queries'])}.",
        "",
        "| Method | Correct copy retrievals | Accepted same-object retakes | Accepted other objects | "
        "Verified pairs | Median batch seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, result in summary["test"].items():
        same = result["by_kind"]["same_object_retake"]
        different = result["by_kind"]["different_object"]
        rows.append(
            f"| {method} | {fraction(result['correct_source_matches'], result['positive_queries'])} | "
            f"{fraction(same['negative_queries_accepted'], same['negative_queries'])} | "
            f"{fraction(different['negative_queries_accepted'], different['negative_queries'])} | "
            f"{result['verified_candidate_pairs']} | {result['batch_seconds_median']:.6f} |"
        )
    rows.extend([
        "",
        "A uses a cosine threshold. B verifies every retrieved candidate. C verifies only candidates in the "
        "score interval calibrated on other groups.",
        "",
        "Batch timings include top-K retrieval and local verification, using precomputed SSCD vectors and "
        "gallery SIFT descriptors. JSON also records the separate setup timings.",
        "",
        "This pilot's query mix and image resolution define the measurement. Use broader independent images "
        "and workloads before extrapolating accuracy, cost, or tail latency.",
    ])
    (out / "REPORT.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    args = arguments()
    if args.photos:
        groups = photo_groups(args.photos)
        dataset = "User-provided grouped photos"
    else:
        archive = args.coil_zip or download(COIL_URL, args.cache / "coil-100.zip")
        groups = coil_groups(archive)
        dataset = "COIL-100 turntable views with generated JPEG, resize, and crop copies"
    calibration_data, test_data = prepare_splits(groups, args.calibration_groups, args.test_groups, args.seed)
    model_path = args.weights or download(MODEL_URL, args.cache / "sscd_disc_mixup.torchscript.pt")
    encoder = Encoder(model_path, args.threads)
    print(f"Scoring {len(calibration_data[1])} calibration and {len(test_data[1])} held-out queries on CPU", flush=True)
    calibration = assemble(*calibration_data, encoder, args.top_k)
    rules = calibrate(
        calibration["indices"], calibration["scores"], calibration["inliers"],
        calibration["coverage"], calibration["targets"], args.max_negative_accept_rate,
    )
    test = assemble(*test_data, encoder, args.top_k)
    summary = {
        "dataset": dataset,
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "runtime": {
            "platform": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__,
            "pillow": pillow_version, "matplotlib": matplotlib.__version__, "device": "cpu",
        },
        "calibration_rules": {key: asdict(value) for key, value in rules.items()},
        "candidate_correct": int((test["indices"] == test["targets"][:, None]).any(axis=1).sum()),
        "candidate_positive_queries": int((test["targets"] >= 0).sum()),
        "calibration": {},
        "test": {},
        "setup": {name: {"queries": len(split["queries"]), "references": len(split["references"]),
                         "encoding_seconds": split["encoding_seconds"],
                         "sift_gallery_seconds": split["sift_gallery_seconds"]}
                  for name, split in {"calibration": calibration, "test": test}.items()},
    }
    for method, rule in rules.items():
        calibration_predictions = predict(
            calibration["indices"], calibration["scores"], calibration["inliers"], calibration["coverage"], rule
        )
        summary["calibration"][method] = quality(calibration["targets"], calibration_predictions)
        print(f"Measuring method {method}", flush=True)
        predictions, timing = timed_pipeline(
            test["queries"], test["query_vectors"], test["reference_vectors"], test["verifier"],
            args.top_k, rule, args.repeats,
        )
        summary["test"][method] = quality(test["targets"], predictions) | timing
        summary["test"][method]["by_kind"] = group_metrics(test, predictions)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        staging = Path(folder) / "report"
        staging.mkdir()
        (staging / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        save_tables(staging, {"calibration": calibration, "test": test}, rules)
        save_plots(staging, test, rules["C"])
        save_report(staging, summary)
        archive = shutil.make_archive(str(Path(folder) / "results"), "zip", staging)
        staging.rename(args.out)
        Path(archive).rename(zip_path(args.out))
    print(f"Result archive: {zip_path(args.out)}", flush=True)


if __name__ == "__main__":
    main()

"""Benchmark exact geometry verification and cosine filtering on real photographs."""

import argparse
import csv
import json
import platform
import shutil
import tempfile
import zipfile
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from probe_data import MODEL_URL, download
from probe_methods import Encoder, Rule, Verifier, geometry, gray, predict, quality, retrieve
from round2_calibration import calibrate_round2
from round2_data import grouped_paths, hpatches_paths, load_query, native_photo, plans


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--photos", type=Path, help="Directory of photographs grouped by physical object or scene.")
    source.add_argument("--hpatches-zip", type=Path, help="Original HPatches full sequences ZIP from the dataset authors.")
    parser.add_argument("--weights", type=Path, default=Path("cache/sscd_disc_mixup.torchscript.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/round2-01"))
    parser.add_argument("--calibration-groups", type=int, default=12)
    parser.add_argument("--test-groups", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sift-max-side", type=int, default=0, help="Optional SIFT-only long-edge limit; 0 uses native pixels.")
    parser.add_argument("--min-calibration-recall", type=float, default=0.50)
    parser.add_argument("--max-negative-accept-rate", type=float, default=0.10)
    args = parser.parse_args()
    if min(args.top_k, args.batch_size, args.repeats, args.threads) < 1:
        parser.error("Top K, batch size, repeat count and threads must be positive.")
    if args.top_k > min(args.calibration_groups, args.test_groups):
        parser.error("Top K cannot exceed either gallery size.")
    if args.sift_max_side and args.sift_max_side < 32:
        parser.error("SIFT long edge must be 0 or at least 32 pixels.")
    if not 0 < args.min_calibration_recall <= 1 or not 0 <= args.max_negative_accept_rate <= 1:
        parser.error("Minimum recall must be in (0, 1] and maximum negative acceptance rate in [0, 1].")
    if args.out.exists() or result_zip(args.out).exists():
        parser.error("The output directory or ZIP already exists. Choose a different --out path.")
    if args.photos and not args.photos.is_dir():
        parser.error(f"Photo directory does not exist: {args.photos}")
    if args.hpatches_zip and not zipfile.is_zipfile(args.hpatches_zip):
        parser.error(f"HPatches archive is missing or is not a complete ZIP: {args.hpatches_zip}")
    return args


def result_zip(path):
    return path.with_name(path.name + ".zip")


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def build_gallery(open_image, items, encoder, args):
    started = perf_counter()
    verifier = Verifier([], max_side=args.sift_max_side, scale_tolerance=True)
    vectors = []
    sizes = []
    for paths in batches(items, args.batch_size):
        photos = [native_photo(open_image, path) for path in paths]
        vectors.append(encoder.encode(photos))
        verifier.references.extend(verifier.features(photo.image) for photo in photos)
        sizes.extend(photo.image.size for photo in photos)
    return np.concatenate(vectors), verifier, sizes, perf_counter() - started


def execute(open_image, specs, encoder, gallery, args, rule):
    vectors, verifier, _, _ = gallery
    fields = {key: [] for key in ("indices", "scores", "inliers", "coverage", "predictions", "selected")}
    sizes = []
    prep_seconds = encode_seconds = compare_seconds = batch_seconds = 0.0
    for group in batches(specs, args.batch_size):
        start = perf_counter()
        queries = [load_query(open_image, spec) for spec in group]
        prepared = perf_counter()
        encoded = encoder.encode([query.photo for query in queries])
        encoded_at = perf_counter()
        indices, scores = retrieve(encoded, vectors, args.top_k)
        selected = gray(scores, rule)
        inliers, coverage = geometry(queries, indices, verifier, selected)
        predicted = predict(indices, scores, inliers, coverage, rule)
        finished = perf_counter()
        prep_seconds += prepared - start
        encode_seconds += encoded_at - prepared
        compare_seconds += finished - encoded_at
        batch_seconds += finished - start
        sizes.extend(query.photo.image.size for query in queries)
        for key, values in zip(fields, (indices, scores, inliers, coverage, predicted, selected)):
            fields[key].append(values)
    data = {key: np.concatenate(values) for key, values in fields.items()}
    data["targets"] = np.array([spec.target if spec.target is not None else -1 for spec in specs])
    data["sizes"] = sizes
    timing = {
        "batch_seconds": batch_seconds, "query_preparation_seconds": prep_seconds,
        "query_sscd_seconds": encode_seconds, "retrieve_verify_seconds": compare_seconds,
        "decoded_to_decisions_seconds": encode_seconds + compare_seconds,
        "verified_pairs": int(data["selected"].sum()),
        "queries_with_verification": int(data["selected"].any(axis=1).sum()),
    }
    return data, timing


def stratified_quality(data, specs, predictions):
    kinds = np.array([spec.kind for spec in specs])
    results = quality(data["targets"], predictions)
    results["by_kind"] = {
        str(kind): quality(data["targets"][kinds == kind], predictions[kinds == kind])
        for kind in np.unique(kinds)
    }
    return results


def summarize_timing(timings, query_count):
    median = {key: float(np.median([run[key] for run in timings])) for key in timings[0] if key.endswith("_seconds")}
    return {
        "runs_seconds_median": median,
        "batch_queries_per_second": query_count / median["batch_seconds"],
        "verified_pairs": timings[0]["verified_pairs"],
        "queries_with_verification": timings[0]["queries_with_verification"],
    }


def save_csv(out, filename, columns, rows):
    with (out / filename).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def save_details(out, splits, frontier, timings):
    query_rows, candidate_rows, gallery_rows = [], [], []
    for name, (references, specs, gallery, data, predictions, selected_by_c) in splits.items():
        gallery_rows.extend((name, reference, width, height)
                            for reference, (width, height) in zip(references, gallery[2]))
        for row, spec in enumerate(specs):
            truth = references[spec.target] if spec.target is not None else ""
            accepted = [references[idx[row]] if idx[row] >= 0 else "" for idx in predictions.values()]
            query_rows.append((name, spec.group, spec.source, spec.kind, *data["sizes"][row], truth, *accepted))
            for col, idx in enumerate(data["indices"][row]):
                candidate_rows.append((
                    name, spec.source, spec.kind, col + 1, references[idx], int(idx == spec.target),
                    float(data["scores"][row, col]), int(data["inliers"][row, col]),
                    float(data["coverage"][row, col]), int(selected_by_c[row, col]),
                ))
    save_csv(out, "queries.csv",
             ["split", "group", "source", "kind", "query_width", "query_height", "true_reference", "A", "B", "C"],
             query_rows)
    save_csv(out, "gallery.csv", ["split", "reference", "native_width", "native_height"], gallery_rows)
    save_csv(out, "candidates.csv",
             ["split", "source", "kind", "rank", "reference", "correct_source", "cosine",
              "ransac_inliers", "query_coverage", "C_verifies"], candidate_rows)
    save_csv(out, "timings.csv", list(timings[0]), (row.values() for row in timings))
    rows = ((method, *point[:3], rule.low, rule.high, rule.min_inliers, rule.min_coverage)
            for method, points in frontier.items() for _, point in sorted(points.items()) for rule in [point[3]])
    save_csv(out, "calibration_frontier.csv", ["method", "true_accepts", "negative_accepts", "wrong_source",
             "cosine_min", "auto_accept", "min_inliers", "min_coverage"], rows)


def fraction(value, total):
    return f"{value}/{total} ({value / total:.1%})" if total else "n/a"


def save_report(out, summary):
    quality_rows = [
        "# Round 2 image copy detection",
        "",
        f"Dataset: {summary['dataset']}. Top K: {summary['configuration']['top_k']}. "
        f"Gallery capture sizes: {summary['test_gallery_resolution']}.",
        f"Calibration status: A = {summary['calibration_status']['A']}, B = {summary['calibration_status']['B']}. "
        f"C retained every B prediction during calibration.",
        f"Test candidate recall ceiling: {fraction(*summary['test_candidate_recall'])}.",
        "",
        "| Method | Correct copies | Same-object/scene false accepts | Other-object false accepts | Wrong source | "
        "Verified pairs | Queries verified | Full batch (s) | Retrieval + verification (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, finding in summary["test"].items():
        same = finding["by_kind"]["same_object_retake"]
        other = finding["by_kind"]["different_object"]
        medians = finding.get("runs_seconds_median")
        full = f"{medians['batch_seconds']:.4f}" if medians else "n/a"
        downstream = f"{medians['retrieve_verify_seconds']:.4f}" if medians else "n/a"
        quality_rows.append(
            f"| {method} | {fraction(finding['correct_source_matches'], finding['positive_queries'])} | "
            f"{fraction(same['negative_queries_accepted'], same['negative_queries'])} | "
            f"{fraction(other['negative_queries_accepted'], other['negative_queries'])} | "
            f"{finding['wrong_source_on_positive_queries']} | {finding.get('verified_pairs', 'n/a')} | "
            f"{finding.get('queries_with_verification', 'n/a')} | {full} | {downstream} |"
        )
    comparison = summary["comparison"]
    quality_rows.extend([
        "",
        f"B/C identical held-out predictions: {fraction(*comparison['same_predictions'])}. "
        f"Verified-pair reduction: {comparison['verified_pair_reduction']:.1%}. "
        f"Median paired full-batch time change (B minus C): {comparison['paired_batch_seconds_saved_median']:+.4f} s.",
        "",
        "Batch times are medians of alternating B/C runs, with input reads, controlled edit creation, "
        "query SSCD, retrieval and local verification. Gallery setup is reported separately. "
        "A is an SSCD-only quality baseline.",
        "",
        "An unmet calibration target is disclosed above. Test results use frozen rules. "
        "Each held-out object or scene is excluded from calibration.",
    ])
    (out / "REPORT.md").write_text("\n".join(quality_rows) + "\n", encoding="utf-8")


def save_chart(out, summary):
    fig, (quality_ax, time_ax) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    methods = ("B", "C")
    bars = summary["test"]
    for index, method in enumerate(methods):
        result = bars[method]
        same = result["by_kind"]["same_object_retake"]
        quality_ax.bar(np.arange(2) + (index - 0.5) * 0.32,
                       [result["recall"], same["negative_accept_rate"]], width=0.32, label=method)
    quality_ax.set_xticks([0, 1], ["Copy recall", "Same-object false accept"])
    quality_ax.set(ylim=(0, 1), ylabel="Fraction of queries", title="Held-out predictions")
    quality_ax.legend()
    times = [bars[method]["runs_seconds_median"] for method in methods]
    downstream = [row["retrieve_verify_seconds"] for row in times]
    time_ax.bar(methods, [row["batch_seconds"] for row in times], label="Full batch")
    time_ax.scatter(methods, downstream, color="black", zorder=3, label="Retrieval + verification")
    time_ax.set(ylabel="Median seconds per batch", title="Measured CPU time")
    time_ax.legend()
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def run(args, open_image, groups):
    cal_plan, test_plan = plans(groups, args.calibration_groups, args.test_groups, args.seed)
    encoder = Encoder(download(MODEL_URL, args.weights), args.threads)
    calibration_refs, calibration_specs = cal_plan
    test_refs, test_specs = test_plan
    full_verification = Rule(-1.01, 1.01)
    print(f"Calibrating with {len(calibration_specs)} queries and {len(calibration_refs)} references", flush=True)
    cal_gallery = build_gallery(open_image, calibration_refs, encoder, args)
    calibration, _ = execute(open_image, calibration_specs, encoder, cal_gallery, args, full_verification)
    rules, status, frontier = calibrate_round2(calibration, args.min_calibration_recall, args.max_negative_accept_rate)
    print(f"Calibration status {status['B']}. Frozen C cosine cutoff {rules['C'].low:.6f}", flush=True)
    test_gallery = build_gallery(open_image, test_refs, encoder, args)
    timings, measured = [], {}
    for method in ("B", "C"):
        execute(open_image, test_specs[:args.batch_size], encoder, test_gallery, args, rules[method])
    for trial in range(1, args.repeats + 1):
        order = ("B", "C") if trial % 2 else ("C", "B")
        for method in order:
            data, timing = execute(open_image, test_specs, encoder, test_gallery, args, rules[method])
            if method in measured and not np.array_equal(data["predictions"], measured[method]["predictions"]):
                raise RuntimeError(f"{method} produced inconsistent predictions across repeats.")
            measured[method] = data
            timings.append({"trial": trial, "order": order.index(method) + 1, "method": method, **timing})
            print(f"Trial {trial} {method}: {timing['batch_seconds']:.3f}s, {timing['verified_pairs']} pairs", flush=True)
    calibration_predictions = {
        name: predict(calibration["indices"], calibration["scores"], calibration["inliers"],
                      calibration["coverage"], rule) for name, rule in rules.items()
    }
    test = measured["B"]
    filtered = measured["C"]
    accepted_by_c = filtered["predictions"] >= 0
    if (
        not np.array_equal(test["indices"], filtered["indices"])
        or not np.array_equal(test["predictions"][accepted_by_c], filtered["predictions"][accepted_by_c])
    ):
        raise RuntimeError("B/C results differ beyond the cosine filter's expected rejections.")
    test_a = predict(test["indices"], test["scores"], test["inliers"], test["coverage"], rules["A"])
    test_predictions = {"A": test_a, "B": test["predictions"], "C": filtered["predictions"]}
    test_results = {key: stratified_quality(test, test_specs, pred) for key, pred in test_predictions.items()}
    for method in ("B", "C"):
        test_results[method].update(summarize_timing([row for row in timings if row["method"] == method], len(test_specs)))
    paired_seconds = [{row["method"]: row["batch_seconds"] for row in timings if row["trial"] == trial}
                      for trial in range(1, args.repeats + 1)]
    b, c = test_results["B"], test_results["C"]
    summary = {
        "dataset": "HPatches viewpoint sequences" if args.hpatches_zip else "Grouped independent photographs",
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "runtime": {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
                    "opencv": cv2.__version__, "numpy": np.__version__, "device": "cpu"},
        "calibration_rules": {key: asdict(value) for key, value in rules.items()},
        "calibration_status": status,
        "calibration": {key: stratified_quality(calibration, calibration_specs, predictions)
                        for key, predictions in calibration_predictions.items()},
        "test": test_results,
        "test_candidate_recall": [int((test["indices"] == test["targets"][:, None]).any(axis=1).sum()),
                                  int((test["targets"] >= 0).sum())],
        "test_gallery_resolution": f"{min(max(x) for x in test_gallery[2])}–{max(max(x) for x in test_gallery[2])} px long edge",
        "gallery_setup_seconds": {"calibration": cal_gallery[-1], "test": test_gallery[-1]},
        "comparison": {
            "same_predictions": [int((test_predictions["B"] == test_predictions["C"]).sum()), len(test_specs)],
            "recall_delta_C_minus_B": c["recall"] - b["recall"],
            "negative_accept_rate_delta_C_minus_B": c["negative_accept_rate"] - b["negative_accept_rate"],
            "verified_pair_reduction": 1 - c["verified_pairs"] / b["verified_pairs"],
            "paired_batch_seconds_saved_median": float(np.median([p["B"] - p["C"] for p in paired_seconds])),
        },
    }
    splits = {
        "calibration": (*cal_plan, cal_gallery, calibration, calibration_predictions, gray(calibration["scores"], rules["C"])),
        "test": (*test_plan, test_gallery, test, test_predictions, filtered["selected"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as folder:
        staging = Path(folder) / "report"
        staging.mkdir()
        (staging / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        save_details(staging, splits, frontier, timings)
        save_report(staging, summary)
        save_chart(staging, summary)
        archive = Path(shutil.make_archive(str(Path(folder) / "bundle"), "zip", staging))
        staging.rename(args.out)
        archive.rename(result_zip(args.out))
    print(f"Result archive: {result_zip(args.out)}", flush=True)


def main():
    args = arguments()
    with ExitStack() as resources:
        if args.hpatches_zip:
            archive = resources.enter_context(zipfile.ZipFile(args.hpatches_zip))
            run(args, archive.open, hpatches_paths(archive))
        else:
            run(args, lambda name: (args.photos / name).open("rb"), grouped_paths(args.photos))


if __name__ == "__main__":
    main()

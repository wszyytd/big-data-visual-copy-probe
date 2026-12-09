"""Test digital-edit replay on matched HPatches copies and independent retakes."""

import argparse
import json
import platform
import shutil
import tempfile
import zipfile
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch

from formal_detection import scores_for
from probe_data import MODEL_URL, download
from probe_methods import Encoder, quality
from replay_data import build_workload
from replay_verification import LOCAL_METHODS, ReplayVerifier
from round2_data import hpatches_paths, native_photo
from run_formal import dict_csv, read_round2
from run_round2 import fraction, result_zip


BASELINE = "SSCD"
METHODS = (BASELINE, *LOCAL_METHODS)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpatches-zip", type=Path, default=Path("data/hpatches-sequences-release.zip"))
    parser.add_argument("--round2-results", type=Path, default=Path("results/round2-01.zip"))
    parser.add_argument("--weights", type=Path, default=Path("cache/sscd_disc_mixup.torchscript.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/replay-01"))
    parser.add_argument("--max-side", type=int, default=720)
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--min-cal-recall", type=float, default=0.95)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.max_side < 128 or min(args.threads, args.repeats) < 1:
        parser.error("Maximum side must be at least 128 and thread and repeat counts must be positive.")
    if not 1 <= args.jpeg_quality <= 100 or not 0 < args.min_cal_recall <= 1:
        parser.error("JPEG quality must be in [1, 100] and minimum calibration recall in (0, 1].")
    if args.out.exists() or result_zip(args.out).exists():
        parser.error("Output already exists. Choose a different --out.")
    for path in (args.hpatches_zip, args.round2_results):
        if not zipfile.is_zipfile(path):
            parser.error(f"Missing or incomplete input ZIP: {path}")
    return args


def predictions(scores, indices, threshold):
    return np.where(np.isfinite(scores) & (scores >= threshold), indices, -1)


def calibrate(scores, indices, targets, min_recall):
    best = None
    for threshold in np.r_[np.inf, np.unique(scores[np.isfinite(scores)])]:
        metrics = quality(targets, predictions(scores, indices, threshold))
        recall = metrics["recall"]
        false_accepts = metrics["negative_queries_accepted"]
        wrong = metrics["wrong_source_on_positive_queries"]
        rank = (1, -false_accepts, recall, -wrong, threshold) if recall >= min_recall else (
            0, recall, -false_accepts, -wrong, threshold)
        if best is None or rank > best[0]:
            best = rank, float(threshold), metrics
    return best[1:]


def load_photos(paths):
    return [native_photo(lambda path: path.open("rb"), path) for path in paths]


def setup(workload, encoder):
    started = perf_counter()
    refs = load_photos(workload.references)
    vectors = encoder.encode(refs)
    sscd_seconds = perf_counter() - started
    started = perf_counter()
    verifier = ReplayVerifier(refs)
    return vectors, verifier, {"sscd": sscd_seconds, "local": perf_counter() - started}


def compare(paths, encoder, gallery, verifier, order, thresholds=None):
    start = perf_counter()
    photos = load_photos(paths)
    indices, scores = scores_for(BASELINE, gallery, encoder.encode(photos))
    raw = {BASELINE: scores}
    decided = {}
    if thresholds is not None:
        decided[BASELINE] = predictions(scores, indices, thresholds[BASELINE])
    prefix = perf_counter() - start
    extra = {BASELINE: 0.0}
    for method in order:
        start = perf_counter()
        scores = np.array([verifier.score(method, photo, ref) for photo, ref in zip(photos, indices)])
        if thresholds is not None:
            decided[method] = predictions(scores, indices, thresholds[method])
        extra[method] = perf_counter() - start
        raw[method] = scores
    return indices, raw, decided, prefix, extra


def measure(test, encoder, gallery, verifier, thresholds, repeats, local_methods=LOCAL_METHODS):
    compare(test.queries[:5], encoder, gallery, verifier, local_methods, thresholds)
    timings, previous = [], None
    for trial in range(repeats):
        start = trial % len(local_methods)
        order = local_methods[start:] + local_methods[:start]
        indices, raw, decided, prefix, extra = compare(test.queries, encoder, gallery, verifier, order, thresholds)
        if previous is not None and any(not np.array_equal(decided[m], previous[m]) for m in decided):
            raise RuntimeError("Predictions changed across timing trials.")
        previous = decided
        for position, method in enumerate((BASELINE, *order)):
            timings.append({"trial": trial + 1, "order": position, "method": method, "queries": len(test.queries),
                            "shared_sscd_seconds": prefix, "extra_verification_seconds": extra[method],
                            "batch_seconds": prefix + extra[method]})
        print(f"Trial {trial + 1}/{repeats} SSCD {prefix:.3f}s, "
              + ", ".join(f"{m} +{extra[m]:.3f}s" for m in order), flush=True)
    return indices, raw, decided, timings


def quality_by_kind(workload, predicted):
    targets = workload.targets
    kinds = np.array([spec.kind for spec in workload.specs])
    return {"all": quality(targets, predicted)} | {
        name: quality(targets[kinds == name], predicted[kinds == name]) for name in sorted(set(kinds))
    }


def query_rows(split, workload, manifest, indices, raw, decided):
    for method in (name for name in METHODS if name in raw):
        for meta, spec, index, score, selected in zip(manifest, workload.specs, indices, raw[method], decided[method]):
            yield {"split": split, "method": method, **meta,
                   "true_reference": workload.sources[spec.target] if spec.target is not None else "",
                   "candidate": workload.sources[index],
                   "prediction": workload.sources[selected] if selected >= 0 else "",
                   "verification_available": int(np.isfinite(score)), "score": float(score) if np.isfinite(score) else ""}


def report(out, summary):
    lines = [
        "# HPatches digital-edit replay probe", "",
        "For views 2 and 6, the projected reference and independently captured view share one valid crop, "
        "maximum dimension and JPEG settings. The gallery contains view 1. Ordinary crops add a second copy type.",
        "The archived round-2 scene split is reused. Official homographies generate the workload only.",
        "All four methods judge the same SSCD top-1 candidate. Thresholds use calibration scenes only, "
        "minimizing false accepts subject to the calibration recall floor when feasible.", "",
        "| Method | Copy recall | Digital-view copies | Ordinary crops | Retakes accepted | Fewer retakes vs SSCD | "
        "Extra missed copies vs SSCD | Unavailable evidence | Median batch (s) | Median extra verification (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, stats in summary["methods"].items():
        all_stats = stats["test"]["all"]
        views, crops, retakes = (stats["test"][kind] for kind in ("digital_view", "crop", "same_object_retake"))
        copy_rates = [fraction(r["correct_source_matches"], r["positive_queries"]) for r in (all_stats, views, crops)]
        rate = fraction(retakes["negative_queries_accepted"], retakes["negative_queries"])
        lines.append(f"| {method} | {' | '.join(copy_rates)} | {rate} | {stats['fewer_retakes_vs_sscd']} | "
                     f"{stats['extra_missed_vs_sscd']} | {stats['unavailable_on_test']} | "
                     f"{stats['median_batch_seconds']:.3f} | {stats['median_extra_seconds']:.3f} |")
    lines.extend(["", "Each timing trial freshly decodes and encodes queries during a common SSCD prefix. "
                  "Each local method then recomputes its verification from the same decoded queries. "
                  "Batch time is the sum of that trial's measured prefix and method-specific verification.",
                  "Gallery setup, model load and input generation are timed separately or excluded. "
                  "See summary.json for the actual calibration recall and queries.csv for per-image decisions."])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        root = Path(temp)
        print("Preparing matching HPatches query pairs", flush=True)
        with zipfile.ZipFile(args.hpatches_zip) as archive:
            cal_plan, test_plan, _ = read_round2(args.round2_results, hpatches_paths(archive))
            cal, cal_manifest = build_workload(archive, cal_plan, root / "calibration", args.max_side, args.jpeg_quality)
            test, test_manifest = build_workload(archive, test_plan, root / "test", args.max_side, args.jpeg_quality)
        encoder = Encoder(download(MODEL_URL, args.weights), args.threads)
        cal_gallery, cal_verifier, cal_setup = setup(cal, encoder)
        print(f"Calibrating on {len(cal.queries)} queries", flush=True)
        cal_idx, cal_raw, _, _, _ = compare(cal.queries, encoder, cal_gallery, cal_verifier, LOCAL_METHODS)
        calibration = {m: calibrate(cal_raw[m], cal_idx, cal.targets, args.min_cal_recall) for m in METHODS}
        thresholds = {m: calibration[m][0] for m in METHODS}
        cal_decided = {m: predictions(cal_raw[m], cal_idx, thresholds[m]) for m in METHODS}
        test_gallery, test_verifier, test_setup = setup(test, encoder)
        print(f"Testing {len(test.queries)} held-out queries", flush=True)
        test_idx, test_raw, test_decided, timings = measure(
            test, encoder, test_gallery, test_verifier, thresholds, args.repeats)
        results = {m: quality_by_kind(test, test_decided[m]) for m in METHODS}
        baseline = results[BASELINE]["all"]
        methods = {}
        for method in METHODS:
            quality_result = results[method]["all"]
            runs = [r for r in timings if r["method"] == method]
            methods[method] = {
                "threshold": thresholds[method] if np.isfinite(thresholds[method]) else None,
                "calibration": calibration[method][1],
                "calibration_floor_met": calibration[method][1]["recall"] >= args.min_cal_recall,
                "test": results[method],
                "candidate_copy_recall": quality(test.targets, test_idx)["recall"],
                "unavailable_on_test": int((~np.isfinite(test_raw[method])).sum()),
                "fewer_retakes_vs_sscd": baseline["negative_queries_accepted"] - quality_result["negative_queries_accepted"],
                "extra_missed_vs_sscd": quality_result["missed_sources"] - baseline["missed_sources"],
                "median_batch_seconds": median(r["batch_seconds"] for r in runs),
                "median_extra_seconds": median(r["extra_verification_seconds"] for r in runs),
            }
        summary = {
            "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "runtime": {"platform": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__},
            "gallery_seconds": {"calibration": cal_setup, "test": test_setup},
            "methods": methods,
        }
        out = root / "report"
        out.mkdir()
        dict_csv(out, "timings.csv", timings)
        dict_csv(out, "queries.csv", [
            *query_rows("calibration", cal, cal_manifest, cal_idx, cal_raw, cal_decided),
            *query_rows("test", test, test_manifest, test_idx, test_raw, test_decided),
        ])
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        report(out, summary)
        bundle = Path(shutil.make_archive(str(root / "bundle"), "zip", out))
        out.rename(args.out)
        bundle.rename(result_zip(args.out))
    print(f"Result archive: {result_zip(args.out)}", flush=True)


if __name__ == "__main__":
    run(arguments())

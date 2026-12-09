"""Freeze equal-recall SSCD and pixel-error thresholds, then test new scenes."""

import argparse
import json
import math
import platform
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from statistics import median

import cv2
import numpy as np
import torch
from PIL import Image

from probe_data import MODEL_URL, download
from probe_methods import Encoder, quality
from replay_data import build_workload
from round2_data import hpatches_paths, make_plan
from run_formal import dict_csv, read_round2
from run_replay import BASELINE, compare, measure, predictions, quality_by_kind, query_rows, setup
from run_round2 import fraction, result_zip


MEAN_PIXEL = "Mean pixel error"
MIDDLEBURY_URL = "https://vision.middlebury.edu/stereo/data/scenes2006/ThirdSize/zip-2views/ALL-2views.zip"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpatches-zip", type=Path, default=Path("data/hpatches-sequences-release.zip"))
    parser.add_argument("--round2-results", type=Path, default=Path("results/round2-01.zip"))
    parser.add_argument("--middlebury-zip", type=Path, default=Path("data/middlebury-2006-2views.zip"))
    parser.add_argument("--weights", type=Path, default=Path("cache/sscd_disc_mixup.torchscript.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/pixel-confirm-01"))
    parser.add_argument("--calibration-recall", type=float, default=0.90)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1 or not 0 < args.calibration_recall <= 1:
        parser.error("Threads and repeats must be positive and calibration recall must be in (0, 1].")
    if args.out.exists() or result_zip(args.out).exists():
        parser.error("Output already exists. Choose a different --out.")
    for path in (args.hpatches_zip, args.round2_results):
        if not zipfile.is_zipfile(path):
            parser.error(f"Missing or incomplete input ZIP: {path}")
    return args


def match_calibration(raw, indices, targets, target_recall):
    """Take the nearest shared positive count, choosing the fewest retakes per method."""
    target_count = math.ceil(target_recall * np.count_nonzero(targets >= 0))
    choices = {}
    for method, scores in raw.items():
        frontier = {}
        for level in np.unique(scores[np.isfinite(scores)])[::-1]:
            stats = quality(targets, predictions(scores, indices, level))
            count = stats["correct_source_matches"]
            if count:
                # A stricter threshold with the same number of correct matches accepts fewer or equal errors.
                frontier.setdefault(count, (float(level), stats))
        choices[method] = frontier
    shared = set(choices[BASELINE]) & set(choices[MEAN_PIXEL])
    if not shared:
        raise RuntimeError("The two methods cannot match a positive calibration recall on this split.")
    count = min(shared, key=lambda n: (abs(n - target_count), n < target_count))
    return count, {m: points[count][0] for m, points in choices.items()}, {
        m: points[count][1] for m, points in choices.items()
    }


def hpatches_plans(archive, round2_path):
    groups = hpatches_paths(archive)
    cal, old_test, _ = read_round2(round2_path, groups)
    used = {spec.group for _, specs in (cal, old_test) for spec in specs}
    unseen = sorted(set(groups) - used)
    if not unseen:
        raise ValueError("HPatches has no viewpoint scenes outside the archived detection split.")
    return cal, make_plan(groups, unseen, [])


def middlebury_plan(archive):
    members = set(archive.namelist())
    refs = sorted(name for name in members if PurePosixPath(name).name == "view1.png")
    groups = {}
    for name in refs:
        source = PurePosixPath(name)
        view5, disparity = (str(source.with_name(other)) for other in ("view5.png", "disp1.png"))
        if view5 not in members or disparity not in members:
            raise ValueError(f"Missing Middlebury view or disparity for {name}.")
        groups[source.parent.name] = [name, view5]
    if len(groups) != 21:
        raise ValueError("Expected the complete 21-scene Middlebury 2006 ThirdSize ALL-2views.zip.")
    return make_plan(groups, sorted(groups), [])


def middlebury_transform(archive, source, _retake):
    member = str(PurePosixPath(source).with_name("disp1.png"))
    with archive.open(member) as stream, Image.open(stream) as data:
        disparity = np.asarray(data)
    valid = disparity[disparity > 0]
    if disparity.ndim != 2 or not len(valid):
        raise ValueError(f"No valid Middlebury disparities: {member}")
    # ThirdSize stores full-resolution disparity units. Positive left disparity maps x to x - d.
    shift = float(np.median(valid)) / 3
    return np.array([[1, 0, -shift], [0, 1, 0], [0, 0, 1]], dtype=float), member


def score_test(name, workload, manifest, encoder, thresholds, repeats):
    gallery, verifier, gallery_seconds = setup(workload, encoder)
    print(f"{name}: {len(workload.references)} scenes, {len(workload.queries)} queries", flush=True)
    indices, raw, decided, timings = measure(
        workload, encoder, gallery, verifier, thresholds, repeats, local_methods=(MEAN_PIXEL,))
    result = {}
    for method, selected in decided.items():
        runs = [r for r in timings if r["method"] == method]
        result[method] = {
            "quality": quality_by_kind(workload, selected),
            "unavailable_evidence": int((~np.isfinite(raw[method])).sum()),
            "median_batch_seconds": median(r["batch_seconds"] for r in runs),
            "median_extra_seconds": median(r["extra_verification_seconds"] for r in runs),
        }
    sscd, pixel = (result[m]["quality"]["all"] for m in (BASELINE, MEAN_PIXEL))
    saved = sscd["negative_queries_accepted"] - pixel["negative_queries_accepted"]
    missed = pixel["missed_sources"] - sscd["missed_sources"]
    stats = {"scenes": len(workload.references), "gallery_seconds": gallery_seconds, "methods": result,
             "fewer_retakes_vs_sscd": saved, "extra_missed_vs_sscd": missed,
             "kept_recall_and_reduced_retakes": missed <= 0 and saved > 0}
    return (stats, list(query_rows(name, workload, manifest, indices, raw, decided)),
            [{"split": name, **r} for r in timings])


def write_report(out, summary):
    cal = summary["calibration"]
    lines = [
        "# Frozen-threshold confirmation of mean pixel error", "",
        "Both methods score the same SSCD top-1 candidate. Thresholds were frozen on the original HPatches calibration "
        "scenes before either test was scored. The common recall is the closest reachable copy count to the target.",
        "", "| Calibration method | Copy recall | Retakes accepted | Frozen score threshold |", "|---|---:|---:|---:|",
    ]
    for method, stats in cal["methods"].items():
        copy = fraction(stats["correct_source_matches"], stats["positive_queries"])
        retakes = fraction(stats["negative_queries_accepted"], stats["negative_queries"])
        lines.append(f"| {method} | {copy} | {retakes} | {cal['thresholds'][method]:.9f} |")
    lines.extend([
        "", "The HPatches test scenes had no prior detection labels in the experiment but were used as unlabeled "
        "index background. Middlebury 2006 is an external test of new scenes. Its independent stereo views include "
        "parallax, and the digital copy uses a horizontal shift derived from median annotated disparity.", "",
        "| Test | Method | Copy recall | Missed copies | Retakes accepted | Batch median (s) | Extra verification (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for name, dataset in summary["tests"].items():
        for method, stats in dataset["methods"].items():
            quality_result = stats["quality"]["all"]
            copy = fraction(quality_result["correct_source_matches"], quality_result["positive_queries"])
            retakes = fraction(quality_result["negative_queries_accepted"], quality_result["negative_queries"])
            lines.append(f"| {name} | {method} | {copy} | {quality_result['missed_sources']} | {retakes} | "
                         f"{stats['median_batch_seconds']:.3f} | {stats['median_extra_seconds']:.3f} |")
    lines.extend(["", "| Test | Fewer accepted retakes | Extra missed copies | Kept recall and reduced retakes |",
                  "|---|---:|---:|---|"])
    for name, dataset in summary["tests"].items():
        status = "Yes" if dataset["kept_recall_and_reduced_retakes"] else "No"
        lines.append(f"| {name} | {dataset['fewer_retakes_vs_sscd']} | {dataset['extra_missed_vs_sscd']} | {status} |")
    lines.extend(["", "Each batch time combines measured query decoding, SSCD encoding and search with the extra "
                  "verification time for the pixel method. Gallery setup is recorded separately."])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        root = Path(temporary)
        middlebury_zip = download(MIDDLEBURY_URL, args.middlebury_zip)
        encoder = Encoder(download(MODEL_URL, args.weights), args.threads)
        with zipfile.ZipFile(args.hpatches_zip) as archive:
            cal_plan, test_plan = hpatches_plans(archive, args.round2_results)
            cal, manifest = build_workload(archive, cal_plan, root / "calibration", 720, 85)
        gallery, verifier, gallery_seconds = setup(cal, encoder)
        indices, raw, _, _, _ = compare(cal.queries, encoder, gallery, verifier, (MEAN_PIXEL,))
        count, thresholds, cal_metrics = match_calibration(raw, indices, cal.targets, args.calibration_recall)
        print(f"Frozen both thresholds at {count}/{int((cal.targets >= 0).sum())} calibration copies", flush=True)
        decided = {m: predictions(scores, indices, thresholds[m]) for m, scores in raw.items()}
        queries = list(query_rows("calibration", cal, manifest, indices, raw, decided))
        tests, timings = {}, []
        with zipfile.ZipFile(args.hpatches_zip) as archive:
            hpatches = build_workload(archive, test_plan, root / "hpatches", 720, 85)
        with zipfile.ZipFile(middlebury_zip) as archive:
            middlebury = build_workload(archive, middlebury_plan(archive), root / "middlebury", 720, 85,
                                        get_transform=middlebury_transform)
        for name, (workload, split_manifest) in (("new_hpatches_viewpoints", hpatches), ("middlebury_2006", middlebury)):
            stats, rows, trials = score_test(name, workload, split_manifest, encoder, thresholds, args.repeats)
            tests[name] = stats
            queries.extend(rows)
            timings.extend(trials)
        summary = {
            "configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
                             | {"max_side": 720, "jpeg_quality": 85, "middlebury_url": MIDDLEBURY_URL},
            "runtime": {"platform": platform.platform(), "torch": torch.__version__, "opencv": cv2.__version__},
            "calibration": {"matched_copy_count": count, "thresholds": thresholds, "methods": cal_metrics,
                            "gallery_seconds": gallery_seconds},
            "tests": tests,
        }
        out = root / "report"
        out.mkdir()
        dict_csv(out, "timings.csv", timings)
        dict_csv(out, "queries.csv", queries)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_report(out, summary)
        bundle = Path(shutil.make_archive(str(root / "bundle"), "zip", out))
        out.rename(args.out)
        bundle.rename(result_zip(args.out))
    print(f"Result archive: {result_zip(args.out)}", flush=True)


if __name__ == "__main__":
    run(arguments())

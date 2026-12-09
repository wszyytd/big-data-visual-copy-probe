"""Measure hash early exits with the frozen formal HPatches test and thresholds."""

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

from formal_detection import METHODS, build_gallery, features, materialize, metrics_by_kind, scores_for
from probe_data import MODEL_URL, download
from probe_methods import Encoder
from round2_data import hpatches_paths
from run_formal import dict_csv, read_round2, zip_csv
from run_round2 import fraction, result_zip


PIPELINES = (("SSCD",), ("pHash", "SSCD"), METHODS)
BASELINE = "SSCD"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpatches-zip", type=Path, default=Path("data/hpatches-sequences-release.zip"))
    parser.add_argument("--round2-results", type=Path, default=Path("results/round2-01.zip"))
    parser.add_argument("--formal-results", type=Path, default=Path("results/formal-01.zip"))
    parser.add_argument("--weights", type=Path, default=Path("cache/sscd_disc_mixup.torchscript.pt"))
    parser.add_argument("--out", type=Path, default=Path("results/cascade-01"))
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")
    if args.out.exists() or result_zip(args.out).exists():
        parser.error("The output directory or ZIP already exists. Choose a different --out path.")
    for path in (args.hpatches_zip, args.round2_results, args.formal_results):
        if not zipfile.is_zipfile(path):
            parser.error(f"Missing or incomplete input ZIP: {path}")
    return args


def predict(paths, pipeline, galleries, encoder, batch_size, thresholds):
    started = perf_counter()
    pending = np.arange(len(paths))
    predictions = np.full(len(paths), -1, dtype=np.int64)
    accepted_by = np.full(len(paths), "", dtype=object)
    stage_queries = {}
    for method in pipeline:
        stage_queries[method] = 0
        for offset in range(0, len(pending), batch_size):
            rows = pending[offset:offset + batch_size]
            batch = features(method, [paths[row] for row in rows], encoder)
            stage_queries[method] += len(rows)
            ids, scores = scores_for(method, galleries[method], batch)
            accepted = (ids >= 0) & (scores >= thresholds[method])
            predictions[rows[accepted]] = ids[accepted]
            accepted_by[rows[accepted]] = method
        pending = pending[predictions[pending] < 0]
    return {"predictions": predictions, "accepted_by": accepted_by,
            "stage_queries": stage_queries, "seconds": perf_counter() - started}


def read_formal(path, test):
    with zipfile.ZipFile(path) as archive:
        formal = json.loads(archive.read("summary.json"))
        references = [(int(row["row"]), row["archive_source"])
                      for row in zip_csv(archive, "sample_manifest.csv")
                      if row["split"] == "test" and row["role"] == "reference"]
        queries = [row for row in zip_csv(archive, "detection_queries.csv") if row["method"] == BASELINE]
    archived_queries = [(int(row["query_row"]), row["group"], row["kind"], row["archive_source"], row["true_reference"])
                        for row in queries]
    current_queries = [(idx, spec.group, spec.kind, spec.source, reference(test.sources, target))
                       for idx, (spec, target) in enumerate(zip(test.specs, test.targets))]
    if references != list(enumerate(test.sources)) or archived_queries != current_queries:
        raise ValueError("Held-out gallery or queries differ from the supplied formal result.")
    return formal, [row["prediction"] for row in queries]


def reference(sources, index):
    return sources[index] if index >= 0 else ""


def measure(test, galleries, encoder, batch_size, thresholds, repeats):
    for pipeline in PIPELINES:
        predict(test.queries[:batch_size], pipeline, galleries, encoder, batch_size, thresholds)
    outputs, timings = {}, []
    for trial in range(repeats):
        shift = trial % len(PIPELINES)
        order = PIPELINES[shift:] + PIPELINES[:shift]
        for slot, pipeline in enumerate(order, 1):
            name = " -> ".join(pipeline)
            result = predict(test.queries, pipeline, galleries, encoder, batch_size, thresholds)
            if name in outputs and not np.array_equal(result["predictions"], outputs[name]["predictions"]):
                raise RuntimeError(f"{name} predictions changed across trials.")
            outputs[name] = result
            timings.append({"trial": trial + 1, "order": slot, "pipeline": name, "queries": len(test.queries),
                            "batch_seconds": result["seconds"],
                            **{f"{method}_queries": result["stage_queries"].get(method, 0) for method in METHODS}})
            print(f"Trial {trial + 1}/{repeats} {name}: {result['seconds']:.3f}s", flush=True)
    return outputs, timings


def write_results(out, test, outputs, timings, summary, archived):
    baseline = outputs[BASELINE]["predictions"]
    targets = test.targets
    rows = [
        {"pipeline": name, "query_row": idx, "group": spec.group, "kind": spec.kind, "archive_source": spec.source,
         "true_reference": reference(test.sources, targets[idx]),
         "prediction": reference(test.sources, result["predictions"][idx]),
         "accepted_by": result["accepted_by"][idx], "formal_sscd_prediction": archived[idx],
         "changed_vs_current_sscd": int(result["predictions"][idx] != baseline[idx])}
        for name, result in outputs.items() for idx, spec in enumerate(test.specs)
    ]
    dict_csv(out, "queries.csv", rows)
    dict_csv(out, "timings.csv", timings)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# HPatches hash cascade", "",
        "An accepted query exits at its first matching stage. Frozen thresholds and held-out files come from the formal experiment.",
        "Batch time includes file reads, preprocessing, hashing or encoding, matching and decisions. "
        "File generation, model loading, warm-up and gallery preparation are outside the batch timer. "
        "Each trial rereads files and re-extracts the needed query features. The OS file cache may be warm.", "",
        "| Pipeline | Copy recall | Negative false accepts | Wrong positive source | "
        "Changed predictions vs SSCD | SSCD query encodings | Median batch (s) | Time saved vs SSCD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in summary["pipelines"].items():
        total = stats["quality"]["all"]
        recall = fraction(total["correct_source_matches"], total["positive_queries"])
        false_accepts = fraction(total["negative_queries_accepted"], total["negative_queries"])
        encodings = fraction(stats["stage_queries"]["SSCD"], len(test.queries))
        lines.append(f"| {name} | {recall} | {false_accepts} | {total['wrong_source_on_positive_queries']} | "
                     f"{stats['changed_vs_sscd']} | {encodings} | {stats['batch_seconds_median']:.3f} | "
                     f"{stats['time_saved_vs_sscd']:.1%} |")
    lines.extend(["", f"Fresh SSCD predictions differing from the supplied formal archive: "
                  f"{summary['baseline_changed_vs_formal']} / {len(test.queries)}.",
                  "See `summary.json` for gallery setup times, stage counts and results by query type. "
                  "The speedup depends on how many queries exit before SSCD."])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        root = Path(temporary)
        print("Preparing the held-out HPatches files", flush=True)
        with zipfile.ZipFile(args.hpatches_zip) as archive:
            _, test_plan, _ = read_round2(args.round2_results, hpatches_paths(archive))
            test = materialize(archive, test_plan, root / "test")
        formal, archived = read_formal(args.formal_results, test)
        thresholds = {method: formal["detection"][method]["threshold"] for method in METHODS}
        threads = formal["configuration"]["threads"]
        batch_size = formal["configuration"]["batch_size"]
        encoder = Encoder(download(MODEL_URL, args.weights), threads)
        galleries, gallery_seconds = {}, {}
        for method in METHODS:
            galleries[method], gallery_seconds[method] = build_gallery(method, test.references, encoder, batch_size)
        outputs, timings = measure(test, galleries, encoder, batch_size, thresholds, args.repeats)
        batch_seconds = {name: median(row["batch_seconds"] for row in timings if row["pipeline"] == name)
                         for name in outputs}
        baseline = outputs[BASELINE]["predictions"]
        summary = {
            "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
                             | {"threads": threads, "batch_size": batch_size},
            "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                        "torch": torch.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
            "thresholds": thresholds,
            "gallery_stage_seconds": gallery_seconds,
            "reference_count": len(test.references),
            "query_count": len(test.queries),
            "baseline_changed_vs_formal": sum(reference(test.sources, idx) != old for idx, old in zip(baseline, archived)),
            "pipelines": {
                name: {
                    "quality": metrics_by_kind(test, result["predictions"]),
                    "stage_queries": result["stage_queries"],
                    "stage_accepts": {method: int(np.count_nonzero(result["accepted_by"] == method))
                                      for method in result["stage_queries"]},
                    "changed_vs_sscd": int(np.count_nonzero(result["predictions"] != baseline)),
                    "batch_seconds_median": batch_seconds[name],
                    "batch_qps": len(test.queries) / batch_seconds[name],
                    "time_saved_vs_sscd": 1 - batch_seconds[name] / batch_seconds[BASELINE],
                    "sscd_queries_saved_rate": 1 - result["stage_queries"]["SSCD"] / len(test.queries),
                }
                for name, result in outputs.items()
            },
        }
        out = root / "report"
        out.mkdir()
        write_results(out, test, outputs, timings, summary, archived)
        bundle = Path(shutil.make_archive(str(root / "bundle"), "zip", out))
        out.rename(args.out)
        bundle.rename(result_zip(args.out))
    print(f"Result archive: {result_zip(args.out)}", flush=True)


if __name__ == "__main__":
    run(arguments())

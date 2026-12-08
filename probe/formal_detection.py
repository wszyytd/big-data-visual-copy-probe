"""Prepare one file workload and compare three copy detectors end to end."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from probe_methods import quality
from round2_data import QuerySpec, load_query, native_photo


METHODS = ("SHA-256", "pHash", "SSCD")
DETECTION_KINDS = ("exact", "jpeg", "resize", "crop", "same_object_retake", "different_object")


@dataclass
class Workload:
    references: list[Path]
    sources: list[str]
    queries: list[Path]
    specs: list[QuerySpec]

    @property
    def targets(self):
        return np.array([-1 if spec.target is None else spec.target for spec in self.specs], dtype=np.int64)


def copy_original(archive, source, destination):
    with archive.open(source) as reader, destination.open("wb") as writer:
        shutil.copyfileobj(reader, writer)


def materialize(archive, plan, folder):
    sources, old_specs = plan
    folder.mkdir()
    references = []
    for index, source in enumerate(sources):
        dest = folder / f"ref-{index:04}{Path(source).suffix.lower()}"
        copy_original(archive, source, dest)
        references.append(dest)
    specs = list(old_specs)
    specs.extend(QuerySpec(spec.source, "exact", spec.group, spec.target)
                 for spec in old_specs if spec.kind == "jpeg")
    queries = []
    for index, spec in enumerate(specs):
        stem = folder / f"query-{index:04}"
        if spec.kind == "exact":
            original = references[spec.target]
            path = stem.with_suffix(original.suffix)
            shutil.copyfile(original, path)
        elif spec.target is None:
            path = stem.with_suffix(Path(spec.source).suffix.lower())
            copy_original(archive, spec.source, path)
        elif spec.kind == "jpeg":
            path = stem.with_suffix(".jpg")
            photo = native_photo(archive.open, spec.source)
            photo.image.save(path, "JPEG", quality=35)
        else:
            path = stem.with_suffix(".png")
            load_query(archive.open, spec).photo.image.save(path, "PNG", compress_level=1)
        queries.append(path)
    return Workload(references, sources, queries, specs)


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def phash(photo):
    reduced = photo.image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = cv2.dct(np.asarray(reduced, dtype=np.float32))[:8, :8].ravel()[1:]
    return low > np.median(low)


def features(method, paths, encoder):
    if method == "SHA-256":
        return [file_digest(path) for path in paths]
    photos = [native_photo(lambda name: name.open("rb"), path) for path in paths]
    if method == "pHash":
        return np.stack([phash(photo) for photo in photos])
    return encoder.encode(photos)


def build_gallery(method, paths, encoder, batch_size):
    start = perf_counter()
    gallery = [features(method, paths[offset:offset + batch_size], encoder)
               for offset in range(0, len(paths), batch_size)]
    if method == "SHA-256":
        search = {}
        for idx, value in enumerate(value for batch in gallery for value in batch):
            search.setdefault(value, idx)
    else:
        search = np.concatenate(gallery)
    return search, perf_counter() - start


def scores_for(method, gallery, batch):
    if method == "SHA-256":
        candidates = np.array([gallery.get(value, -1) for value in batch])
        return candidates, (candidates >= 0).astype(float)
    if method == "pHash":
        scores = 1.0 - np.count_nonzero(batch[:, None] != gallery[None, :], axis=-1) / 63
    else:
        scores = np.clip(batch @ gallery.T, -1, 1)
    selected = scores.argmax(axis=1)
    return selected, scores[np.arange(len(selected)), selected].astype(np.float64)


def queries(method, paths, gallery, encoder, batch_size, threshold):
    started = perf_counter()
    scores, candidates, predictions, vectors = [], [], [], []
    for offset in range(0, len(paths), batch_size):
        batch = features(method, paths[offset:offset + batch_size], encoder)
        ids, values = scores_for(method, gallery, batch)
        predictions.append(np.where(values >= threshold, ids, -1))
        candidates.append(ids)
        scores.append(values)
        if method == "SSCD":
            vectors.append(batch)
    seconds = perf_counter() - started
    return {"scores": np.concatenate(scores), "candidates": np.concatenate(candidates),
            "predictions": np.concatenate(predictions), "seconds": seconds,
            "vectors": np.concatenate(vectors) if vectors else None}


def threshold_on_calibration(calibration, targets, maximum_negative_rate):
    scores, candidates = calibration["scores"], calibration["candidates"]
    best = None
    for threshold in np.r_[np.unique(scores), 1.01]:
        prediction = np.where(scores >= threshold, candidates, -1)
        metrics = quality(targets, prediction)
        if metrics["negative_accept_rate"] <= maximum_negative_rate:
            rank = (metrics["correct_source_matches"], -metrics["negative_queries_accepted"],
                    -metrics["wrong_source_on_positive_queries"], float(threshold))
            if best is None or rank > best[0]:
                best = rank, metrics
    return best[0][-1], best[1]


def evaluate_methods(cal, test, encoder, batch_size, repeats, maximum_negative_rate):
    thresholds, calibration, builds, galleries = {}, {}, {}, {}
    for method in METHODS:
        print(f"Calibrating {method}", flush=True)
        gallery, cal_build = build_gallery(method, cal.references, encoder, batch_size)
        raw = queries(method, cal.queries, gallery, encoder, batch_size, 1.0)
        if method == "SHA-256":
            thresholds[method] = 1.0
            calibration[method] = quality(cal.targets, raw["predictions"])
        else:
            thresholds[method], calibration[method] = threshold_on_calibration(
                raw, cal.targets, maximum_negative_rate
            )
        gallery, test_build = build_gallery(method, test.references, encoder, batch_size)
        galleries[method] = gallery
        builds[method] = {"calibration_seconds": cal_build, "test_seconds": test_build}
        queries(method, test.queries[:batch_size], gallery, encoder, batch_size, thresholds[method])
    timings, outputs = [], {}
    for repeat in range(repeats):
        shift = repeat % len(METHODS)
        order = METHODS[shift:] + METHODS[:shift]
        for slot, method in enumerate(order, 1):
            result = queries(method, test.queries, galleries[method], encoder, batch_size, thresholds[method])
            if method in outputs and not np.array_equal(result["predictions"], outputs[method]["predictions"]):
                raise RuntimeError(f"{method} predictions changed across timing runs.")
            outputs[method] = result
            timings.append({"trial": repeat + 1, "order": slot, "method": method,
                            "queries": len(test.queries), "batch_seconds": result["seconds"]})
            print(f"Detection trial {repeat + 1} {method}: {result['seconds']:.3f}s", flush=True)
    return thresholds, calibration, builds, timings, outputs, galleries["SSCD"]


def metrics_by_kind(workload, predictions):
    kinds = np.array([spec.kind for spec in workload.specs])
    targets = workload.targets
    return {"all": quality(targets, predictions)} | {
        kind: quality(targets[kinds == kind], predictions[kinds == kind])
        for kind in DETECTION_KINDS
    }

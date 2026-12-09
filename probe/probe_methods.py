"""SSCD retrieval, local geometry, and calibration on held-out objects."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image


@dataclass(frozen=True)
class Rule:
    low: float
    high: float
    min_inliers: int = 4
    min_coverage: float = 0.0


class Encoder:
    def __init__(self, model_path, threads):
        torch.set_num_threads(threads)
        self.model = torch.jit.load(str(model_path), map_location="cpu").eval()

    @torch.inference_mode()
    def encode(self, photos, batch_size=8):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        batches = []
        for offset in range(0, len(photos), batch_size):
            arrays = [
                np.asarray(photo.image.resize((320, 320), Image.Resampling.BILINEAR), dtype=np.float32)
                for photo in photos[offset:offset + batch_size]
            ]
            inputs = torch.from_numpy(((np.stack(arrays) / 255.0 - mean) / std).transpose(0, 3, 1, 2))
            vectors = self.model(inputs.contiguous()).float()
            vectors = torch.nn.functional.normalize(vectors, dim=1)
            batches.append(vectors.numpy())
        return np.concatenate(batches)


class Verifier:
    def __init__(self, references, *, max_side=0, scale_tolerance=False):
        # Batch throughput is measured with the gallery's SIFT descriptors already indexed.
        cv2.setNumThreads(1)
        self.sift = cv2.SIFT_create(nfeatures=600)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.max_side = max_side
        self.scale_tolerance = scale_tolerance
        self.references = [self.features(photo.image) for photo in references]

    def features(self, image):
        if self.max_side and max(image.size) > self.max_side:
            image = image.copy()
            image.thumbnail((self.max_side, self.max_side), Image.Resampling.LANCZOS)
        gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
        points, descriptors = self.sift.detectAndCompute(gray, None)
        return points, descriptors, image.width * image.height, max(image.size)

    def correspondences(self, query_features, reference_index):
        query_points, queries, _, _ = query_features
        reference_points, references, _, _ = self.references[reference_index]
        if queries is None or references is None or min(len(queries), len(references)) < 4:
            return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
        nearest = self.matcher.knnMatch(queries, references, k=2)
        good = [pair[0] for pair in nearest if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
        source = np.float32([query_points[match.queryIdx].pt for match in good]).reshape(-1, 2)
        target = np.float32([reference_points[match.trainIdx].pt for match in good]).reshape(-1, 2)
        return source, target

    def match(self, query_features, reference_index):
        _, _, area, _ = query_features
        _, _, _, reference_size = self.references[reference_index]
        source, target = self.correspondences(query_features, reference_index)
        if len(source) < 4:
            return 0, 0.0
        tolerance = 3.0 * reference_size / 1000 if self.scale_tolerance else 3.0
        cv2.setRNGSeed(0)
        transform, mask = cv2.findHomography(source, target, cv2.RANSAC, tolerance)
        if transform is None or mask is None:
            return 0, 0.0
        inliers = source[mask.ravel() != 0]
        hull = cv2.convexHull(inliers) if len(inliers) >= 3 else None
        coverage = cv2.contourArea(hull) / area if hull is not None else 0.0
        return len(inliers), coverage


def retrieve(query_vectors, reference_vectors, top_k):
    similarities = np.clip(query_vectors @ reference_vectors.T, -1.0, 1.0)
    indices = np.argsort(-similarities, axis=1, kind="stable")[:, :top_k]
    return indices, np.take_along_axis(similarities, indices, axis=1)


def geometry(queries, indices, verifier, selected):
    inliers = np.zeros(indices.shape, dtype=np.int32)
    coverage = np.zeros(indices.shape, dtype=np.float32)
    for row, query in enumerate(queries):
        columns = np.flatnonzero(selected[row])
        if len(columns):
            features = verifier.features(query.photo.image)
            for column in columns:
                inliers[row, column], coverage[row, column] = verifier.match(features, indices[row, column])
    return inliers, coverage


def gray(scores, rule):
    return (scores >= rule.low) & (scores < rule.high)


def predict(indices, scores, inliers, coverage, rule):
    local_matches = (inliers >= rule.min_inliers) & (coverage >= rule.min_coverage)
    approved = (scores >= rule.high) | (gray(scores, rule) & local_matches)
    # Candidates remain in cosine order. One result, or no result, is returned per query.
    first = approved.argmax(axis=1)
    return np.where(approved.any(axis=1), indices[np.arange(len(indices)), first], -1)


def quality(targets, predictions):
    positive = targets >= 0
    negative = ~positive
    accepted = predictions >= 0
    exact = positive & (predictions == targets)
    tp = int(exact.sum())
    fp = int((accepted & ~exact).sum())
    negative_matches = int((accepted & negative).sum())
    positives = int(positive.sum())
    negatives = int(negative.sum())
    return {
        "correct_source_matches": tp,
        "missed_sources": positives - tp,
        "wrong_source_on_positive_queries": fp - negative_matches,
        "negative_queries_accepted": negative_matches,
        "positive_queries": positives,
        "negative_queries": negatives,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "negative_accept_rate": negative_matches / negatives if negatives else None,
    }


def calibrate(indices, scores, inliers, coverage, targets, max_negative_rate):
    def evaluate(rule):
        predictions = predict(indices, scores, inliers, coverage, rule)
        return quality(targets, predictions)

    def quality_key(result):
        return (
            result["correct_source_matches"],
            -result["negative_queries_accepted"],
            -result["wrong_source_on_positive_queries"],
        )

    def admissible(result):
        return result["negative_accept_rate"] <= max_negative_rate

    bounds = np.unique(np.r_[-1.01, np.quantile(scores, np.linspace(0, 1, 21)), 1.01])
    a_rules = [Rule(float(bound), float(bound)) for bound in bounds]
    # Include reject-all so calibration is defined even when geometry cannot separate the groups.
    b_rules = [Rule(-1.01, 1.01, n, area) for n in (4, 6, 8, 12, 20, 1_000_000)
               for area in (0.0, 0.02, 0.05, 0.10, 0.20)]
    a_results = [(rule, evaluate(rule)) for rule in a_rules]
    b_results = [(rule, evaluate(rule)) for rule in b_rules]
    a_rule, _ = max((item for item in a_results if admissible(item[1])), key=lambda item: quality_key(item[1]))
    b_rule, b_result = max((item for item in b_results if admissible(item[1])), key=lambda item: quality_key(item[1]))

    # Match B within one correct calibration query, and avoid additional incorrect matches.
    # B itself is feasible, so this search never has to silently relax the criterion.
    candidates = []
    for lower_index, low in enumerate(bounds):
        for high in bounds[lower_index:]:
            rule = Rule(float(low), float(high), b_rule.min_inliers, b_rule.min_coverage)
            result = evaluate(rule)
            if (
                result["correct_source_matches"] >= b_result["correct_source_matches"] - 1
                and result["negative_queries_accepted"] <= b_result["negative_queries_accepted"]
                and result["wrong_source_on_positive_queries"] <= b_result["wrong_source_on_positive_queries"]
            ):
                key = (-int(gray(scores, rule).sum()), *quality_key(result))
                candidates.append((key, rule))
    c_rule = max(candidates, key=lambda item: item[0])[1]
    return {"A": a_rule, "B": b_rule, "C": c_rule}


def timed_pipeline(queries, query_vectors, reference_vectors, verifier, top_k, rule, repeats):
    samples = []
    for _ in range(repeats):
        started = perf_counter()
        indices, scores = retrieve(query_vectors, reference_vectors, top_k)
        selected = gray(scores, rule)
        inliers, coverage = geometry(queries, indices, verifier, selected)
        predicted = predict(indices, scores, inliers, coverage, rule)
        samples.append(perf_counter() - started)
    seconds = float(np.median(samples))
    return predicted, {
        "batch_seconds_median": seconds,
        "batch_seconds_each_run": samples,
        "queries_per_second": len(queries) / seconds,
        "verified_candidate_pairs": int(selected.sum()),
        "queries_with_verification": int(selected.any(axis=1).sum()),
    }

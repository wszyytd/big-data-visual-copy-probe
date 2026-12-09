"""Compare geometry, full-overlap replay, and spatially held-out replay."""

import cv2
import numpy as np

from probe_methods import Verifier


LOCAL_METHODS = ("Geometry", "Mean pixel error", "Held-out tiles")
GRID = 4


def tile_parity(height, width):
    return (np.arange(height)[:, None] * GRID // height + np.arange(width) * GRID // width) % 2


def fit_geometry(query_points, reference_points):
    if len(query_points) < 4:
        return None, np.empty((0, 2), dtype=np.float32)
    cv2.setRNGSeed(0)
    transform, inliers = cv2.findHomography(reference_points, query_points, cv2.RANSAC, 3.0)
    if transform is None or inliers is None or not np.isfinite(transform).all():
        return None, np.empty((0, 2), dtype=np.float32)
    return transform, query_points[inliers.ravel() != 0]


def grayscale(photo):
    return cv2.cvtColor(np.asarray(photo.image), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def align(reference, query, transform):
    size = (query.shape[1], query.shape[0])
    warped = cv2.warpPerspective(reference, transform, size)
    support = cv2.warpPerspective(np.ones(reference.shape, dtype=np.float32), transform, size)
    return warped, support > 0.999


def block_errors(error, query, test):
    height, width = query.shape
    y_edges = (np.arange(GRID + 1) * height + GRID - 1) // GRID
    x_edges = (np.arange(GRID + 1) * width + GRID - 1) // GRID
    errors = []
    for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
        for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
            tile = np.s_[y0:y1, x0:x1]
            valid = test[tile]
            if valid.mean() >= 0.5 and query[tile][valid].std() >= 0.025:
                errors.append(float(np.median(error[tile][valid])))
    return float(np.quantile(errors, 0.75)) if len(errors) >= 2 else np.inf


def replay_error(warped, query, fit, check, *, by_tile):
    if fit.sum() < 64 or check.sum() < 64:
        return np.inf
    source, target = warped[fit], query[fit]
    centered = source - source.mean()
    variance = np.dot(centered, centered)
    gain = np.dot(centered, target - target.mean()) / variance if variance > 1e-8 else 1.0
    gain = np.clip(gain, 0.5, 2)
    offset = np.clip(target.mean() - gain * source.mean(), -0.25, 0.25)
    error = np.abs(query - np.clip(gain * warped + offset, 0, 1))
    return block_errors(error, query, check) if by_tile else float(error[check].mean())


class ReplayVerifier:
    def __init__(self, photos):
        self.local = Verifier(photos)
        self.reference_gray = [grayscale(photo) for photo in photos]

    def score(self, method, photo, candidate):
        features = self.local.features(photo.image)
        query_points, reference_points = self.local.correspondences(features, candidate)
        if method == "Held-out tiles":
            return self.held_out(photo, candidate, query_points, reference_points)
        transform, inliers = fit_geometry(query_points, reference_points)
        if transform is None or len(inliers) < 4:
            return -np.inf
        if method == "Geometry":
            hull = cv2.convexHull(inliers)
            coverage = cv2.contourArea(hull) / features[2]
            return len(inliers) * coverage
        query = grayscale(photo)
        warped, valid = align(self.reference_gray[candidate], query, transform)
        return -replay_error(warped, query, valid, valid, by_tile=False) if valid.mean() >= 0.5 else -np.inf

    def held_out(self, photo, candidate, query_points, reference_points):
        query = grayscale(photo)
        height, width = query.shape
        parity = tile_parity(height, width)
        x, y = np.floor(query_points).astype(int).T
        point_parity = parity[np.clip(y, 0, height - 1), np.clip(x, 0, width - 1)]
        fold_errors = []
        for fold in (0, 1):
            fit_points = point_parity == fold
            transform, inliers = fit_geometry(query_points[fit_points], reference_points[fit_points])
            if transform is None or len(inliers) < 4:
                return -np.inf
            warped, valid = align(self.reference_gray[candidate], query, transform)
            if valid.mean() < 0.5:
                return -np.inf
            fit = parity == fold
            fold_errors.append(replay_error(warped, query, valid & fit, valid & ~fit, by_tile=True))
        return -max(fold_errors)

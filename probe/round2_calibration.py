"""Find calibration operating points and a prediction-preserving cosine cutoff."""

import numpy as np

from probe_methods import Rule, predict


def predict_mask(indices, accepted):
    best = accepted.argmax(axis=-1)
    picked = indices[np.arange(len(indices)), best]
    return np.where(accepted.any(axis=-1), picked, -1)


def frontier(indices, targets, scores, inliers, coverage):
    """Retain the highest-recall rule at each count of false accepts on negative queries."""
    positive = targets >= 0
    a_points = {}
    b_points = {}

    def collect(points, rules, masks):
        matches = predict_mask(indices, masks)
        good = (matches == targets) & positive
        accepted = matches >= 0
        keys = zip(good.sum(axis=1), (accepted & ~positive).sum(axis=1),
                   (accepted & positive & ~good).sum(axis=1))
        for rule, (correct, false_accepts, wrong_source) in zip(rules, keys):
            false_count = int(false_accepts)
            point = (int(correct), false_count, int(wrong_source), rule)
            if false_count not in points or (point[0], -point[2]) > (points[false_count][0], -points[false_count][2]):
                points[false_count] = point

    # With top-K candidates in cosine order, the highest score determines A's decision.
    for value in np.unique(np.r_[scores[:, 0], 1.01]):
        collect(a_points, [Rule(float(value), float(value))], (scores >= value)[None, :, :])
    minimum_inliers = np.unique(np.r_[inliers[inliers >= 4], 4])
    for count in minimum_inliers:
        enough_inliers = inliers >= count
        thresholds = np.unique(np.r_[0, coverage[enough_inliers], 1.01])
        for start in range(0, len(thresholds), 64):
            batch = thresholds[start:start + 64]
            rules = [Rule(-1.01, 1.01, int(count), float(value)) for value in batch]
            collect(b_points, rules, enough_inliers & (coverage >= batch[:, None, None]))
    return {"A": a_points, "B": b_points}


def operating_point(points, recall_count, negative_limit):
    rows = list(points.values())
    qualified = [point for point in rows if point[0] >= recall_count and point[1] <= negative_limit]
    if qualified:
        return max(qualified, key=lambda point: (point[0], -point[1], -point[2])), "targets_met"
    enough_recall = [point for point in rows if point[0] >= recall_count]
    if enough_recall:
        return min(enough_recall, key=lambda point: (point[1], -point[0], point[2])), "negative_limit_missed"
    return max(rows, key=lambda point: (point[0], -point[1], -point[2])), "recall_target_missed"


def calibrate_round2(data, min_recall, max_negative_rate):
    indices, scores, inliers, coverage, targets = (data[k] for k in ("indices", "scores", "inliers", "coverage", "targets"))
    positive = targets >= 0
    recall_count = int(np.ceil(positive.sum() * min_recall - 1e-9))
    negative_limit = int(np.floor((~positive).sum() * max_negative_rate + 1e-9))
    points = frontier(indices, targets, scores, inliers, coverage)
    b_point, b_status = operating_point(points["B"], recall_count, negative_limit)
    a_point, a_status = operating_point(points["A"], max(recall_count, b_point[0]), negative_limit)
    b_rule = b_point[3]

    localized = (inliers >= b_rule.min_inliers) & (coverage >= b_rule.min_coverage)
    selected_scores = scores[np.arange(len(scores)), localized.argmax(axis=1)][localized.any(axis=1)]
    # A cosine cutoff discards a suffix of each ranked list. The minimum score
    # among B's accepted calibration matches is the highest cutoff preserving all of them.
    cutoff = float(selected_scores.min()) if selected_scores.size else -1.01
    c_rule = Rule(cutoff, 1.01, b_rule.min_inliers, b_rule.min_coverage)
    b_predictions = predict(indices, scores, inliers, coverage, b_rule)
    c_predictions = predict(indices, scores, inliers, coverage, c_rule)
    if not np.array_equal(b_predictions, c_predictions):
        raise RuntimeError("Calibration filter changed a B prediction.")
    rules = {"A": a_point[3], "B": b_rule, "C": c_rule}
    status = {
        "B": b_status, "A": a_status, "min_correct_for_B": recall_count,
        "min_correct_for_A": max(recall_count, b_point[0]), "max_negative_accepts": negative_limit,
        "C_equals_B_on_calibration": True,
    }
    return rules, status, points

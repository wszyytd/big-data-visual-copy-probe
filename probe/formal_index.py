"""FlatIP and IVFFlat on a shared, reproducible mixed vector gallery."""

from pathlib import PurePosixPath
from time import perf_counter

import faiss
import numpy as np

from round2_data import native_photo


def real_background(archive, excluded_groups, encoder, batch_size):
    excluded = {group[2:] for group in excluded_groups}
    source_names = {f"{view}.ppm" for view in range(1, 7)}
    paths = []
    for name in sorted(archive.namelist()):
        path = PurePosixPath(name)
        group = path.parent.name
        if (group.startswith(("v_", "i_")) and group[2:] not in excluded
                and path.name in source_names):
            paths.append(name)
    batches = [encoder.encode([native_photo(archive.open, name) for name in paths[offset:offset + batch_size]])
               for offset in range(0, len(paths), batch_size)]
    vectors = np.concatenate(batches) if batches else None
    return vectors, paths


def normalized(values):
    matrix = np.array(values, dtype=np.float32, order="C", copy=True)
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
        raise ValueError("Index features must be finite, nonzero vectors.")
    faiss.normalize_L2(matrix)
    return matrix


def mixed_gallery(test_references, background, capacity, seed):
    real = normalized(test_references if background is None else np.concatenate((test_references, background)))
    if capacity < len(test_references):
        raise ValueError("An index size is smaller than the held-out source gallery.")
    fit = normalized(background) if background is not None and len(background) > 1 else real
    mean = fit.mean(axis=0)
    deviation = fit.std(axis=0)
    gallery = np.empty((capacity, real.shape[1]), dtype=np.float32)
    real_count = min(len(real), capacity)
    gallery[:real_count] = real[:real_count]
    rng = np.random.default_rng(seed)
    for start in range(real_count, capacity, 8192):
        count = min(8192, capacity - start)
        samples = rng.standard_normal((count, real.shape[1]), dtype=np.float32)
        samples *= deviation
        samples += mean
        faiss.normalize_L2(samples)
        gallery[start:start + count] = samples
    return gallery, len(real)


def recall_at_k(exact, approximate, k):
    relevant = (approximate[:, :k, None] == exact[:, None, :k]).any(axis=2)
    return float(relevant.sum() / (len(exact) * k))


def profile_search(index, query_vectors, repeats):
    index.search(query_vectors, 5)
    index.search(query_vectors[:1], 5)
    timings, latency = [], []
    for trial in range(1, repeats + 1):
        started = perf_counter()
        _, ids = index.search(query_vectors, 5)
        batch_seconds = perf_counter() - started
        single_ms = []
        for row in range(len(query_vectors)):
            started = perf_counter()
            index.search(query_vectors[row:row + 1], 5)
            single_ms.append((perf_counter() - started) * 1000)
        latency.extend(single_ms)
        timings.append({
            "trial": trial, "batch_seconds": batch_seconds, "batch_qps": len(query_vectors) / batch_seconds,
            "single_p50_ms": float(np.median(single_ms)),
            "single_p95_ms": float(np.percentile(single_ms, 95)),
        })
    seconds = float(np.median([row["batch_seconds"] for row in timings]))
    return ids, timings, {
        "batch_seconds_median": seconds, "batch_qps": len(query_vectors) / seconds,
        "single_p50_ms": float(np.median(latency)), "single_p95_ms": float(np.percentile(latency, 95)),
    }


def build_ivf(gallery, seed):
    size, dim = gallery.shape
    root = int(np.ceil(np.sqrt(size)))
    nlist = max(1, min(1 << (root - 1).bit_length(), size // 39))
    index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.cp.seed = seed % (2 ** 31)
    index.cp.niter = 12
    index.cp.spherical = True
    count = min(size, max(4096, 64 * nlist))
    started = perf_counter()
    rng = np.random.default_rng(seed)
    sample = gallery if count == size else gallery[rng.choice(size, size=count, replace=False)]
    index.train(sample)
    training = perf_counter() - started
    started = perf_counter()
    index.add(gallery)
    return index, nlist, count, training, perf_counter() - started


def index_experiment(test_references, background, held_out_queries, sizes, nprobes, seed, threads, repeats):
    faiss.omp_set_num_threads(threads)
    query_vectors = normalized(held_out_queries)
    mixed, real_pool = mixed_gallery(test_references, background, max(sizes), seed)
    rows, raw = [], []
    for size in sizes:
        gallery = mixed[:size]
        real_count = min(size, real_pool)
        start = perf_counter()
        flat = faiss.IndexFlatIP(gallery.shape[1])
        flat.add(gallery)
        flat_build = perf_counter() - start
        exact, flat_trials, flat_perf = profile_search(flat, query_vectors, repeats)
        shared = {"gallery_size": size, "real_vectors": real_count, "synthetic_vectors": size - real_count,
                  "query_count": len(query_vectors)}
        rows.append({
            **shared, "index": "FlatIP", "nlist": 0, "nprobe": 0, "train_vectors": 0, "train_seconds": 0.0,
            "add_seconds": flat_build, "build_seconds": flat_build,
            "recall_at_1": 1.0, "recall_at_5": 1.0, **flat_perf,
        })
        raw.extend({"gallery_size": size, "index": "FlatIP", "nprobe": 0, **trial} for trial in flat_trials)
        del flat
        ivf, nlist, count, train, add = build_ivf(gallery, seed)
        for probe in sorted({min(value, nlist) for value in nprobes}):
            ivf.nprobe = probe
            approximate, ivf_trials, perf = profile_search(ivf, query_vectors, repeats)
            rows.append({
                **shared, "index": "IVFFlat", "nlist": nlist, "nprobe": probe,
                "train_vectors": count, "train_seconds": train, "add_seconds": add, "build_seconds": train + add,
                "recall_at_1": recall_at_k(exact, approximate, 1),
                "recall_at_5": recall_at_k(exact, approximate, 5), **perf,
            })
            raw.extend({"gallery_size": size, "index": "IVFFlat", "nprobe": probe, **trial} for trial in ivf_trials)
        print(f"Index benchmark completed for {size:,} vectors", flush=True)
    return rows, raw

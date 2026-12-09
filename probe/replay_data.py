"""Construct HPatches digital copies and retakes with a shared visible crop."""

from pathlib import PurePosixPath

import cv2
import numpy as np
from PIL import Image

from formal_detection import Workload
from round2_data import QuerySpec, load_query, native_photo


def overlap_box(mask):
    x, y, width, height = cv2.boundingRect(mask)
    moments = cv2.moments(mask, binaryImage=True)
    if not moments["m00"]:
        raise ValueError("The projected reference has no overlap with the retake.")
    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    for percentage in range(100, 9, -5):
        dx = max(16, round(width * percentage / 200))
        dy = max(16, round(height * percentage / 200))
        left, right = max(x, cx - dx), min(x + width, cx + dx)
        top, bottom = max(y, cy - dy), min(y + height, cy + dy)
        if right - left >= 32 and bottom - top >= 32 and mask[top:bottom, left:right].all():
            return left, top, right, bottom
    raise ValueError("Could not find a valid overlap crop of at least 32 by 32 pixels.")


def paired_view(source, retake, transform):
    height, width = retake.shape[:2]
    output_size = (width, height)
    support = np.full(source.shape[:2], 255, dtype=np.uint8)
    warped_support = cv2.warpPerspective(support, transform, output_size)
    box = overlap_box((warped_support == 255).astype(np.uint8))
    x0, y0, x1, y1 = box
    digital = cv2.warpPerspective(source, transform, output_size)
    return digital[y0:y1, x0:x1], retake[y0:y1, x0:x1], box


def save_photo(image, path, max_side, jpeg_quality=None):
    image = image.copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if jpeg_quality is None:
        image.save(path, "PNG", compress_level=1)
    else:
        image.save(path, "JPEG", quality=jpeg_quality, subsampling=0)


def hpatches_transform(archive, source, retake):
    view = PurePosixPath(retake).stem
    member = str(PurePosixPath(source).with_name(f"H_1_{view}"))
    with archive.open(member) as stream:
        return np.loadtxt(stream), member


def build_workload(archive, plan, folder, max_side, jpeg_quality, get_transform=hpatches_transform):
    sources, old_specs = plan
    folder.mkdir()
    references, queries, specs, manifest = [], [], [], []

    def add(image, spec, view="", homography="", box=()):
        path = folder / f"query-{len(queries):04}.jpg"
        save_photo(image, path, max_side, jpeg_quality)
        manifest.append({"query_row": len(queries), "group": spec.group, "kind": spec.kind,
                         "archive_source": spec.source, "view": view, "homography_member": homography,
                         "crop_box_xyxy": " ".join(map(str, box)), "file": path.name})
        queries.append(path)
        specs.append(spec)

    groups = {spec.group: [] for spec in old_specs if spec.kind == "crop"}
    for spec in old_specs:
        if spec.kind == "same_object_retake":
            groups[spec.group].append(spec)
    for target, source in enumerate(sources):
        group = PurePosixPath(source).parent.name
        reference = native_photo(archive.open, source).image
        path = folder / f"ref-{target:04}.png"
        save_photo(reference, path, max_side)
        references.append(path)
        crop = QuerySpec(source, "crop", group, target)
        add(load_query(archive.open, crop).photo.image, crop)
        for retake_spec in groups[group]:
            view = PurePosixPath(retake_spec.source).stem
            transform, homography = get_transform(archive, source, retake_spec.source)
            if transform.shape != (3, 3) or not np.isfinite(transform).all():
                raise ValueError(f"Invalid HPatches transform: {homography}")
            retake = native_photo(archive.open, retake_spec.source).image
            try:
                digital, captured, box = paired_view(np.asarray(reference), np.asarray(retake), transform)
            except ValueError as exc:
                raise ValueError(f"{group}/{view}: {exc}") from exc
            add(Image.fromarray(digital), QuerySpec(source, "digital_view", group, target), view, homography, box)
            add(Image.fromarray(captured), retake_spec, view, homography, box)
    return Workload(references, sources, queries, specs), manifest

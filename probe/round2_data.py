"""Load native-resolution captures for the second-round experiment."""

import io
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from probe_data import IMAGE_EXTENSIONS, Photo, Query, read_photo, split_group_ids


@dataclass(frozen=True)
class QuerySpec:
    source: str
    kind: str
    group: str
    target: int | None


def grouped_paths(root: Path):
    groups = {}
    for group_dir in sorted(root.iterdir()):
        if group_dir.is_dir():
            images = sorted(
                file.relative_to(root).as_posix() for file in group_dir.iterdir()
                if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
            )
            if len(images) >= 2:
                groups[group_dir.name] = images[:3]
    return groups


def hpatches_paths(archive):
    groups = {}
    for filename in archive.namelist():
        path = PurePosixPath(filename)
        if path.parent.name.startswith("v_") and path.name in {"1.ppm", "2.ppm", "6.ppm"}:
            groups.setdefault(path.parent.name, {})[path.name] = filename
    return {key: [views[name] for name in ("1.ppm", "2.ppm", "6.ppm")]
            for key, views in groups.items() if len(views) == 3}


def make_plan(groups, references, other_groups):
    reference_paths = [groups[group][0] for group in references]
    queries = []
    for index, group in enumerate(references):
        queries.extend(QuerySpec(reference_paths[index], kind, group, index) for kind in ("jpeg", "resize", "crop"))
        queries.extend(QuerySpec(path, "same_object_retake", group, None) for path in groups[group][1:])
    for group in other_groups:
        queries.extend(QuerySpec(path, "different_object", group, None) for path in groups[group][:2])
    return reference_paths, queries


def plans(groups, calibration_count, test_count, seed):
    cal_ref, cal_other, test_ref, test_other = split_group_ids(groups, calibration_count, test_count, seed)
    return make_plan(groups, cal_ref, cal_other), make_plan(groups, test_ref, test_other)


def native_photo(open_image, identifier):
    with open_image(identifier) as stream:
        photo = read_photo(stream, identifier, max_side=0)
    if min(photo.image.size) < 32:
        raise ValueError(f"Image {identifier} is too small for the experiment: {photo.image.size}.")
    return photo


def load_query(open_image, spec):
    photo = native_photo(open_image, spec.source)
    image = photo.image
    width, height = image.size
    if spec.kind == "jpeg":
        with io.BytesIO() as buffer:
            image.save(buffer, "JPEG", quality=35)
            buffer.seek(0)
            with Image.open(buffer) as encoded:
                image = encoded.convert("RGB")
    elif spec.kind == "resize":
        image = image.resize((width // 2, height // 2), Image.Resampling.LANCZOS)
    elif spec.kind == "crop":
        image = image.crop((width // 5, height // 10, width, height * 9 // 10))
    suffix = f"#{spec.kind}" if spec.target is not None else ""
    return Query(Photo(photo.identifier + suffix, image), spec.kind, spec.group, spec.target)

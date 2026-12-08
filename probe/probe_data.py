"""Prepare disjoint query/reference groups for the preliminary experiment."""

import io
import random
import re
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps


COIL_URL = "https://www.cs.columbia.edu/CAVE/databases/SLAM_coil-20_coil-100/coil-100/coil-100.zip"
MODEL_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class Photo:
    identifier: str
    image: Image.Image


@dataclass
class Query:
    photo: Photo
    kind: str
    group: str
    target: int | None


def download(url: str, destination: Path) -> Path:
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} to {destination}", flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        partial = Path(directory) / "download"
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "visual-copy-course-probe/1.0"})
            with urllib.request.urlopen(request, timeout=60) as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target)
                expected = source.headers.get("Content-Length")
            if expected is not None and partial.stat().st_size != int(expected):
                raise OSError("incomplete download")
            partial.replace(destination)
        except OSError as error:
            raise OSError(f"{error}. Download {url} and place it at {destination}, then rerun.") from error
    return destination


def read_photo(stream, identifier: str, max_side: int = 960) -> Photo:
    with Image.open(stream) as image:
        upright = ImageOps.exif_transpose(image).convert("RGB")
        if max_side:
            upright.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return Photo(identifier, upright)


def coil_groups(archive: Path) -> dict[str, list[Photo]]:
    groups: dict[str, list[Photo]] = {}
    with zipfile.ZipFile(archive) as images:
        for member in sorted(images.namelist()):
            filename = Path(member).name
            match = re.fullmatch(r"(obj\d+)__(0|5|20)\.png", filename)
            if match:
                with images.open(member) as stream:
                    groups.setdefault(match[1], []).append(read_photo(stream, filename))
    if not groups:
        raise ValueError(f"No COIL-100 views were found in {archive}. Check the archive.")
    return groups


def photo_groups(root: Path) -> dict[str, list[Photo]]:
    if not root.is_dir():
        raise ValueError(f"Photo directory does not exist: {root}")
    groups = {}
    for directory in sorted(root.iterdir()):
        if directory.is_dir():
            paths = sorted(
                path for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if len(paths) >= 2:
                groups[directory.name] = [
                    read_photo(path, path.relative_to(root).as_posix()) for path in paths[:3]
                ]
    return groups


def edits(photo: Photo) -> list[tuple[str, Image.Image]]:
    image = photo.image
    width, height = image.size
    with io.BytesIO() as buffer:
        image.save(buffer, "JPEG", quality=35)
        buffer.seek(0)
        with Image.open(buffer) as jpeg:
            compressed = jpeg.convert("RGB")
    resized = image.resize((max(1, width // 2), max(1, height // 2)), Image.Resampling.LANCZOS)
    cropped = image.crop((width // 5, height // 10, width, height * 9 // 10))
    return [("jpeg", compressed), ("resize", resized), ("crop", cropped)]


def make_split(groups, reference_ids, other_ids):
    references = [groups[group][0] for group in reference_ids]
    queries = []
    for index, group in enumerate(reference_ids):
        original = references[index]
        for kind, variant in edits(original):
            queries.append(Query(Photo(f"{original.identifier}#{kind}", variant), kind, group, index))
        for other_photo in groups[group][1:]:
            queries.append(Query(other_photo, "same_object_retake", group, None))
    for group in other_ids:
        for photo in groups[group][:2]:
            queries.append(Query(photo, "different_object", group, None))
    return references, queries


def split_group_ids(groups, calibration_count: int, test_count: int, seed: int):
    group_ids = sorted(group for group, photos in groups.items() if len(photos) >= 2)
    sizes = (calibration_count, max(1, calibration_count // 2), test_count, max(1, test_count // 2))
    if len(group_ids) < sum(sizes):
        raise ValueError(
            f"Need {sum(sizes)} distinct groups with at least two photos, got {len(group_ids)}. "
            "Use more groups or lower --calibration-groups / --test-groups."
        )
    random.Random(seed).shuffle(group_ids)
    return tuple(
        group_ids[sum(sizes[:index]):sum(sizes[:index + 1])] for index in range(len(sizes))
    )


def prepare_splits(groups, calibration_count: int, test_count: int, seed: int):
    calibration_refs, calibration_others, test_refs, test_others = split_group_ids(
        groups, calibration_count, test_count, seed
    )
    calibration = make_split(groups, calibration_refs, calibration_others)
    test = make_split(groups, test_refs, test_others)
    return calibration, test

"""Create the standing/walking full-image dataset from an extracted VOC export."""

import argparse
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "valid", "test")
SPLIT_NAMES = {
    "train": "train",
    "val": "valid",
    "valid": "valid",
    "validation": "valid",
    "test": "test",
}
CLASSES = ("standing", "walking")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def path_split(path: Path, source_dir: Path) -> str | None:
    try:
        parts = path.relative_to(source_dir).parts[:-1]
    except ValueError:
        return None

    for part in parts:
        split = SPLIT_NAMES.get(part.casefold())
        if split:
            return split
    return None


def read_split_lists(source_dir: Path) -> dict[str, str]:
    assignments: dict[str, str] = {}
    for path in source_dir.rglob("*.txt"):
        parts = [part.casefold() for part in path.parts]
        if len(parts) < 3 or parts[-3:-1] != ["imagesets", "main"]:
            continue

        split_name = SPLIT_NAMES.get(path.stem.casefold())
        if split_name is None:
            continue

        for line in path.read_text(encoding="utf-8-sig").splitlines():
            image_id = line.strip().split()[0] if line.strip() else ""
            if not image_id or image_id.startswith("#"):
                continue
            key = Path(image_id).stem.casefold()
            previous = assignments.get(key)
            if previous is not None and previous != split_name:
                raise ValueError(
                    f"Image ID {image_id!r} appears in multiple split lists "
                    f"({previous} and {split_name})."
                )
            assignments[key] = split_name
    return assignments


def read_annotation(annotation: Path) -> tuple[list[str], str | None]:
    root = ET.parse(annotation).getroot()
    labels = []
    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name and name.strip():
            labels.append(name.strip().casefold())
    filename = root.findtext("filename")
    return labels, filename


def find_image(
    annotation: Path,
    filename: str | None,
    split: str,
    images_by_name: dict[str, list[Path]],
    images_by_stem: dict[str, list[Path]],
    source_dir: Path,
) -> Path:
    names = []
    if filename:
        names.append(Path(filename).name.casefold())
    if annotation.stem.casefold() not in names:
        names.append(annotation.stem.casefold())

    for name in names:
        candidates = images_by_name.get(name, [])
        if not candidates:
            candidates = images_by_stem.get(Path(name).stem.casefold(), [])

        matching_split = [
            path for path in candidates if path_split(path, source_dir) == split
        ]
        if matching_split:
            candidates = matching_split
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(
                f"Multiple source images match {annotation}: "
                + ", ".join(str(path) for path in candidates)
            )

    raise FileNotFoundError(
        f"Could not find the image referenced by {annotation} "
        f"(filename={filename!r})."
    )


def collect_examples(source_dir: Path) -> tuple[list[tuple[str, str, Path]], Counter]:
    split_assignments = read_split_lists(source_dir)
    images = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )
    images_by_name: dict[str, list[Path]] = {}
    images_by_stem: dict[str, list[Path]] = {}
    for image in images:
        images_by_name.setdefault(image.name.casefold(), []).append(image)
        images_by_stem.setdefault(image.stem.casefold(), []).append(image)

    examples = []
    excluded = Counter()
    annotations = sorted(source_dir.rglob("*.xml"))
    if not annotations:
        raise FileNotFoundError(f"No Pascal VOC XML annotations found in {source_dir}")

    for annotation in annotations:
        labels, filename = read_annotation(annotation)
        label_set = set(labels)
        if len(label_set) != 1 or next(iter(label_set), "") not in CLASSES:
            excluded["other, mixed, or missing activity labels"] += 1
            continue

        split_from_directory = path_split(annotation, source_dir)
        image_id = Path(filename).stem.casefold() if filename else annotation.stem.casefold()
        split_from_list = split_assignments.get(image_id)
        if split_from_directory and split_from_list and split_from_directory != split_from_list:
            raise ValueError(
                f"Split folder and ImageSets/Main disagree for {annotation}: "
                f"{split_from_directory} vs {split_from_list}."
            )
        split = split_from_directory or split_from_list
        if split not in SPLITS:
            raise ValueError(
                f"Could not determine train/valid/test split for {annotation}. "
                "Use split-named folders or VOC ImageSets/Main split lists."
            )

        image = find_image(
            annotation,
            filename,
            split,
            images_by_name,
            images_by_stem,
            source_dir,
        )
        examples.append((split, next(iter(label_set)), image))

    counts = Counter((split, label) for split, label, _ in examples)
    missing = [
        f"{split}/{label}"
        for split in SPLITS
        for label in CLASSES
        if counts[(split, label)] == 0
    ]
    if missing:
        raise ValueError(
            "The filtered dataset would have empty class/split folders: "
            + ", ".join(missing)
        )
    return examples, excluded


def create_dataset(
    source_dir: Path,
    output_dir: Path,
) -> None:
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source directory does not exist: {source_dir}")
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Choose a new --output-dir; existing data is never overwritten."
        )
    try:
        output_dir.relative_to(source_dir)
    except ValueError:
        pass
    else:
        raise ValueError(
            "The output directory must be outside the source directory so generated "
            "images are not mistaken for source files."
        )

    examples, excluded = collect_examples(source_dir)
    destinations = [
        Path(split) / label / image.name for split, label, image in examples
    ]
    if len(destinations) != len(set(destinations)):
        raise ValueError("Multiple source images would have the same output filename.")

    output_dir.mkdir(parents=True)
    counts = Counter()
    for split, label, image in examples:
        destination_dir = output_dir / split / label
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / image.name
        shutil.copy2(image, destination)
        counts[(split, label)] += 1

    for split in SPLITS:
        total = sum(counts[(split, label)] for label in CLASSES)
        print(
            f"{split}: standing={counts[(split, 'standing')]}, "
            f"walking={counts[(split, 'walking')]}, total={total}"
        )
    print(f"Created {sum(counts.values())} images in {output_dir}")
    if excluded:
        print(f"Excluded {sum(excluded.values())} annotations with non-target/mixed labels.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter an extracted Pascal VOC dataset to standing/walking full images "
            "while preserving its train/validation/test splits."
        )
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Extracted VOC dataset directory containing XML annotations and images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "dataset_voc_filtered",
        help="Output directory (must not already exist).",
    )
    args = parser.parse_args()
    create_dataset(args.source_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()

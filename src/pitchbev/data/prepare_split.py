"""Prepare official split folders without mixing train/validation examples."""

import argparse
import json
from pathlib import Path

from pitchbev.data.prepare_preview import prepare, sha256


def prepare_split(source, out, split, validation_source=None, count=10, line_width=4):
    source, out = Path(source).resolve(), Path(out).resolve()
    # Explicit folder identity prevents accidentally passing ../valid as train.
    if source.name != split:
        raise ValueError(f"Expected an extracted official '{split}' directory, got {source}")
    if not source.is_dir():
        raise ValueError(f"Official {split} split is not available at {source}; extract it separately first")
    if split not in out.parts:
        raise ValueError(f"Output path must contain a '{split}' component")
    separation = {"split": split, "source": str(source)}
    if split == "train":
        if validation_source is None:
            raise ValueError("Training preparation requires --validation-source for leakage checks")
        validation_source = Path(validation_source).resolve()
        if validation_source.name != "valid" or not validation_source.is_dir():
            raise ValueError("validation-source must be the separate extracted valid directory")
        if (source == validation_source or source in validation_source.parents
                or validation_source in source.parents):
            raise ValueError("Train and validation sources must be separate directories")
        if out == validation_source or validation_source in out.parents:
            raise ValueError("Output cannot be inside the validation source")
        valid_hashes = {sha256(p) for p in validation_source.glob("*.jpg")}
        if not valid_hashes:
            raise ValueError("No validation images available for leakage check")
        # Check the entire train source, even when only generating ten masks.
        train_images = sorted(source.glob("*.jpg"))
        duplicates = [p.name for p in train_images if sha256(p) in valid_hashes]
        if duplicates:
            raise ValueError(f"Exact train/validation image duplicates: {duplicates}")
        separation.update({"validation_source": str(validation_source),
                           "validation_image_count": len(list(validation_source.glob('*.jpg'))),
                           "train_image_count": len(train_images),
                           "exact_duplicate_images": [],
                           "limitation": "Byte hashes detect exact duplicates, not re-encoded frames or shared matches. Folder naming does not certify archive provenance."})
    manifest = prepare(source, out, count, line_width, split=split)
    manifest["split_separation"] = separation
    manifest["implementation_sha256"]["prepare_split.py"] = sha256(Path(__file__))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], required=True)
    parser.add_argument("--validation-source", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--count", type=int, default=10)
    group.add_argument("--all", action="store_true", help="Process the full selected split")
    parser.add_argument("--line-width", type=int, default=4)
    args = parser.parse_args()
    prepare_split(args.source, args.out, args.split, args.validation_source,
                  None if args.all else args.count, args.line_width)


if __name__ == "__main__":
    main()

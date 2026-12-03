"""Run with: python -m pitchbev.data.prepare_preview --help."""

import argparse
import colorsys
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import PIL
from PIL import Image, ImageDraw

from pitchbev.classes import CLASS_NAMES, GOAL_CLASSES, NUM_CLASSES
from pitchbev.data.rasterize import rasterize_with_report


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def palette():
    return [(0, 0, 0)] + [
        tuple(round(c * 255) for c in colorsys.hsv_to_rgb(i * 0.61803398875 % 1, .7, 1))
        for i in range(1, NUM_CLASSES)
    ]


def prepare(source, out, count=10, line_width=4, split="valid"):
    if split not in {"train", "valid", "test"}:
        raise ValueError("split must be train, valid or test")
    source, out = Path(source).resolve(), Path(out).resolve()
    if not source.is_dir():
        raise ValueError(f"Missing source directory: {source}")
    if out == source or source in out.parents:
        raise ValueError("Output must be outside the source dataset")
    if count is not None and count < 1:
        raise ValueError("count must be positive")
    images = {p.stem: p for p in source.glob("*.jpg")}
    metadata_names = {"match_info", "per_match_info"}
    annotations = {p.stem: p for p in source.glob("*.json") if p.stem not in metadata_names}
    pairing = {"image_count": len(images), "annotation_count": len(annotations),
               "images_without_json": sorted(images.keys() - annotations.keys()),
               "json_without_images": sorted(annotations.keys() - images.keys()),
               "excluded_metadata": sorted(p.name for p in source.glob("*.json")
                                           if p.stem in metadata_names)}
    if pairing["images_without_json"] or pairing["json_without_images"]:
        raise ValueError(f"Unmatched dataset files: {pairing}")
    stems = sorted(images.keys() & annotations.keys())
    if count is not None:
        stems = stems[:count]
    if not stems or (count is not None and len(stems) != count):
        raise ValueError(f"Need {count} pairs, found {len(stems)}")
    if out.exists():
        raise ValueError(f"Output already exists; choose a fresh directory: {out}")
    # Validate all selected annotations before creating outputs.
    prepared = []
    for stem in stems:
        photo_path, json_path = images[stem], annotations[stem]
        hashes = {"image": sha256(photo_path), "annotation": sha256(json_path)}
        with Image.open(photo_path) as image:
            photo = image.convert("RGB")
        w, h = photo.size
        annotation = json.loads(json_path.read_text())
        mask, details = rasterize_with_report(annotation, h, w, line_width)
        assert mask.shape == (h, w) and mask.dtype == np.uint8
        assert set(np.unique(mask)) <= set(range(NUM_CLASSES))
        details.update({"stem": stem, "width": w, "height": h,
                        "source_image": str(photo_path), "source_annotation": str(json_path),
                        "source_sha256": hashes,
                        "class_pixel_counts": {str(int(k)): int(v) for k, v in
                                               zip(*np.unique(mask, return_counts=True))}})
        prepared.append(details)
    out.mkdir(parents=True)
    colors = np.array(palette(), dtype=np.uint8)
    sheet = Image.new("RGB", (960, min(len(stems), 10) * 210), "white")
    sheet_draw = ImageDraw.Draw(sheet)
    records = []
    for index, details in enumerate(prepared):
        stem = details["stem"]
        with Image.open(details["source_image"]) as image:
            photo = image.convert("RGB")
        annotation = json.loads(Path(details["source_annotation"]).read_text())
        mask, _ = rasterize_with_report(annotation, photo.height, photo.width, line_width)
        color = Image.fromarray(colors[mask])
        overlay = Image.blend(photo, color, .75)
        overlay.paste(photo, mask=Image.fromarray(np.where(mask == 0, 255, 0).astype(np.uint8)))
        files = {"mask_ids": Image.fromarray(mask), "mask_colors": color, "overlay": overlay}
        details["outputs"] = {}
        for suffix, image in files.items():
            name = f"{stem}_{suffix}.png"
            image.save(out / name)
            with Image.open(out / name) as saved:
                assert saved.size == photo.size
                if suffix == "mask_ids":
                    assert saved.mode == "L" and np.array_equal(np.asarray(saved), mask)
            details["outputs"][suffix] = {"file": name, "sha256": sha256(out / name)}
        assert sha256(Path(details["source_image"])) == details["source_sha256"]["image"]
        assert sha256(Path(details["source_annotation"])) == details["source_sha256"]["annotation"]
        y = index * 210
        for column, (title, image) in enumerate((("Original", photo), ("Overlay", overlay), ("Class mask", color))):
            if index >= 10:
                break
            sheet_draw.text((column * 320 + 5, y + 4),
                            f"{stem} {title} | REVIEW QA" if details["review_required"]
                            else f"{stem} {title}", fill="black")
            thumb = image.copy()
            thumb.thumbnail((320, 180))
            sheet.paste(thumb, (column * 320, y + 25))
        records.append(details)
    sheet.save(out / "contact_sheet.jpg", quality=95)
    legend = Image.new("RGB", (650, NUM_CLASSES * 24 + 30), "white")
    draw = ImageDraw.Draw(legend)
    draw.text((10, 5), "Fixed project class IDs (Goal classes excluded from ground homography)", fill="black")
    for cid, (name, color) in enumerate(zip(CLASS_NAMES, colors)):
        y = 30 + cid * 24
        draw.rectangle((10, y, 35, y + 16), fill=tuple(map(int, color)))
        draw.text((45, y), f"{cid}: {name}" + (" [above ground]" if name in GOAL_CLASSES else ""), fill="black")
    legend.save(out / "legend.png")
    root = Path(__file__).resolve().parents[3]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              capture_output=True, text=True, check=True).stdout.strip()
    manifest = {"purpose": f"{split} annotation preparation only; no model training or split reassignment",
                "split": split, "contact_sheet_samples": stems[:10],
                "repository_head": revision,
                "implementation_sha256": {name: sha256(Path(__file__).with_name(name))
                                          for name in ("rasterize.py", "prepare_preview.py")},
                "classes_sha256": sha256(Path(__file__).parents[1] / "classes.py"),
                "versions": {"python": platform.python_version(), "pillow": PIL.__version__, "numpy": np.__version__},
                "source": str(source), "selection": "first count lexicographically sorted stems",
                "count": len(stems), "line_width_pixels": line_width,
                "coordinate_rule": "round(x*width), round(y*height), clipped at width-1/height-1",
                "intersection_rule": "higher class ID overwrites lower class ID",
                "circle_policy": "open MST path; supplied-order fallback if branched; split same-border edges longer than 1px; ALL circles require review",
                "vertex_policy": "explicit filled vertex disks to prevent even-width stroke holes",
                "coordinate_tolerance": "Allow up to 2 pixels outside image, capped at 0.005 normalized; clip to image boundary, log raw values and flag sample",
                "pairing": pairing, "classes": dict(enumerate(CLASS_NAMES)),
                "colors": palette(), "samples": records,
                "checks": "source hashes unchanged, PNG dimensions, uint8 mask, legal IDs and PNG roundtrip passed"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "class_ids.json").write_text(json.dumps(dict(enumerate(CLASS_NAMES)), indent=2) + "\n")
    review = [f"{r['stem']}: " + "; ".join(
                  [f"{c['class']} ({c['method']})" for c in r["circles"]] +
                  ([f"{len(r['clipped_annotation_points'])} out-of-bounds annotation endpoints clipped"]
                   if r['clipped_annotation_points'] else []))
              for r in records if r["review_required"]]
    (out / "REVIEW_REQUIRED.txt").write_text(
        "Provisional inspection masks. Do not treat circle topology as validated.\n"
        "Inspect overlays against photos; no arc is automatically closed.\n\n" + "\n".join(review) + "\n")
    print(f"Created {len(records)} previews in {out}")
    print(f"Checks passed. {len(review)} samples require QA review. See manifest.json.")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--line-width", type=int, default=4)
    args = parser.parse_args()
    prepare(args.source, args.out, args.count, args.line_width)


if __name__ == "__main__":
    main()

"""Create point-indexed photo/mask evidence and audit stored circle masks."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pitchbev.classes import CLASS_TO_ID
from pitchbev.data.prepare_preview import sha256
from pitchbev.data.rasterize import rasterize_with_report


def review(preview, out, baseline=None):
    preview, out = Path(preview).resolve(), Path(out).resolve()
    manifest = json.loads((preview / "manifest.json").read_text())
    if out.exists():
        raise ValueError("Choose a fresh review output directory")
    out.mkdir(parents=True)
    records = []
    for sample in manifest["samples"]:
        stem = sample["stem"]
        source = Path(sample["source_image"])
        annotation_path = Path(sample["source_annotation"])
        if (sha256(source) != sample["source_sha256"]["image"] or
                sha256(annotation_path) != sample["source_sha256"]["annotation"]):
            raise ValueError(f"Source changed: {stem}")
        annotation = json.loads(annotation_path.read_text())
        with Image.open(source) as image:
            photo = image.convert("RGB")
        mask_path = preview / f"{stem}_mask_ids.png"
        if sha256(mask_path) != sample["outputs"]["mask_ids"]["sha256"]:
            raise ValueError(f"Saved mask changed: {stem}")
        mask = np.array(Image.open(mask_path))
        expected, report = rasterize_with_report(annotation, photo.height, photo.width,
                                                 manifest["line_width_pixels"])
        if not np.array_equal(mask, expected):
            raise ValueError(f"Mask does not match current rasterizer: {stem}")
        for circle in report["circles"]:
            name, cid = circle["class"], CLASS_TO_ID[circle["class"]]
            raw = [(min(photo.width - 1, round(p["x"] * photo.width)),
                    min(photo.height - 1, round(p["y"] * photo.height)))
                   for p in annotation[name]]
            points = [tuple(p) for p in circle["ordered_pixels"]]
            isolated, _ = rasterize_with_report({name: annotation[name]}, photo.height,
                                                photo.width, manifest["line_width_pixels"])
            overwritten = (isolated == cid) & (mask != cid)
            bad = overwritten & (mask <= cid)
            if bad.any():
                raise ValueError(f"Unexpected missing circle pixels: {stem} {name}")
            markers = photo.copy()
            draw = ImageDraw.Draw(markers)
            for i, (x, y) in enumerate(raw):
                draw.ellipse((x-3, y-3, x+3, y+3), fill="red")
                draw.text((x+4, y-12), str(i), fill="yellow", stroke_width=1, stroke_fill="black")
            def overlay(ids):
                arr = np.array(photo)
                arr[ids == cid] = [255, 0, 255]
                return Image.fromarray(arr)
            columns = [("Photo", photo), ("JSON indexes", markers)]
            baseline_points_missing = []
            if baseline:
                old = np.array(Image.open(Path(baseline) / mask_path.name))
                columns.append(("Previous mask", overlay(old)))
                baseline_points_missing = [i for i, (x, y) in enumerate(raw) if old[y, x] != cid]
            columns.append((f"Reviewed mask ID {cid}", overlay(mask)))
            box = (max(0, min(x for x, y in raw)-45), max(0, min(y for x, y in raw)-45),
                   min(photo.width, max(x for x, y in raw)+46),
                   min(photo.height, max(y for x, y in raw)+46))
            w, h = box[2]-box[0], box[3]-box[1]
            scale = max(1, min(3, 240 // w))
            cw, ch = max(320, w * scale), h * scale
            panel = Image.new("RGB", (cw * len(columns), ch + 55), "white")
            draw = ImageDraw.Draw(panel)
            for i, (label, im) in enumerate(columns):
                crop = im.crop(box).resize((w * scale, h * scale), Image.Resampling.NEAREST)
                panel.paste(crop, (i*cw, 55))
                draw.text((i*cw+5, 5), f"{stem} {name}", fill="black")
                draw.text((i*cw+5, 25), label, fill="black")
            filename = f"{stem}_{name.replace(' ', '_')}.png"
            panel.save(out / filename)
            records.append({"stem": stem, "class": name, "class_id": cid,
                            "raw_point_count": len(raw), "unique_pixel_points": len(set(raw)),
                            "order_raw_indexes": [raw.index(p) for p in points],
                            "all_distinct_points_used_once": len(points) == len(set(raw)) and set(points) == set(raw),
                            "boundary_break_after_indices": circle["boundary_break_after_indices"],
                            "raw_points_missing_class_in_baseline": baseline_points_missing,
                            "raw_points_missing_class_now": [i for i, (x, y) in enumerate(raw) if mask[y, x] != cid],
                            "pixels_overwritten_by_higher_id": int(overwritten.sum()),
                            "unexpected_missing_pixels": int(bad.sum()),
                            "evidence": filename, "review_required": True})
    (out / "audit.json").write_text(json.dumps({"preview": str(preview),
        "baseline": str(baseline) if baseline else None,
        "implementation_sha256": sha256(Path(__file__)), "circles": records}, indent=2) + "\n")
    print(f"Audited {len(records)} circles; point-indexed evidence saved to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    review(args.preview, args.out, args.baseline)

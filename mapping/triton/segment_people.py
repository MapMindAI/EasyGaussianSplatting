#!/usr/bin/env python3
"""Segment people and sky in a workspace's image records and write gsplat training masks.

Reads <records_dir>/images/ and writes each image's mask, under its image's
name, into the Segmentation records under <records_dir>/segmentations/
(mapping/image_records.py). Masks are white where gsplat should supervise
training and black over enabled classes. --mask-people and --mask-sky
independently enable torchvision's COCO-trained Mask R-CNN and the U²-Net sky
model at models/skyseg.onnx (see mapping/sky_segmentation/), both run locally.
Both default to enabled. Images that already have a mask are skipped.

--debug-dir additionally writes, per image, "<image_name>.png" with people in
red and sky in magenta washed over the image they came from.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from common.record.face_records import FaceRecordWriter
from mapping.image_records import (
    SEGMENTATIONS,
    decode,
    image_records,
    segmentation_message,
    segmentation_records,
)


def dilate(mask, radius):
    """Grow a bool mask by `radius` pixels."""
    if radius <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def training_mask(blocked):
    """255 where training should look, 0 over the blocked (person or sky) pixels."""
    return np.where(blocked, np.uint8(0), np.uint8(255))


def mask_overlay(image, people, sky, alpha=0.5):
    """`image` with detected people washed red and sky magenta."""
    colours = np.zeros_like(image)
    colours[sky] = (255, 0, 255)
    colours[people] = (0, 0, 255)
    return cv2.addWeighted(image, 1.0 - alpha, colours, alpha, 0.0)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records_dir", type=Path, help="a workspace's records/")
    parser.add_argument(
        "--dilation", type=int, default=1, help="pixels to grow each person mask by"
    )
    parser.add_argument(
        "--mask-people",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mask people with Mask R-CNN",
    )
    parser.add_argument(
        "--mask-sky",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mask sky with U²-Net",
    )
    parser.add_argument(
        "--num-threads", type=int, default=4, help="worker threads running inference"
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="also write the masked people and sky overlaid on each image here",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(arguments)

    if not (args.mask_people or args.mask_sky):
        print("People and sky masking disabled; skipping segmentation")
        return

    images = image_records(args.records_dir)
    names = sorted(images.names())
    if not names:
        raise SystemExit(f"No image records found in {args.records_dir}")
    mask_dir = args.records_dir / SEGMENTATIONS
    done = set()
    if not args.overwrite:
        with segmentation_records(args.records_dir) as existing:
            done = set(existing.names())
    pending_names = [name for name in names if name not in done]
    if not pending_names:
        print(f"Masks already exist in {mask_dir}; skipping segmentation")
        return

    # Deferred so a run with nothing to do never loads either model.
    from common.progress import map_with_progress

    person_segmenter = None
    if args.mask_people:
        from mapping.triton.people import PersonSegmenter

        person_segmenter = PersonSegmenter()
    sky_segmenter = None
    if args.mask_sky:
        from mapping.sky_segmentation.sky_segmenter import SkySegmenter

        sky_segmenter = SkySegmenter()

    def segment(name):
        """One image's Segmentation, or None when its image is unreadable, and
        whether it blocked anything and had sky."""
        image = decode(images.read(name))
        if image is None:
            print(f"Skipping unreadable image: {name}", flush=True)
            return None, False, False

        people = np.zeros(image.shape[:2], dtype=bool)
        if person_segmenter is not None:
            people = dilate(person_segmenter.mask(image), args.dilation)
        sky = np.zeros(image.shape[:2], dtype=bool)
        if sky_segmenter is not None:
            sky = sky_segmenter.mask(image)
        blocked = people | sky
        if args.debug_dir is not None:
            debug_path = args.debug_dir / f"{name}.png"
            debug_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_path), mask_overlay(image, people, sky))
        return segmentation_message(training_mask(blocked)), bool(blocked.any()), bool(sky.any())

    masked_images = 0
    sky_images = 0
    # Written on this thread, as each face's record takes one writer.
    with FaceRecordWriter(mask_dir, resume=not args.overwrite) as writer:
        for name, (segmentation, blocked_any, sky_any) in zip(pending_names, map_with_progress(
            segment, pending_names, "Segmenting", args.num_threads
        )):
            if segmentation is not None:
                writer.write(name, segmentation)
            masked_images += blocked_any
            sky_images += sky_any

    sky_note = "" if args.mask_sky else ", sky skipped"
    print(
        f"Masks written to {mask_dir} "
        f"({masked_images} images masked, {sky_images} contain sky{sky_note})"
    )
    if args.debug_dir is not None:
        print(f"Overlays written to {args.debug_dir}")


if __name__ == "__main__":
    main()

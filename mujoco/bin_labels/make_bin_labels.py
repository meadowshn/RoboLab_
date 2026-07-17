#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the text-label textures for the four compartments of bin2 in the
MuJoCo tool-sorting scene.

Each compartment of the right bin gets a thin plate geom whose material carries
one of these textures, so the tool name is readable from the agentview camera
(MuJoCo has no scene-graph text primitive -- text has to be baked into an image).

Usage: make_bin_labels.py [--out textures]
"""
import argparse
import os

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# compartment index -> label text. Must stay in sync with QUADRANT_TO_TOOL in
# the env module; the label is what a camera/VLM policy reads, the mapping is
# what the success check uses.
LABELS = {
    0: "HAMMER",
    1: "DRILL",
    2: "ROUND NUT",
    3: "CLAMP",
}

SIZE = 256
BG = (238, 238, 238)
FG = (20, 20, 20)
BORDER = (40, 40, 40)


def render_label(text, size=SIZE):
    img = Image.new("RGB", (size, size), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, size - 1, size - 1], outline=BORDER, width=max(2, size // 64))

    words = text.split()
    # Shrink until the widest line fits with a margin, so "ROUND NUT" and
    # "DRILL" end up visually consistent.
    margin = size * 0.12
    font_size = size // 3
    while font_size > 8:
        font = ImageFont.truetype(FONT_PATH, font_size)
        boxes = [draw.textbbox((0, 0), w, font=font) for w in words]
        widest = max(b[2] - b[0] for b in boxes)
        spacing = font_size * 0.25
        block_h = sum(b[3] - b[1] for b in boxes) + spacing * (len(words) - 1)
        if widest <= size - 2 * margin and block_h <= size - 2 * margin:
            break
        font_size -= 2

    # Center on the ink extents (bbox[1] is the top bearing, which varies per
    # word); anything measured from the origin drifts the block upward.
    boxes = [draw.textbbox((0, 0), w, font=font) for w in words]
    spacing = font_size * 0.25
    block_h = sum(b[3] - b[1] for b in boxes) + spacing * (len(words) - 1)
    y = (size - block_h) / 2
    for word, box in zip(words, boxes):
        draw.text(((size - (box[2] - box[0])) / 2 - box[0], y - box[1]), word, font=font, fill=FG)
        y += (box[3] - box[1]) + spacing
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "textures"))
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for idx, text in LABELS.items():
        name = text.lower().replace(" ", "_")
        path = os.path.join(args.out, f"bin2_{idx}_{name}.png")
        render_label(text).save(path)
        print(f"compartment {idx}: {text!r} -> {path}")


if __name__ == "__main__":
    main()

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


def render_label(text, size=SIZE, height=None):
    """Render one label. Square by default; pass ``height`` for a non-square
    plate (the USD scene's compartments are 1.67:1, and stretching a square
    texture across one visibly distorts the text)."""
    width = size
    height = width if height is None else height
    img = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width - 1, height - 1], outline=BORDER, width=max(2, min(width, height) // 64))

    words = text.split()
    # Shrink until the widest line fits with a margin, so "ROUND NUT" and
    # "DRILL" end up visually consistent.
    short = min(width, height)
    margin = short * 0.12
    font_size = short // 3
    while font_size > 8:
        font = ImageFont.truetype(FONT_PATH, font_size)
        boxes = [draw.textbbox((0, 0), w, font=font) for w in words]
        widest = max(b[2] - b[0] for b in boxes)
        spacing = font_size * 0.25
        block_h = sum(b[3] - b[1] for b in boxes) + spacing * (len(words) - 1)
        if widest <= width - 2 * margin and block_h <= height - 2 * margin:
            break
        font_size -= 2

    # Center on the ink extents (bbox[1] is the top bearing, which varies per
    # word); anything measured from the origin drifts the block upward.
    boxes = [draw.textbbox((0, 0), w, font=font) for w in words]
    spacing = font_size * 0.25
    block_h = sum(b[3] - b[1] for b in boxes) + spacing * (len(words) - 1)
    y = (height - block_h) / 2
    for word, box in zip(words, boxes):
        draw.text(((width - (box[2] - box[0])) / 2 - box[0], y - box[1]), word, font=font, fill=FG)
        y += (box[3] - box[1]) + spacing
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "textures"))
    p.add_argument("--width", type=int, default=SIZE, help="texture width in px")
    p.add_argument("--height", type=int, default=None,
                   help="texture height in px (default: square). Use a non-square size to "
                        "match a non-square compartment, e.g. --width 512 --height 306 for "
                        "the USD scene's 1.67:1 compartments.")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for idx, text in LABELS.items():
        name = text.lower().replace(" ", "_")
        path = os.path.join(args.out, f"bin2_{idx}_{name}.png")
        render_label(text, size=args.width, height=args.height).save(path)
        print(f"compartment {idx}: {text!r} -> {path}")


if __name__ == "__main__":
    main()

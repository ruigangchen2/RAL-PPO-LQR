"""Pillow canvas and fonts for the Corner Jump figure."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache
def font(size):
    for face in ("/System/Library/Fonts/Supplemental/Arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Canvas:
    def text(self, position, label, size=37, color="#232a31", anchor="lm"):
        self.draw.text(tuple(position), label, font=font(size), fill=color, anchor=anchor)

    def rotated_text(self, position, label, angle, size=46):
        left, _, right, bottom = font(size).getbbox(label)
        layer = Image.new("RGBA", (right-left+16, bottom+16))
        ImageDraw.Draw(layer).text((8, 2), label, font=font(size), fill="#232a31")
        layer = layer.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        x, y = position - np.array(layer.size) / 2
        self.image.paste(layer, (round(x), round(y)), layer)

    def line(self, positions, color, width=3):
        self.draw.line([tuple(point) for point in positions], fill=color, width=width, joint="curve")

    def polygon(self, positions, color, outline=None):
        self.draw.polygon([tuple(point) for point in positions], fill=color, outline=outline)

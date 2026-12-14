"""The kit picture for the Excel report (design/19): the visible part of the picture
with every section boxed and numbered. The figures stay in the sheet beside it."""
from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

MARK = (255, 79, 216)                  # same pink as the dashboard map


def numbered_picture(path: Path, view: Sequence[float], sections: Sequence[Mapping], width: int = 960) -> bytes:
    """PNG bytes. Boxes and `view` are [x, y, w, h] as shares of the whole picture;
    the number on a box is the position of its section in `sections`, from 1."""
    with Image.open(path) as source:
        picture = source.convert("RGB")
    vx, vy, vw, vh = view
    full_w, full_h = picture.size
    picture = picture.crop((round(vx * full_w), round(vy * full_h),
                            round((vx + vw) * full_w), round((vy + vh) * full_h)))
    scale = width / picture.width
    picture = picture.resize((width, round(picture.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(picture)
    size = max(11, width // 60)
    font = ImageFont.load_default(size)
    for number, section in enumerate(sections, start=1):
        x, y, w, h = section["box"]
        left, top = (x - vx) / vw * picture.width, (y - vy) / vh * picture.height
        right, bottom = left + w / vw * picture.width, top + h / vh * picture.height
        draw.rectangle((left, top, right, bottom), outline=MARK, width=2)
        label = str(number)
        label_w = draw.textlength(label, font=font) + 8
        tag_top = max(0, top - size - 4)
        draw.rectangle((left, tag_top, left + label_w, tag_top + size + 4), fill=MARK)
        draw.text((left + 4, tag_top + 1), label, fill=(0, 0, 0), font=font)
    out = io.BytesIO()
    picture.save(out, "PNG")
    return out.getvalue()

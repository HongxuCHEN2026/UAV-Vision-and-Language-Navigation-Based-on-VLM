"""Pixel-preserving camera guides shared by replay and live simulation."""
from copy import deepcopy
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

MARGIN = 32


def coordinate_figure(raw, guides):
    photo = Image.open(io.BytesIO(raw)).convert("RGB")
    width, height = photo.size
    if photo.size not in ((160, 120), (320, 240)):
        raise ValueError("expected 160x120 or 320x240 source image")
    step = width // 8
    figure = Image.new("RGB", (width + 64, height + 64), "white")
    figure.paste(photo, (MARGIN, MARGIN))
    draw = ImageDraw.Draw(figure)
    draw.rectangle((31, 31, width + 32, height + 32), outline="black")
    if guides:
        font = ImageFont.load_default()
        def label(text, x, y):
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            draw.text((x - (right - left) / 2 - left, y - (bottom - top) / 2 - top),
                      text, fill="black", font=font)
        for i in range(8):
            label(f"C{i+1}", MARGIN + (i + .5) * step, 14)
            label(f"C{i+1}", MARGIN + (i + .5) * step, height + 49)
        for i in range(6):
            label(f"R{i+1}", 14, MARGIN + (i + .5) * step)
            label(f"R{i+1}", width + 49, MARGIN + (i + .5) * step)
        for i in range(9):
            x = MARGIN + i * step
            draw.line((x, 25, x, 30), fill="black")
            draw.line((x, height + 33, x, height + 38), fill="black")
        for i in range(7):
            y = MARGIN + i * step
            draw.line((25, y, 30, y), fill="black")
            draw.line((width + 33, y, width + 38, y), fill="black")
    if not np.array_equal(np.asarray(photo), np.asarray(figure)[32:height+32, 32:width+32]):
        raise ValueError("coordinate figure changed source pixels")
    out = io.BytesIO(); figure.save(out, format="PNG")
    return out.getvalue()


def format_case(case, indexed, size=(160, 120)):
    if tuple(size) not in ((160, 120), (320, 240)):
        raise ValueError("expected 160x120 or 320x240 layout")
    width, height = size
    step = width // 8
    result = deepcopy(case)
    state = result["state"]
    if "question" in state:
        state["question"] = state["question"].replace("Divide the image into", "Divide the camera photograph into")
    state["image_layout"] = {
        "canvas_pixels": [width + 64, height + 64], "camera_photo_xywh_pixels": [32, 32, width, height],
        "meaning": f"Only the central camera photograph is divided into 6 equal rows and 8 equal columns. Exclude the white margin. Rows R1-R6 run top to bottom; columns C1-C8 left to right. Each cell is {step}x{step} camera pixels. R4C3 means row 4, column 3. Coordinate guides, if present, are outside the photograph."}
    if "image_aligned_depth_m" in state:
        state["depth_semantics"] = (
            "Values are meters for image-aligned cells. Each recorded cell is the 10th percentile "
            f"of finite depths above 0.08 m in its {step}x{step} pixel patch, rounded to 0.1 m. A patch may "
            "contain multiple surfaces; its value is not an exact object distance. Null means no "
            "valid depth, never zero or clear space. Nested row arrays and explicit RrCc keys use "
            "the same cell coordinates. Do not substitute another cell's depth for the target's.")
        if indexed:
            grid = state["image_aligned_depth_m"]["rows_top_to_bottom"]
            if len(grid) != 6 or any(len(row) != 8 for row in grid):
                raise ValueError("expected 6x8 depth grid")
            state["image_aligned_depth_m"] = {"rows": 6, "columns": 8, "cells": {
                f"R{r+1}C{c+1}": value for r, row in enumerate(grid) for c, value in enumerate(row)}}
    return result

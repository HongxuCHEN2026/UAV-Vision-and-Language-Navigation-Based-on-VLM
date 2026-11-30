"""Label six posed RGB views and project level-flight navigation candidates."""

import io
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HEADINGS = (0, 60, 120, 180, 240, 300)
CAMERA_FOV = 1.25
CAMERA_FORWARD_M = .22
CAMERA_UP_M = .06
MAX_PATCH_SPREAD_M = .50
TILE_WIDTH, TILE_HEIGHT = 240, 180
VIEW_HEADER_HEIGHT = 20
PANORAMA_WIDTH, PANORAMA_HEIGHT = 3 * TILE_WIDTH, 2 * TILE_HEIGHT
WAYPOINT_MARKERS = "abcdefghi"
WAYPOINT_GUTTER_PX = 12


def yaw_offset(yaw, reference):
    return math.degrees(math.remainder(yaw - reference, math.tau))


def covers_circle(yaws):
    if len(yaws) != len(HEADINGS):
        return False
    angles = sorted(yaw % math.tau for yaw in yaws)
    return max(b - a for a, b in zip(angles, angles[1:] + [angles[0] + math.tau])) <= CAMERA_FOV


def verified_step(clearance, maximum, buffer, *, minimum=.20):
    # Leave extra room for depth and pose variation between the check and motion.
    distance = min(maximum, clearance - buffer - .05)
    return distance if distance >= minimum else 0.


def _depth_patch(depth, x, y):
    return depth[y-5:y+6, x-5:x+6]


def patch_range(depth, x, y):
    patch = _depth_patch(depth, x, y)
    valid = patch[np.isfinite(patch) & (patch > .08) & (patch < 8.)]
    if patch.size != 121 or valid.size < .8 * patch.size:
        return None
    lo, mid, hi = np.percentile(valid, (10, 50, 90))
    return float(mid) if hi-lo <= MAX_PATCH_SPREAD_M else None


def candidate_depth(depth, x, corridor, minimum_clearance, minimum_depth):
    height, width = depth.shape
    patch = depth[height * 42 // 100:height * 58 // 100,
                  max(0, x - width // 14):min(width, x + width // 14)]
    finite = patch[np.isfinite(patch)]
    if corridor < minimum_clearance or not finite.size or (patch < minimum_depth).any():
        return None
    return float(np.mean(finite, dtype=np.float64))


def add_waypoint_markers(raw):
    source = Image.open(io.BytesIO(raw))
    gutter = WAYPOINT_GUTTER_PX
    canvas = Image.new("RGB", (PANORAMA_WIDTH + 2 * gutter, PANORAMA_HEIGHT + gutter), "#101914")
    draw = ImageDraw.Draw(canvas)
    font = _label_font()
    image_height = TILE_HEIGHT - VIEW_HEADER_HEIGHT
    points = {}
    for index in range(len(HEADINGS)):
        tile_row, tile_col = divmod(index, 3)
        x0, y0 = tile_col * TILE_WIDTH, tile_row * TILE_HEIGHT
        tile_x, tile_y = x0 + tile_col * gutter, y0 + tile_row * gutter
        canvas.paste(source.crop((x0, y0, x0 + TILE_WIDTH, y0 + TILE_HEIGHT)), (tile_x, tile_y))
        for cell, marker in enumerate(WAYPOINT_MARKERS):
            row, col = divmod(cell, 3)
            x = tile_x + (2 * col + 1) * TILE_WIDTH // 6
            y = tile_y + VIEW_HEADER_HEIGHT + (2 * row + 1) * image_height // 6
            points[f"{index + 1}{marker}"] = {"view": index + 1, "marker": marker, "point_px": [x, y]}
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="white", outline="#14231d")
            draw.rounded_rectangle((x + 6, y - 9, x + 22, y + 9), radius=3, fill="#14231d", outline="white")
            draw.text((x + 14, y), marker, anchor="mm", font=font, fill="white")
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue(), points


def project_waypoint(pixel, views, reference, clearance, *, gutter=0):
    x, y = pixel
    col, local_x = divmod(x, TILE_WIDTH + gutter)
    row, local_y = divmod(y, TILE_HEIGHT + gutter)
    if not (0 <= col < 3 and 0 <= row < 2 and local_x < TILE_WIDTH and VIEW_HEADER_HEIGHT <= local_y < TILE_HEIGHT):
        return None
    index = row * 3 + col
    view = views[index]
    height, width = view["depth"].shape
    native_x = (local_x + .5) * width / TILE_WIDTH
    native_y = (local_y + .5) * height / TILE_HEIGHT
    focal = width / (2 * math.tan(CAMERA_FOV / 2))
    yaw = view["yaw"]
    depth = patch_range(view["depth"], int(native_x), int(native_y))
    point = {"point_px": pixel, "view": index + 1, "depth_m": depth, "waypoint_ned_m": None}
    if depth is None:
        patch = _depth_patch(view["depth"], int(native_x), int(native_y))
        if patch.size == 121 and np.isposinf(patch).all():
            ray_yaw = math.remainder(yaw + math.atan((native_x - width / 2) / focal), math.tau)
            return {**point, "direction_only": True, "yaw_rad": ray_yaw,
                    "angle_deg": yaw_offset(ray_yaw, reference)}
        return point
    forward = depth + CAMERA_FORWARD_M
    right = depth * (native_x - width / 2) / focal
    down = depth * (native_y - height / 2) / focal - CAMERA_UP_M
    c, s = math.cos(yaw), math.sin(yaw)
    n, e, d = view["position"]
    angle = math.atan2(right, forward)
    return {**point, "waypoint_ned_m": [n + forward * c - right * s, e + forward * s + right * c, d + down],
            "angle_deg": yaw_offset(yaw + angle, reference),
            "clearance_m": clearance(view["depth"], math.degrees(angle))}


def _label_font():
    try:
        return ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        return ImageFont.load_default()


def compose(views, reference, clearance, minimum_clearance, minimum_depth, *, show_waypoints=True):
    """Return the scorer image and candidates for the marked mode."""
    if not covers_circle([view["yaw"] for view in views]):
        raise ValueError("Panorama views leave a gap in azimuth")
    tile_w, tile_h = TILE_WIDTH, TILE_HEIGHT
    canvas = Image.new("RGB", (PANORAMA_WIDTH, PANORAMA_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    font = _label_font()
    points = {}
    for index, view in enumerate(views):
        x0, y0 = index % 3 * tile_w, index // 3 * tile_h
        rgb, depth, yaw = view["rgb"], view["depth"], view["yaw"]
        _, width = depth.shape
        if rgb.shape[:2] != depth.shape:
            raise ValueError("Panorama RGB and depth are misaligned")
        canvas.paste(Image.fromarray(rgb).resize((tile_w, tile_h), Image.Resampling.BILINEAR), (x0, y0))
        offset = yaw_offset(yaw, reference)
        label = "0° FORWARD" if index == 0 else f"{offset:+.0f}°"
        draw.rectangle((x0, y0, x0 + tile_w - 1, y0 + VIEW_HEADER_HEIGHT - 1), fill="#14231d")
        draw.text((x0 + 6, y0 + 1), f"VIEW {index + 1}  {label}", font=font, fill="white")
        if not show_waypoints:
            continue
        focal = width / (2 * math.tan(CAMERA_FOV / 2))
        for suffix, local_angle in (("L", -20), ("C", 0), ("R", 20)):
            name = f"{index + 1}{suffix}"
            x = round(width / 2 + focal * math.tan(math.radians(local_angle)))
            corridor = clearance(depth, local_angle)
            pixel = [x0 + round(x * tile_w / width), y0 + tile_h // 2]
            heading = math.remainder(yaw + math.radians(local_angle), math.tau)
            points[name] = {"point_px": pixel, "angle_deg": yaw_offset(heading, reference),
                            "yaw_rad": heading, "view": index + 1, "clearance_m": corridor,
                            "mean_depth_m": candidate_depth(depth, x, corridor, minimum_clearance, minimum_depth)}
            px, py = pixel
            draw.ellipse((px - 4, py - 4, px + 4, py + 4), outline="white", width=2)
            draw.rectangle((px - 12, py + 7, px + 13, py + 24), fill="#14231d")
            draw.text((px, py + 15), name, anchor="mm", font=font, fill="white")
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue(), points

"""Color-based detection helpers for the vision pipeline."""

import math
from typing import Optional, Tuple

import cv2
import numpy as np
import pybullet as p


def rgb_to_hsv(rgb_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB → HSV conversion returning values normalized to [0, 1]."""

    rgb = rgb_image.astype(np.float32) / 255.0
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    diff = maxc - minc

    hue = np.zeros_like(maxc)
    saturation = np.zeros_like(maxc)
    value = maxc

    mask = diff > 1e-5
    safe_diff = np.where(mask, diff, 1.0)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask_r = (np.isclose(maxc, r)) & mask
    mask_g = (np.isclose(maxc, g)) & mask
    mask_b = (np.isclose(maxc, b)) & mask

    hue[mask_r] = (g - b)[mask_r] / safe_diff[mask_r]
    hue[mask_g] = 2.0 + (b - r)[mask_g] / safe_diff[mask_g]
    hue[mask_b] = 4.0 + (r - g)[mask_b] / safe_diff[mask_b]
    hue = (hue / 6.0) % 1.0

    nonzero = maxc > 0
    saturation[nonzero] = diff[nonzero] / maxc[nonzero]

    return hue, saturation, value


def find_color_centroid(
    rgb_image: np.ndarray,
    min_area: int = 120,
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int], str]]:
    """Return centroid, bbox, and color name of the largest red/green blob."""

    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)

    red_lower_1 = np.array([0, 100, 100], dtype=np.uint8)
    red_upper_1 = np.array([10, 255, 255], dtype=np.uint8)
    red_lower_2 = np.array([170, 100, 100], dtype=np.uint8)
    red_upper_2 = np.array([179, 255, 255], dtype=np.uint8)
    green_lower = np.array([45, 80, 80], dtype=np.uint8)
    green_upper = np.array([85, 255, 255], dtype=np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    red_mask = cv2.inRange(hsv, red_lower_1, red_upper_1) | cv2.inRange(hsv, red_lower_2, red_upper_2)
    green_mask = cv2.inRange(hsv, green_lower, green_upper)

    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    best_contour = None
    best_color = ""
    best_area = 0.0

    for color_name, color_mask in (("red", red_mask), ("green", green_mask)):
        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(contour))
        if area > best_area:
            best_area = area
            best_contour = contour
            best_color = color_name

    if best_contour is None or best_area < float(min_area):
        return None

    x, y, w, h = cv2.boundingRect(best_contour)
    moments = cv2.moments(best_contour)
    if moments["m00"] <= 1e-6:
        return None

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    return np.array([cx, cy], dtype=np.float32), (x, y, x + w, y + h), best_color


def pixel_to_world(
    pixel: np.ndarray,
    width: int,
    height: int,
    camera_pos: np.ndarray,
    camera_target: np.ndarray,
    camera_up: np.ndarray,
    fov: float,
    near: float,
    plane_z: float = 0.0,
) -> Optional[np.ndarray]:
    """Project an image pixel into world coordinates by intersecting a ground plane."""

    aspect = width / height
    forward = camera_target - camera_pos
    forward = forward / np.linalg.norm(forward)
    up = camera_up / np.linalg.norm(camera_up)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)

    px = (pixel[0] + 0.5) / width * 2.0 - 1.0
    py = 1.0 - (pixel[1] + 0.5) / height * 2.0
    alpha = math.tan(math.radians(fov) / 2.0)

    cam_space = (
        forward * near
        + right * px * near * alpha * aspect
        + up * py * near * alpha
    )

    norm = np.linalg.norm(cam_space)
    if norm == 0:
        return None

    direction = cam_space / norm
    if abs(direction[2]) < 1e-5:
        return None

    t = (plane_z - camera_pos[2]) / direction[2]
    if t <= 0:
        return None

    point = camera_pos + direction * t
    return point


def draw_detection_overlay(
    bbox: Tuple[int, int, int, int],
    centroid: np.ndarray,
    width: int,
    height: int,
    camera_pos: np.ndarray,
    camera_target: np.ndarray,
    camera_up: np.ndarray,
    fov: float,
    near: float,
    plane_z: float,
) -> None:
    """Render the detection bounding box and centroid around the detected object."""

    corners = [
        np.array([bbox[0], bbox[1]], dtype=np.float32),
        np.array([bbox[2], bbox[1]], dtype=np.float32),
        np.array([bbox[2], bbox[3]], dtype=np.float32),
        np.array([bbox[0], bbox[3]], dtype=np.float32),
    ]

    world_corners = []
    for corner in corners:
        world_pt = pixel_to_world(
            corner,
            width,
            height,
            camera_pos,
            camera_target,
            camera_up,
            fov,
            near,
            plane_z,
        )
        if world_pt is not None:
            world_corners.append(world_pt)

    for i in range(len(world_corners)):
        start = world_corners[i]
        end = world_corners[(i + 1) % len(world_corners)]
        p.addUserDebugLine(
            start.tolist(),
            end.tolist(),
            lineColorRGB=[1.0, 0.0, 0.0],
            lineWidth=2,
            lifeTime=1.0 / 60.0,
        )

    centroid_world = pixel_to_world(
        centroid,
        width,
        height,
        camera_pos,
        camera_target,
        camera_up,
        fov,
        near,
        plane_z,
    )
    if centroid_world is not None:
        p.addUserDebugText(
            "centroid",
            centroid_world.tolist(),
            textColorRGB=[1.0, 1.0, 0.0],
            textSize=1.0,
            lifeTime=1.0 / 60.0,
        )

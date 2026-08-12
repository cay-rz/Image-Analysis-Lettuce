"""
LETTUCE IMAGE ANALYSIS PIPELINE
===============================

This script processes lettuce images acquired from different views:
- top view
- raw bottom view
- cleaned bottom view
- vertical cut view

The goal is to extract plant-level phenotyping traits from images, including:
- projected area from top and bottom views
- cut object dimensions
- bolting-related dimensions using a half-ellipse model
- volume estimates based on geometric approximations

The pipeline is designed for images acquired on a blue background with a white
calibration label visible in top-view images.

MAIN PIPELINE STEPS
-------------------

1. Image preprocessing
   - Read images from Windows / OneDrive paths.
   - Crop image borders to remove noisy borders.
   - Normalize and prepare image content for segmentation.

2. View and metadata detection
   - Identify the image view from the filename:
     top, bottom_raw, bottom_clean, cut, or unknown.
   - Extract metadata from the filename:
     date, session ID, variety, plot number, plant number.

3. Calibration
   - Detect a white calibration label.
   - Estimate the pixel-to-centimeter conversion factor.
   - Use a global median calibration from the first valid top images.

4. Object segmentation
   - Remove the blue background in HSV color space.
   - Keep the largest connected non-blue component.
   - Use this object mask for area and geometry measurements.

5. Feature extraction
   - Compute object areas in pixels and cm².
   - Measure cut-object height and width from the vertical cut image.
   - Detect bolting using a Lab + texture-based pipeline.
   - Model the bolting region as a half-ellipse.

6. Volume estimation
   - Compute three approximate volume models:
     V1, V2, and V3.
   - Compute both raw and alternative “bis” volumes using the height from
     the object top to the bolting base.

7. Output
   - Save debug images for each processing step.
   - Save a per-image intermediate results table.
   - Save a final aggregated plant-level CSV file.
"""

# =========================================================
# Import / Parameters
# =========================================================
from fileinput import filename
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox


import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
import argparse
import re
import math
import matplotlib
matplotlib.use("Agg")

# PATHS
INPUT_DEFAULT = ""
OUTPUT_DEFAULT = ""


VIEW_KEYWORDS = {
    "top": ["top","img_0001"],
    "bottom_raw": ["bottomdirty","img_0002"],
    "bottom_clean": ["bottom"],
    "cut": ["cutin2","img_0003"]
}
TOKENS_TO_STRIP = sum(VIEW_KEYWORDS.values(), []) + ["img", "image", "lettuce", "laitue"]

QP_IMAGE_PATH_DEFAULT = ""


# Identify view type (top, bottom, cut) based on filename patterns
def detect_view_from_name(filename: str) -> str:
    s = Path(filename).stem.lower()
    m = re.search(r"_(1|2|3|4)$", s)
    if m:
        return {"1": "top", "2": "bottom_raw", "3": "bottom_clean", "4": "cut"}[m.group(1)]
    for view, keys in VIEW_KEYWORDS.items():
        if any(k in s for k in keys):
            return view
    return "unknown"

# Extract acquisition metadata (date, variety, plot, plant) from filename
def parse_name_metadata(filename: str):
    """
    Robust parser handling varieties with underscores or special characters.
    """

    s = Path(filename).stem
    parts = s.split("_")

    if len(parts) < 5:
        return {
            "Date": None,
            "SessionID": None,
            "Variety": None,
            "Plot": None,
            "Plant": None,
            "View": None
        }

    date = parts[0]
    session = parts[1]

    # -------------------------
    # Find Plot and Plant positions
    # -------------------------
    plot_idx = None
    plant_idx = None

    for i, p in enumerate(parts):
        if p.startswith("Plot"):
            plot_idx = i
        elif p.startswith("Plant"):
            plant_idx = i

    if plot_idx is None or plant_idx is None:
        return {
            "Date": date,
            "SessionID": session,
            "Variety": None,
            "Plot": None,
            "Plant": None,
            "View": None
        }

    # -------------------------
    # Extract variety safely
    # -------------------------
    variety_parts = parts[2:plot_idx]
    variety = "_".join(variety_parts)

    # -------------------------
    # Extract plot & plant
    # -------------------------
    plot = parts[plot_idx].replace("Plot", "")
    plant = parts[plant_idx].replace("Plant", "")

    # -------------------------
    # Detect view (optional)
    # -------------------------
    view = detect_view_from_name(filename)

    return {
        "Date": date,
        "SessionID": session,
        "Variety": variety,
        "Plot": plot,
        "Plant": plant,
        "View": view
    }

# PARAMS / PREPROCESS
CROP_SIDE_FRAC = 0.03


# Segmentation object non-blue
BLUE_H_MIN, BLUE_H_MAX = 85, 140
MIN_OBJECT_AREA_PX = 40000

# BOLTING DETECTION
BOLT_LAB = dict(
    L0=210,
    da=18, db=18,
    pad_ratio=0.40,
    clahe_clip=2.0,
    clahe_tile=(8, 8),
    whiten_k=0.8,
    grad_pctl=45,
    open_k=7,
    close_k=13,
    bolt_min_area_frac=0.003,
    bolt_max_area_frac=0.20,
    bolt_center_tol_frac=0.35,
    bottom_only=True,
    crop_bottom_frac=0.15,
    crop_low_half_frac=0.40,
    crop_ignore_bottom_frac=0.2,
    crop_min_coverage=0.94,
    crop_gap_close_px=5,
    crop_center_search_radius=10,

    otsu_min_area_px=900,
    otsu_keep_largest=True,

    # L* horizontal profile for high basal plateau detection
    lbase_enabled=True,
    lbase_axis_fracs=(0.2, 0.16, 0.24),
    lbase_band_half_px=5,
    lbase_smooth_k=41,
    lbase_high_rel=0.72,
    lbase_close_gap_px=35,
    lbase_min_width_px=40,
    lbase_search_pad_px=80,

    # Hybrid mask: lower part uses Otsu instead of Otsu∩white_comp
    lbase_lower_otsu_frac=0.45,

    # Search around central axis
    lbase_peak_window_px=220,
    lbase_min_peak_distance_px=35,

    # How far outside each peak we allow the boundary search
    lbase_flank_max_px=80,

    # Threshold used to define the external flank of each peak
    lbase_flank_rel=0.55,
)
# =========================================================
# Optional thresholds (scikit-image)
# =========================================================
SKIMAGE_OK = True
HAS_HUANG = False
try:
    from skimage.filters import (
        threshold_otsu, threshold_triangle, threshold_yen,
        threshold_li, threshold_isodata, threshold_minimum,
        threshold_mean
    )
    try:
        from skimage.filters import threshold_huang
        HAS_HUANG = True
    except Exception:
        HAS_HUANG = False
except Exception:
    SKIMAGE_OK = False
    HAS_HUANG = False

# =========================================================
# I/O robust Windows / OneDrive 
# =========================================================
# Safe image reading (handles Windows/OneDrive paths)
def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

# Safe image writing (preserves encoding and paths)
def imwrite_unicode(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(path))

# Crop borders to remove noisy edges and standardize input
def crop_sides(img, frac=CROP_SIDE_FRAC):
    h, w = img.shape[:2]
    dx = int(w * frac)
    dy = int(h * frac)
    return img[dy:h-dy, dx:w-dx]

# =========================================================
# Label Calibration (px/cm)
# =========================================================
# Detect reference label and compute pixel-to-centimeter conversion factor
def detect_label_px_per_cm(img_bgr, debug=False, label_w_cm=None, label_h_cm=None):
    """
    Détecte l'étiquette blanche de calibration et calcule px/cm.

    IMPORTANT :
    - LABEL_W_CM et LABEL_H_CM sont les SEULES valeurs physiques utilisées par défaut.
    - Aucune fraction de ROI n'est utilisée pour estimer la conversion.
    - La détection cherche dans toute l'image, puis privilégie les rectangles blancs
      plausibles situés vers le bas/droite.
    
    Retour :
        px_per_cm
        box_pts
        angle
        calib_info
    """

    h, w = img_bgr.shape[:2]

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Blanc : saturation faible + valeur élevée
    white = cv2.inRange(hsv, (0, 0, 150), (179, 110, 255))

    # Nettoyage
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, k_close, iterations=2)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k_open, iterations=1)

    cnts, _ = cv2.findContours(
        white,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not cnts:
        return None, None, None, None

    expected_ratio = max(label_w_cm, label_h_cm) / min(label_w_cm, label_h_cm)

    best = None
    best_score = -np.inf
    best_info = None

    for c in cnts:
        area = cv2.contourArea(c)

        if area < 500:
            continue

        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), angle = rect

        if rw <= 2 or rh <= 2:
            continue

        long_px = max(rw, rh)
        short_px = min(rw, rh)

        observed_ratio = long_px / short_px
        ratio_error = abs(np.log(observed_ratio / expected_ratio))

        rect_area = rw * rh
        fill_ratio = area / rect_area if rect_area > 0 else 0

        pos_score = (cx / w) + (cy / h)

        # Overall score:
        # - Shape close to the actual LABEL_W_CM / LABEL_H_CM ratio
        # - Rectangle well-filled
        # - Leaning slightly downward and to the right
        # - Sufficient area
        score = (
            3.0 * pos_score
            + 2.0 * fill_ratio
            - 4.0 * ratio_error
            + 0.00001 * area
        )

        if score > best_score:
            best_score = score
            best = rect

            best_info = {
                "label_area_px": float(area),
                "label_rect_w_px": float(rw),
                "label_rect_h_px": float(rh),
                "label_long_px": float(long_px),
                "label_short_px": float(short_px),
                "label_observed_ratio": float(observed_ratio),
                "label_expected_ratio": float(expected_ratio),
                "label_ratio_error": float(ratio_error),
                "label_fill_ratio": float(fill_ratio),
                "label_center_x": float(cx),
                "label_center_y": float(cy),
            }

    if best is None:
        return None, None, None, None

    (cx, cy), (rw, rh), angle = best

    long_px = max(rw, rh)
    short_px = min(rw, rh)

    long_cm = max(label_w_cm, label_h_cm)
    short_cm = min(label_w_cm, label_h_cm)

    px_per_cm_long = long_px / long_cm
    px_per_cm_short = short_px / short_cm

    px_per_cm = 0.5 * (px_per_cm_long + px_per_cm_short)

    # Overall deviation between the two estimates:
    calib_cv = abs(px_per_cm_long - px_per_cm_short) / px_per_cm

    best_info.update({
        "px_per_cm_long": float(px_per_cm_long),
        "px_per_cm_short": float(px_per_cm_short),
        "px_per_cm": float(px_per_cm),
        "px_per_cm_cv": float(calib_cv),
        "cm_per_px": float(1.0 / px_per_cm) if px_per_cm > 0 else None,
    })

    box = cv2.boxPoints(best)
    box = np.round(box).astype(int)

    if debug:
        print(
            "[CALIB] "
            f"long_px={long_px:.1f}, short_px={short_px:.1f}, "
            f"px/cm long={px_per_cm_long:.3f}, "
            f"px/cm short={px_per_cm_short:.3f}, "
            f"px/cm final={px_per_cm:.3f}, "
            f"CV={calib_cv:.3f}"
        )

    return float(px_per_cm), box, float(angle), best_info

# Estimate global px/cm using first valid plants (median for robustness)
def estimate_global_px_per_cm_from_first_plants(image_paths, n_images=10, label_w_cm=None, label_h_cm=None):

    values = []

    top_imgs = [
        p for p in sorted(image_paths)
        if detect_view_from_name(p.name) == "top"
    ]

    for p in top_imgs[:n_images]:

        img0 = imread_unicode(p)
        if img0 is None:
            continue

        img = crop_sides(img0)

        px, _, _, calib = detect_label_px_per_cm(img, label_w_cm=label_w_cm, label_h_cm=label_h_cm)

        if px is None:
            continue

        long_px = calib["label_long_px"]

        if not (150 <= long_px <= 500):
            continue

        values.append(px)

    if len(values) == 0:
        return None, []

    return float(np.median(values)), values


def estimate_px_per_cm_from_reference(reference_image_path, label_w_cm=None, label_h_cm=None):
    ref_path = Path(reference_image_path)
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    img0 = imread_unicode(ref_path)
    if img0 is None:
        raise ValueError(f"Could not read reference image: {ref_path}")

    img = crop_sides(img0)
    px_per_cm, _, _, calib = detect_label_px_per_cm(
        img,
        debug=True,
        label_w_cm=label_w_cm,
        label_h_cm=label_h_cm,
    )

    if px_per_cm is None or px_per_cm <= 0:
        raise RuntimeError("Could not estimate calibration from the reference image")

    return float(px_per_cm), calib


# =========================================================
# SEGMENTATION 
# =========================================================
# Segment lettuce by removing blue background and keeping main connected component
def segment_object_nonblue(img_bgr,
                           blue_h_min=BLUE_H_MIN, blue_h_max=BLUE_H_MAX,
                           blue_s_min=35, blue_v_min=25,
                           close_k=31, open_k=11,
                           min_area_px=MIN_OBJECT_AREA_PX):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (blue_h_min, blue_s_min, blue_v_min), (blue_h_max, 255, 255))
    nonblue = cv2.bitwise_not(blue)

    nonblue = cv2.morphologyEx(nonblue, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8), iterations=1)
    nonblue = cv2.morphologyEx(nonblue, cv2.MORPH_OPEN,  np.ones((open_k,  open_k),  np.uint8), iterations=1)

    m = (nonblue > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num <= 1:
        return nonblue * 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < min_area_px:
        return nonblue * 0
    out = np.zeros_like(nonblue)
    out[labels == k] = 255
    return out

# =========================================================
# BASIC MEASUREMENTS
# =========================================================
# Compute mask area in pixels and convert to cm²
def area_cm2_from_mask(mask, px_per_cm):
    area_px = float((mask > 0).sum())
    if px_per_cm is None or px_per_cm <= 0:
        return area_px, None
    return area_px, float(area_px / (px_per_cm ** 2))

# Robust height estimation using percentiles to avoid outliers
def robust_height_cm_from_mask(mask, px_per_cm, p_low=5, p_high=95):
    ys = np.where(mask > 0)[0]
    if ys.size < 50 or px_per_cm is None or px_per_cm <= 0:
        return None
    y0 = np.percentile(ys, p_low)
    y1 = np.percentile(ys, p_high)
    return float((y1 - y0 + 1) / px_per_cm)

# Compute global height and width of the full cut object (used for volume)
def cut_object_dimensions_cm_from_mask(mask255, px_per_cm):
    if mask255 is None or px_per_cm is None or px_per_cm <= 0:
        return {
            "Cut_Height_px": None,
            "Cut_Width_px": None,
            "Cut_Height_cm": None,
            "Cut_Width_cm": None,
        }

    ys, xs = np.where(mask255 > 0)

    if ys.size < 50 or xs.size < 50:
        return {
            "Cut_Height_px": None,
            "Cut_Width_px": None,
            "Cut_Height_cm": None,
            "Cut_Width_cm": None,
        }

    x_min, x_max = int(xs.min()), int(xs.max())

    # central axis of the object
    xC = int(round((x_min + x_max) / 2))

    # small window around the center
    center_halfwidth = 10

    x0 = max(0, xC - center_halfwidth)
    x1 = min(mask255.shape[1] - 1, xC + center_halfwidth)

    ys_center, xs_center = np.where(mask255[:, x0:x1+1] > 0)

    if ys_center.size < 20:
        return {
            "Cut_Height_px": None,
            "Cut_Width_px": None,
            "Cut_Height_cm": None,
            "Cut_Width_cm": None,
        }

    y_top_center = int(ys_center.min())
    y_bottom_center = int(ys_center.max())

    height_px = float(y_bottom_center - y_top_center + 1)
    width_px = float(x_max - x_min + 1)

    return {
        "Cut_Height_px": height_px,
        "Cut_Width_px": width_px,
        "Cut_Height_cm": height_px / float(px_per_cm),
        "Cut_Width_cm": width_px / float(px_per_cm),
        "Object_Top_Center_y": y_top_center,
        "Object_Bottom_Center_y": y_bottom_center,
    }


# =========================================================
# Debug draw
# =========================================================
# Draw contour of segmented object for visualization
def draw_object_contour(img_bgr, mask, color=(0, 255, 0), thickness=3):
    vis = img_bgr.copy()
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255,
                              cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(vis, cnts, -1, color, thickness)
    return vis

def overlay_mask(img_bgr, mask, color=(255, 255, 255), alpha=0.60):
    out = img_bgr.copy()
    m = (mask > 0)
    col = np.array(color, dtype=np.uint8).reshape(1, 1, 3)
    out[m] = (out[m].astype(np.float32) * (1 - alpha) + col.astype(np.float32) * alpha).astype(np.uint8)
    return out

# =========================================================
# BOLTING DETECTION (Lab + texture multi-threshold)
# =========================================================
# Enhance contrast of L channel using adaptive histogram equalization
def clahe_L_channel(L, clip=2.0, tile=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=tuple(tile))
    return clahe.apply(L)

# Compute whiteness index combining luminance and chroma neutrality
def whiteness_index(L, A, B, k=0.8):
    chroma = (np.abs(A.astype(np.int16) - 128) + np.abs(B.astype(np.int16) - 128)).astype(np.float32)
    return L.astype(np.float32) - float(k) * chroma

# Compute multiple threshold values (Otsu, triangle, etc.)
def threshold_methods(values_u8):
    out = {}
    if SKIMAGE_OK:
        img = values_u8.astype(np.uint8)
        out["otsu"] = int(threshold_otsu(img))
        out["triangle"] = int(threshold_triangle(img))
        out["yen"] = int(threshold_yen(img))
        out["li"] = int(threshold_li(img))
        out["isodata"] = int(threshold_isodata(img))
        out["mean"] = int(threshold_mean(img))
        if HAS_HUANG:
            out["huang"] = int(threshold_huang(img))
    else:
        t, _ = cv2.threshold(values_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out["otsu_cv2"] = int(t)
    return out

# Detect overexposed neutral region (white core) inside object
# pad_ratio is used for the bbox limits around whitecomp object
def find_overexposed_white_box_in_object(img_bgr, obj_mask255, L0=210, da=18, db=18, pad_ratio=0.40):
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    obj = (obj_mask255 > 0)

    neutral = (
        (np.abs(A.astype(np.int16) - 128) < da) &
        (np.abs(B.astype(np.int16) - 128) < db)
    )

    # ==========================
    # automatic L* threshold
    # ==========================

    L_obj = L[obj]

    if L_obj.size == 0:
        return (0, 0, w, h), np.zeros_like(obj_mask255)

    L0_auto = np.percentile(L_obj, 90)

    # sécurité
    L0_auto = np.clip(L0_auto, 190, 235)
    print(
        f"[white_comp] "
        f"L0_auto={L0_auto:.1f} "
        f"Lmax={L_obj.max():.1f} "
        f"Lmedian={np.median(L_obj):.1f}"
    )
    white = (
        (L > L0_auto)
        & neutral
        & obj
    )
    white255 = (white.astype(np.uint8) * 255)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    white255 = cv2.morphologyEx(white255, cv2.MORPH_CLOSE, k, iterations=2)
    white255 = cv2.morphologyEx(white255, cv2.MORPH_OPEN,  k, iterations=1)

    MIN_WHITE_COMP_AREA = 600
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (white255 > 0).astype(np.uint8), 8
    )
    comp = np.zeros_like(white255)
    for k in range(1, num):
        area = stats[k, cv2.CC_STAT_AREA]
        if area >= MIN_WHITE_COMP_AREA:
            comp[labels == k] = 255

    ys, xs = np.where(comp > 0)
    if xs.size < 50:
        return (0, 0, w, h), comp

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    bw, bh = (x2 - x1 + 1), (y2 - y1 + 1)
    padx = int(bw * pad_ratio)
    pady = int(bh * pad_ratio)

    x1 = max(0, x1 - padx); y1 = max(0, y1 - pady)
    x2 = min(w - 1, x2 + padx); y2 = min(h - 1, y2 + pady)

    return (x1, y1, x2 + 1, y2 + 1), comp

# Extract bounding box of a binary mask with padding
def mask_bbox(mask255, pad=15):
    """
    Retourne la bounding box d’un masque binaire avec padding.
    Sortie : x1, y1, x2, y2
    """
    ys, xs = np.where(mask255 > 0)

    if xs.size < 10:
        h, w = mask255.shape
        return 0, 0, w, h

    x1 = max(0, int(xs.min()) - pad)
    x2 = min(mask255.shape[1], int(xs.max()) + pad)

    y1 = max(0, int(ys.min()) - pad)
    y2 = min(mask255.shape[0], int(ys.max()) + 80)

    return x1, y1, x2, y2

# Main bolting detection pipeline using Lab, thresholds, and geometric filtering
def detect_bolting_lab_texture(img_bgr, obj_mask255, px_per_cm=None, params=BOLT_LAB,
                               debug_dir: Path=None, base: str=None, debug=True):
    """
    Final bolting pipeline:
    1) white_comp (neutral overexposed area, closed base)
    2) Otsu mask on the whiteness index Wn, restricted to the object
    3) BRUT Otsu intersection ∩ white_comp
    4) ‘base’ crop: xL0/xR0 boundaries estimated on the lower band (crop_bottom_frac)
    5) ‘regular’ crop: only continuous columns (without gaps)
       on the lower half (crop_low_half_frac), starting from the centre
    6) final boundaries (xL, xR), central axis (xC) and top point of the rise
    7) half-ellipse constructed on xL/xR, vertex at (xC, y_top)
    8) final mask = regular crop ∩ half-ellipse, larger component,
       gaps filled, then geometric constraints (area, centring, lower position)

    If debug=True, an image is saved at every step, even if the image
    is ultimately rejected (the reason for rejection is written on the image from step 8).
    """

    do_debug = bool(debug and debug_dir is not None and base is not None)

    def _dbg_path(suffix):
        return debug_dir / f"{base}_{suffix}.png"

    m = (obj_mask255 > 0)
    ys_obj, xs_obj = np.where(m)
    if xs_obj.size < 500:
        return None, None

    # --------------------------------------------------
    # 1) white_comp
    # --------------------------------------------------
    (_, _, _, _), white_comp = find_overexposed_white_box_in_object(
        img_bgr, obj_mask255,
        L0=params["L0"], da=params["da"], db=params["db"], pad_ratio=params["pad_ratio"]
    )
    if do_debug:
        white_overlay = overlay_mask(img_bgr, white_comp, color=(255, 255, 0), alpha=0.55)
        imwrite_unicode(_dbg_path("04_WhiteComp"), white_overlay)

    x1, y1, x2, y2 = mask_bbox(white_comp, pad=15)
    pad_side = 80
    x1 = max(0, x1 - pad_side)
    x2 = min(obj_mask255.shape[1], x2 + pad_side)
    roi_bgr = img_bgr[y1:y2, x1:x2].copy()
    roi_obj = obj_mask255[y1:y2, x1:x2].copy()

    if roi_bgr.size == 0:
        return None, None

    # --------------------------------------------------
    # 2) Lab / Wn / Otsu
    # --------------------------------------------------
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    Lc = clahe_L_channel(L, clip=params["clahe_clip"], tile=params["clahe_tile"])
    W = whiteness_index(Lc, A, B, k=params["whiten_k"])
    Wn = cv2.normalize(W, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    thr_otsu = threshold_methods(Wn).get("otsu", None)
    if thr_otsu is not None:
        cand_otsu_roi = (Wn >= thr_otsu).astype(np.uint8) * 255
    else:
        cand_otsu_roi = np.zeros_like(Wn, dtype=np.uint8)
    cand_otsu_roi = cv2.bitwise_and(cand_otsu_roi, roi_obj)

    cand_otsu_full = np.zeros_like(obj_mask255, dtype=np.uint8)
    cand_otsu_full[y1:y2, x1:x2] = cand_otsu_roi

    # --------------------------------------------------
    # 2b) Clean up Otsu before anything else
    #     Important:
    #     - before homogeneous_heart
    #     - before hybrid intersections
    #     - before L* profiles
    #     - before constrain / crop
    # --------------------------------------------------
    cand_otsu_full = remove_small_components(
        cand_otsu_full,
        min_area_px=params.get("otsu_min_area_px", 900),
        keep_largest=params.get("otsu_keep_largest", False)
    )

    homogeneous_heart = debug_homogeneous_seed(
        img_bgr,
        obj_mask255,
        cand_otsu_full,
        debug_dir=debug_dir,
        base=base
    )

    if do_debug:
        imwrite_unicode(_dbg_path("02_roi_Wn"), Wn)

        otsu_overlay = overlay_mask(
            img_bgr,
            cand_otsu_full,
            color=(0, 255, 255),
            alpha=0.45
        )

        imwrite_unicode(_dbg_path("03_Otsu"), otsu_overlay)

    # --------------------------------------------------
    # 3) Hybrid intersections
    # --------------------------------------------------

    inter_white_hybrid = build_top_bottom_hybrid(
        white_comp,
        cand_otsu_full
    )

    if homogeneous_heart is not None:

        inter_heart_hybrid = build_top_bottom_hybrid(
            homogeneous_heart,
            cand_otsu_full
        )

    else:

        inter_heart_hybrid = np.zeros_like(cand_otsu_full)

    # ----------------------------------
    # INTERSECTION of both hybrid masks (white_comp and homogeneous_heart)
    # ----------------------------------
    inter_intersection = cv2.bitwise_and(
        inter_white_hybrid,
        inter_heart_hybrid
    )
    inter_brut = inter_intersection
    MIN_INTER_AREA = 900

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (inter_intersection > 0).astype(np.uint8),
        8
    )

    clean = np.zeros_like(inter_intersection)

    for k in range(1, num):

        area = stats[k, cv2.CC_STAT_AREA]

        if area >= MIN_INTER_AREA:
            clean[labels == k] = 255

    inter_brut = clean

    if do_debug:
        vis_white = overlay_mask(
            img_bgr,
            inter_white_hybrid,
            color=(255,255,255),
            alpha=0.60
        )

        imwrite_unicode(
            _dbg_path("06.1_intersection_otsu_white"),
            vis_white
        )

    if do_debug:
        vis_heart = overlay_mask(
            img_bgr,
            inter_heart_hybrid,
            color=(0,255,255),
            alpha=0.60
        )

        imwrite_unicode(
            _dbg_path("06.2_intersection_otsu_heart"),
            vis_heart
        )

    if do_debug:
        vis_union = img_bgr.copy()

        # white hybrid
        vis_union = overlay_mask(
            vis_union,
            inter_white_hybrid,
            color=(255,255,255),
            alpha=0.35
        )

        # cyan = heart hybrid
        vis_union = overlay_mask(
            vis_union,
            inter_heart_hybrid,
            color=(0,255,255),
            alpha=0.35
        )

        # red contour = final union
        cnts, _ = cv2.findContours(
            (inter_brut > 0).astype(np.uint8)*255,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if cnts:
            cv2.drawContours(
                vis_union,
                cnts,
                -1,
                (0,0,255),
                2
            )

        cv2.putText(
            vis_union,
            "intersection final object",
            (30,60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255,255,255),
            2
        )

        imwrite_unicode(
            _dbg_path("06.3_intersection_final"),
            vis_union
        )

    # --------------------------------------------------
    # 4+5) Base crop and regular crop
    #     New logic:
    #     - Old continuity crop is kept as fallback.
    #     - L* profiles on Otsu define xL/xR for the darker basal part.
    #     - Hybrid mask keeps white_comp filtering on top and Otsu base below.
    # --------------------------------------------------
    inter_regular_crop_old, bounds_dbg = constrain_mask_by_lower_half_vertical_continuity(
        inter_brut,
        bottom_frac=params.get("crop_bottom_frac", 0.15),
        low_half_frac=params.get("crop_low_half_frac", 0.30),
        ignore_bottom_frac=params.get("crop_ignore_bottom_frac", 0.2),
        min_coverage=params.get("crop_min_coverage", 0.94),
        gap_close_px=params.get("crop_gap_close_px", 5),
        center_search_radius=params.get("crop_center_search_radius", 10),
        anchor_mask255=cand_otsu_full
    )

    if bounds_dbg is None:
        if do_debug:
            fail_vis = overlay_mask(img_bgr, inter_brut, color=(255, 0, 0), alpha=0.45)
            cv2.putText(
                fail_vis,
                "REJECTED: no fallback bounds",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            imwrite_unicode(_dbg_path("FAILED_no_bounds"), fail_vis)
        return None, None

    xL0, xR0 = bounds_dbg["xL0"], bounds_dbg["xR0"]
    xC0 = bounds_dbg.get("xC0", int(round(0.5 * (xL0 + xR0))))

    xL, xR = bounds_dbg["xL"], bounds_dbg["xR"]
    y_mid = bounds_dbg["y_mid"]
    y_bottom_crop = bounds_dbg["y_bottom"]

    inter_regular_crop = inter_regular_crop_old

    # --------------------------------------------------
    # L* profile refinement on Otsu candidate
    # --------------------------------------------------
    bounds_refined = None

    if params.get("lbase_enabled", False):

        # The horizontal axes L* are now positioned in the lower part of the filtered Otsu image.
        # We no longer use `homogeneous_heart` for this step,
        # because it may be too high or misaligned.
        anchor_mask = cand_otsu_full

        xL_L, xR_L, lbase_dbg = detect_base_bounds_from_L_profiles_3_axes(
            img_bgr=img_bgr,
            obj_mask255=obj_mask255,
            otsu_mask255=anchor_mask,
            x_hint=xC0,
            params=params,
            debug_dir=debug_dir if do_debug else None,
            base=base if do_debug else None
        )

        if xL_L is not None and xR_L is not None:
            xL = int(xL_L)
            xR = int(xR_L)

            bounds_dbg["xL"] = xL
            bounds_dbg["xR"] = xR
            bounds_dbg["lbase_used"] = True
            bounds_dbg["lbase_dbg"] = lbase_dbg

            hybrid_mask = build_hybrid_otsu_whitecomp_base_mask(
                inter_mask255=inter_brut,
                otsu_mask255=cand_otsu_full,
                xL=xL,
                xR=xR,
                params=params,
                debug_dir=debug_dir if do_debug else None,
                base=base if do_debug else None,
                img_bgr=img_bgr if do_debug else None
            )

            # Apply refined vertical bounds to the hybrid mask
            vertical_mask = np.zeros_like(hybrid_mask, dtype=np.uint8)
            vertical_mask[:, xL:xR + 1] = 255
            inter_regular_crop = cv2.bitwise_and(hybrid_mask, vertical_mask)

        else:
            bounds_dbg["lbase_used"] = False

        inter_regular_crop, bounds_refined = (
            constrain_mask_by_lower_half_vertical_continuity(
                inter_regular_crop,
                bottom_frac=params.get("crop_bottom_frac", 0.15),
                low_half_frac=params.get("crop_low_half_frac", 0.40),
                ignore_bottom_frac=params.get("crop_ignore_bottom_frac", 0.2),
                min_coverage=params.get("crop_min_coverage", 0.94),
                gap_close_px=params.get("crop_gap_close_px", 5),
                center_search_radius=params.get("crop_center_search_radius", 10),
                anchor_mask255=cand_otsu_full
            )
        )

    if bounds_refined is not None:
        xL = bounds_refined["xL"]
        xR = bounds_refined["xR"]

        bounds_dbg["xL_refined"] = xL
        bounds_dbg["xR_refined"] = xR

    if do_debug and bounds_refined is not None:
        reg_vis = overlay_mask(img_bgr, inter_regular_crop, color=(255,255,255), alpha=0.35)

        valid_col = bounds_refined["valid_col"]
        col_has_data = bounds_refined["col_has_data"]
        col_first = bounds_refined["col_first"]
        col_last = bounds_refined["col_last"]

        xL0_r = bounds_refined["xL0"]
        xR0_r = bounds_refined["xR0"]

        for xx in range(xL0_r, xR0_r + 1):

            if not col_has_data[xx]:
                continue

            y0_col = int(col_first[xx])
            y1_col = int(col_last[xx])

            # vert = colonne valide
            if valid_col[xx]:
                color = (0, 255, 0)

            # orange = colonne rejetée
            else:
                color = (0, 140, 255)

            cv2.line(reg_vis,(xx, y0_col),(xx, y1_col),color, 2)

        # selected endpoints
        cv2.line(reg_vis, (xL, 0), (xL, reg_vis.shape[0]-1),(0,255,0), 3)

        cv2.line( reg_vis,(xR, 0),(xR, reg_vis.shape[0]-1), (0,255,0), 3)

        imwrite_unicode(_dbg_path("09_vertical_crop"),reg_vis)

    if (inter_regular_crop > 0).sum() < 20:
        return None, None

    # --------------------------------------------------
    # 6) Half-ellipse from xL/xR
    # --------------------------------------------------
    ellipse_mask, ellipse_dbg = build_half_ellipse_from_bounds(
        inter_regular_crop, xL=xL, xR=xR, center_search_halfwidth=8
    )

    if ellipse_mask is None or ellipse_dbg is None:
        if do_debug:
            fail_vis = overlay_mask(img_bgr, inter_regular_crop, color=(255, 0, 0), alpha=0.45)
            cv2.putText(fail_vis, "REJECTED: demi-ellipse non constructible",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            imwrite_unicode(_dbg_path("FAILED_no_ellipse"), fail_vis)
        return None, None

    xC = ellipse_dbg["xC"]
    y_top = ellipse_dbg["y_top"]
    y_bottom_ellipse = ellipse_dbg["y_bottom"]

    if do_debug:
        # 6) selected endpoints + central axis + top point of the ellipse
        axis_vis = overlay_mask(img_bgr, inter_regular_crop, color=(255, 255, 255), alpha=0.50)
        cv2.line(axis_vis, (xL, 0), (xL, axis_vis.shape[0]-1), (0, 255, 0), 3)
        cv2.line(axis_vis, (xR, 0), (xR, axis_vis.shape[0]-1), (0, 255, 0), 3)
        cv2.line(axis_vis, (xC, 0), (xC, axis_vis.shape[0]-1), (255, 0, 255), 2)
        cv2.line(axis_vis, (0, y_bottom_ellipse), (axis_vis.shape[1]-1, y_bottom_ellipse), (0, 255, 255), 1)
        cv2.circle(axis_vis, (xC, y_top), 8, (0, 0, 255), -1)
        cv2.putText(axis_vis, f"top point = ({xC},{y_top})", (xC + 12, max(20, y_top + 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        imwrite_unicode(_dbg_path("10_high_point"), axis_vis)

        # 7) demi-ellipse
        ell_vis = overlay_mask(img_bgr, inter_regular_crop, color=(0, 220, 255), alpha=0.30)
        ell_vis = overlay_mask(ell_vis, ellipse_mask, color=(255, 255, 0), alpha=0.25)
        inter_pre_montaison = cv2.bitwise_and(inter_regular_crop, ellipse_mask)
        ell_vis = overlay_mask(ell_vis, inter_pre_montaison, color=(255, 255, 255), alpha=0.55)
        cv2.line(ell_vis, (xL, 0), (xL, ell_vis.shape[0]-1), (0, 255, 0), 2)
        cv2.line(ell_vis, (xR, 0), (xR, ell_vis.shape[0]-1), (0, 255, 0), 2)
        cv2.line(ell_vis, (xC, 0), (xC, ell_vis.shape[0]-1), (255, 0, 255), 1)
        cv2.circle(ell_vis, (xC, y_top), 7, (0, 0, 255), -1)

    # --------------------------------------------------
    # 8) FINAL OBJECT
    # --------------------------------------------------
    # Important : on ne mesure plus le masque "montaison" issu de
    # l'intersection. L'objet final demande est la demi-ellipse complete.
    # La base est donc le diametre horizontal [xL, xR] au niveau y_bottom_ellipse.
    half_ellipse_mask = ellipse_mask.copy()
    half_ellipse_mask = fill_holes(half_ellipse_mask)

    # Required measurements:
    # - height = vertical distance between the top center pixel (xC, y_top)
    #   and the flat base y_bottom_ellipse
    # - width = horizontal distance between the two vertical boundaries xL/xR
    bolting_height_px = float(y_bottom_ellipse - y_top)
    bolting_width_px = float(xR - xL)

    if px_per_cm is not None and px_per_cm > 0:
        bolting_height_cm = bolting_height_px / float(px_per_cm)
        bolting_width_cm = bolting_width_px / float(px_per_cm)
    else:
        bolting_height_cm = None
        bolting_width_cm = None

    if do_debug:
        final_vis = draw_object_contour(img_bgr, obj_mask255, color=(0, 255, 0), thickness=2)
        final_vis = overlay_mask(final_vis, half_ellipse_mask, color=(255, 255, 255), alpha=0.45)
        cv2.line(final_vis, (xL, 0), (xL, final_vis.shape[0]-1), (0, 255, 0), 2)
        cv2.line(final_vis, (xR, 0), (xR, final_vis.shape[0]-1), (0, 255, 0), 2)
        cv2.line(final_vis, (xL, y_bottom_ellipse), (xR, y_bottom_ellipse), (0, 255, 255), 3)
        cv2.line(final_vis, (xC, y_top), (xC, y_bottom_ellipse), (255, 0, 255), 2)
        cv2.circle(final_vis, (xC, y_top), 7, (0, 0, 255), -1)
        label = f"half ellipse: H={bolting_height_cm:.2f}cm W={bolting_width_cm:.2f}cm" if bolting_height_cm is not None else "half ellipse: H/W px only"
        cv2.putText(final_vis, label, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

    metrics = {
        "half_ellipse_area_px": float((half_ellipse_mask > 0).sum()),
        "Bolting_height": bolting_height_cm,
        "Bolting_Width": bolting_width_cm,
        "bolting_height_px": bolting_height_px,
        "bolting_width_px": bolting_width_px,
        "half_ellipse_xL": int(xL),
        "half_ellipse_xR": int(xR),
        "half_ellipse_xC": int(xC),
        "half_ellipse_y_top": int(y_top),
        "half_ellipse_y_base": int(y_bottom_ellipse),
        "half_ellipse_fallback_used": bool(bounds_dbg.get("fallback_used", False)),
    }

    return half_ellipse_mask, metrics

 
# ──────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────
def _overlay_mask(img_bgr, mask, color=(255, 255, 255), alpha=0.55):
    out = img_bgr.copy()
    m = mask > 0
    col = np.array(color, dtype=np.uint8).reshape(1, 1, 3)
    out[m] = (out[m].astype(np.float32) * (1 - alpha) +
              col.astype(np.float32) * alpha).astype(np.uint8)
    return out
 
def _draw_contours(img_bgr, mask, color=(0, 255, 0), thickness=2):
    vis = img_bgr.copy()
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255,
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(vis, cnts, -1, color, thickness)
    return vis
 
def _median_smooth(arr, k):
    """Lissage médian 1D en ignorant les None."""
    out = arr.copy()
    half = k // 2
    n = len(arr)
    for i in range(n):
        win = [arr[j] for j in range(max(0, i-half), min(n, i+half+1))
               if arr[j] is not None]
        if win:
            out[i] = float(np.median(win))
    return out

# Keep only the largest connected component in a binary mask
def keep_largest_component(mask255):
    m = (mask255 > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)

    if num <= 1:
        return mask255

    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask255)
    out[labels == k] = 255
    return out
def remove_small_components(mask255, min_area_px=900, keep_largest=False):
    """
    Clean a binary mask by removing small components.

    - keep_largest=False :
        garde tous les composants >= min_area_px
        -> recommandé ici pour nettoyer Otsu sans trop changer sa forme.

    - keep_largest=True :
        garde uniquement le plus gros composant parmi ceux >= min_area_px.
    """

    if mask255 is None:
        return None

    m = (mask255 > 0).astype(np.uint8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)

    if num <= 1:
        return np.zeros_like(mask255)

    valid = []

    for k in range(1, num):
        area = stats[k, cv2.CC_STAT_AREA]
        if area >= min_area_px:
            valid.append((k, area))

    out = np.zeros_like(mask255)

    if len(valid) == 0:
        return out

    if keep_largest:
        k_best = max(valid, key=lambda t: t[1])[0]
        out[labels == k_best] = 255
    else:
        for k, area in valid:
            out[labels == k] = 255

    return out

# Fill holes inside binary mask
def fill_holes(mask255):
    m = (mask255 > 0).astype(np.uint8) * 255
    h, w = m.shape

    flood = m.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    cv2.floodFill(flood, flood_mask, (0, 0), 255)

    flood_inv = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(m, flood_inv)

    return filled

def build_top_bottom_hybrid(
    upper_mask255,
    lower_mask255
):
    """
    High = upper_mask
    Bottom = lower_mask
    Cut at 50% of the vertical range of lower_mask
    """

    ys, xs = np.where(lower_mask255 > 0)

    if xs.size < 20:
        return lower_mask255.copy()

    y_top = int(ys.min())
    y_bottom = int(ys.max())

    y_split = int(
        y_top + 0.50 * (y_bottom - y_top)
    )

    hybrid = np.zeros_like(lower_mask255)

    hybrid[:y_split, :] = upper_mask255[:y_split, :]
    hybrid[y_split:, :] = lower_mask255[y_split:, :]

    return hybrid

def replace_white_comp_base_with_obj(obj_mask255, white_comp255, y_frac=0.93):

    """
    Gradually replaces the bottom of white_comp with the geometry of obj_mask.

    Concept:
    - Above: pure white_comp
    - Below: the width of obj_mask is applied
    - Smooth transition line by line

    Parameter
    ---------
    y_frac: transition position (0.8 = 80% of the height of white_comp)

    Back
    ------
    merged_mask, debug
    """

    obj = (obj_mask255 > 0).astype(np.uint8) * 255
    white = (white_comp255 > 0).astype(np.uint8) * 255

    ys, xs = np.where(white > 0)
    if xs.size < 20:
        return white_comp255.copy(), None

    y_min, y_max = ys.min(), ys.max()
    h = y_max - y_min

    y_join = int(y_min + y_frac * h)

    merged = white.copy()

    for y in range(y_join, y_max + 1):
        obj_idx = np.where(obj[y, :] > 0)[0]
        if obj_idx.size < 2:
            continue

        xL = int(obj_idx.min())
        xR = int(obj_idx.max())

        # on remplace uniquement CE QUI EST DANS CETTE BANDE
        merged[y, :] = 0
        merged[y, xL:xR+1] = 255

    # on combine avec le haut existant
    merged[:y_join, :] = np.maximum(merged[:y_join, :], white[:y_join, :])

    # nettoyage
    merged = keep_largest_component(merged)
    merged = fill_holes(merged)

    return merged, {
        "y_join": y_join
    }

# Visual debug showing intersection between multiple masks
def save_intersection_debug(img_bgr, mask_a, mask_b, inter_mask, out_path,
                            color_a=(255, 255, 0), color_b=(0, 255, 255), color_inter=(255, 255, 255)):
    """
    Debug visuel :
    - mask_a en jaune
    - mask_b en cyan
    - intersection en blanc
    """
    vis = img_bgr.copy()

    if mask_a is not None:
        vis = overlay_mask(vis, mask_a, color=color_a, alpha=0.18)

    if mask_b is not None:
        vis = overlay_mask(vis, mask_b, color=color_b, alpha=0.18)

    if inter_mask is not None:
        vis = overlay_mask(vis, inter_mask, color=color_inter, alpha=0.55)

    imwrite_unicode(out_path, vis)

def detect_base_bounds_from_L_profiles_3_axes(
    img_bgr,
    obj_mask255,
    otsu_mask255,
    x_hint=None,
    params=BOLT_LAB,
    debug_dir=None,
    base=None
):
    """
    Detect lower bolting base limits using the HIGH central L* plateau.

    This version is designed for cases where the basal bolting part is darker
    and white_comp fails to include it.

    Logic:
    - Use Otsu mask because it keeps the darker basal bolting part.
    - Compute 3 horizontal L* profiles near the lower bolting base.
    - Combine them into one robust median profile.
    - Detect the HIGH plateau around the center, not the low flat regions.
    - Close small gaps to preserve the slight U-shape between two peaks.
    """

    if img_bgr is None or obj_mask255 is None or otsu_mask255 is None:
        return None, None, None

    otsu = (otsu_mask255 > 0)
    obj = (obj_mask255 > 0)
    m = otsu & obj

    ys, xs = np.where(m)
    if xs.size < 50:
        return None, None, None

    H, W = otsu_mask255.shape

    y_top = int(ys.min())
    y_bottom = int(ys.max())
    h = y_bottom - y_top + 1

    if h < 20:
        return None, None, None

    # Center hint
    if x_hint is None:
        x_hint = int(np.median(xs))
    x_hint = int(np.clip(x_hint, 0, W - 1))

    # Search range from lower Otsu region
    lower_keep = ys >= int(y_bottom - 0.45 * h)
    xs_lower = xs[lower_keep]

    if xs_lower.size < 20:
        return None, None, None

    xA = int(np.percentile(xs_lower, 2))
    xB = int(np.percentile(xs_lower, 98))

    pad = int(params.get("lbase_search_pad_px", 80))
    xA = max(0, xA - pad)
    xB = min(W - 1, xB + pad)

    if xB <= xA:
        return None, None, None

    xs_range = np.arange(xA, xB + 1)

    # Lab L* channel
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)

    axis_fracs = params.get("lbase_axis_fracs", (0.08, 0.16, 0.24))
    band_half = int(params.get("lbase_band_half_px", 5))
    smooth_k = int(params.get("lbase_smooth_k", 41))
    high_rel = float(params.get("lbase_high_rel", 0.67))
    close_gap_px = int(params.get("lbase_close_gap_px", 35))
    min_width = int(params.get("lbase_min_width_px", 40))

    if smooth_k % 2 == 0:
        smooth_k += 1
    smooth_k = max(5, smooth_k)

    smooth_profiles = []
    raw_profiles = []
    y_axes = []

    # ==================================================
    # 1) Compute 3 horizontal L* profiles
    # ==================================================
    for frac in axis_fracs:
        y_axis = int(y_bottom - frac * h)
        y0 = max(0, y_axis - band_half)
        y1 = min(H, y_axis + band_half + 1)

        profile = np.full(xs_range.shape, np.nan, dtype=np.float32)

        for i, x in enumerate(xs_range):
            valid = obj[y0:y1, x] & otsu[y0:y1, x]
            vals = L[y0:y1, x][valid]

            if vals.size >= 2:
                profile[i] = np.median(vals)

        valid_idx = np.where(~np.isnan(profile))[0]
        if valid_idx.size < 10:
            continue

        all_idx = np.arange(profile.size)
        profile_filled = np.interp(all_idx, valid_idx, profile[valid_idx])

        kernel = np.ones(smooth_k, dtype=np.float32) / float(smooth_k)
        profile_smooth = np.convolve(profile_filled, kernel, mode="same")

        raw_profiles.append(profile_filled)
        smooth_profiles.append(profile_smooth)
        y_axes.append(y_axis)

    if len(smooth_profiles) == 0:
        return None, None, None

    smooth_profiles = np.vstack(smooth_profiles)
    raw_profiles = np.vstack(raw_profiles)

    # ==================================================
    # 2) Robust median profile across the 3 axes
    # ==================================================
    profile_med = np.median(smooth_profiles, axis=0)

    # ==================================================
    # 3) Detect basal limits:
    #    priority = two main maxima
    #    fallback = high plateau around center
    # ==================================================
    p20 = np.percentile(profile_med, 20)
    p95 = np.percentile(profile_med, 95)

    if p95 <= p20:
        return None, None, None

    high_thr = p20 + high_rel * (p95 - p20)

    center_idx = int(np.clip(x_hint - xA, 0, len(xs_range) - 1))

    peak_window_px = int(params.get("lbase_peak_window_px", 220))
    min_peak_dist = int(params.get("lbase_min_peak_distance_px", 35))
    flank_max_px = int(params.get("lbase_flank_max_px", 80))
    flank_rel = float(params.get("lbase_flank_rel", 0.55))

    # Central area designated for peak detection
    in_peak_window = np.abs(xs_range - x_hint) <= peak_window_px

    # --------------------------------------------------
    # 3A) Find local maxima in the central window
    # --------------------------------------------------
    peak_candidates = []

    for i in range(1, len(profile_med) - 1):
        if not in_peak_window[i]:
            continue

        # maximum local simple
        if (
            profile_med[i] >= profile_med[i - 1]
            and profile_med[i] >= profile_med[i + 1]
            and profile_med[i] >= high_thr
        ):
            peak_candidates.append(i)

    # --------------------------------------------------
    # 3B) Non-maximum suppression:
    # keep strongest peaks separated by min_peak_dist
    # --------------------------------------------------
    selected_peaks = []

    if len(peak_candidates) > 0:
        peak_candidates = sorted(
            peak_candidates,
            key=lambda i: profile_med[i],
            reverse=True
        )

        for i in peak_candidates:
            xi = xs_range[i]

            too_close = False
            for j in selected_peaks:
                xj = xs_range[j]
                if abs(xi - xj) < min_peak_dist:
                    too_close = True
                    break

            if not too_close:
                selected_peaks.append(i)

        # We'll keep a few useful highlights at most
        selected_peaks = sorted(selected_peaks)

    # --------------------------------------------------
    # 3C) If >= 2 peaks: take the leftmost and rightmost
    # --------------------------------------------------
    mode = "plateau_fallback"
    peak_left = None
    peak_right = None

    if len(selected_peaks) >= 2:
        peak_left = int(selected_peaks[0])
        peak_right = int(selected_peaks[-1])
        mode = "two_peaks"

        # threshold for the flank of each peak
        thr_left = p20 + flank_rel * (profile_med[peak_left] - p20)
        thr_right = p20 + flank_rel * (profile_med[peak_right] - p20)

        # left outer edge of the left peak
        iL = peak_left
        steps = 0
        while (
            iL - 1 >= 0
            and profile_med[iL - 1] >= thr_left
            and steps < flank_max_px
        ):
            iL -= 1
            steps += 1

        # right outer edge of the right peak
        iR = peak_right
        steps = 0
        while (
            iR + 1 < len(profile_med)
            and profile_med[iR + 1] >= thr_right
            and steps < flank_max_px
        ):
            iR += 1
            steps += 1

        xL_final = int(xs_range[iL])
        xR_final = int(xs_range[iR])

    else:
        # --------------------------------------------------
        # 3D) Fallback old logic:
        # high plateau connected around center
        # --------------------------------------------------
        high_plateau = profile_med >= high_thr

        # close small gaps to keep U-shape connected
        if close_gap_px > 1:
            k = np.ones((1, close_gap_px), np.uint8)
            hp = high_plateau.astype(np.uint8).reshape(1, -1)
            hp = cv2.morphologyEx(hp, cv2.MORPH_CLOSE, k, iterations=1)
            high_plateau = hp.ravel().astype(bool)

        # if center is not high, take nearest high point
        if not high_plateau[center_idx]:
            high_idx = np.where(high_plateau & in_peak_window)[0]

            if high_idx.size == 0:
                high_idx = np.where(high_plateau)[0]

            if high_idx.size == 0:
                return None, None, None

            center_idx = int(high_idx[np.argmin(np.abs(high_idx - center_idx))])

        iL = center_idx
        while iL - 1 >= 0 and high_plateau[iL - 1]:
            iL -= 1

        iR = center_idx
        while iR + 1 < high_plateau.size and high_plateau[iR + 1]:
            iR += 1

        xL_final = int(xs_range[iL])
        xR_final = int(xs_range[iR])

    # sécurité largeur
    if (xR_final - xL_final + 1) < min_width:
        return None, None, None

    dbg = {
        "xL_Lbase": xL_final,
        "xR_Lbase": xR_final,
        "xC_Lbase": x_hint,
        "xA": xA,
        "xB": xB,
        "y_axes": y_axes,
        "y_top": y_top,
        "y_bottom": y_bottom,
        "high_thr": float(high_thr),
        "profile_med": profile_med,
        "xs_range": xs_range,
        "mode": mode,
        "selected_peaks": [int(xs_range[p]) for p in selected_peaks],
        "peak_left": int(xs_range[peak_left]) if peak_left is not None else None,
        "peak_right": int(xs_range[peak_right]) if peak_right is not None else None,
    }

    # ==================================================
    # 5) Debug outputs
    # ==================================================
    if debug_dir is not None and base is not None:
        vis = img_bgr.copy()

        # Draw horizontal axes
        for y_axis in y_axes:
            cv2.line(vis, (xA, y_axis), (xB, y_axis), (0, 255, 255), 2)

        # Final high plateau bounds in RED
        cv2.line(vis, (xL_final, 0), (xL_final, H - 1), (0, 0, 255), 3)
        cv2.line(vis, (xR_final, 0), (xR_final, H - 1), (0, 0, 255), 3)

        # Center in magenta
        cv2.line(vis, (x_hint, 0), (x_hint, H - 1), (255, 0, 255), 1)

        cv2.putText(
            vis,
            "L* high plateau -> basal bounds",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        imwrite_unicode(debug_dir / f"{base}_07_base_crop.png", vis)

        plt.figure(figsize=(11, 5))

        for k_i, prof in enumerate(smooth_profiles):
            plt.plot(xs_range, prof, alpha=0.55, label=f"axis y={y_axes[k_i]}")

        plt.plot(xs_range, profile_med, color="black", linewidth=2.5, label="median profile")
        plt.axhline(high_thr, color="red", linestyle="--", label="high plateau threshold")

        # Red bounds = final desired bounds
        plt.axvline(xL_final, color="red", linewidth=3, label="xL high plateau")
        plt.axvline(xR_final, color="red", linewidth=3, label="xR high plateau")

        plt.axvline(x_hint, color="magenta", linewidth=1, label="center")
        if len(selected_peaks) > 0:
            plt.scatter(
                xs_range[selected_peaks],
                profile_med[selected_peaks],
                color="blue",
                s=35,
                zorder=5,
                label="selected maxima"
            )

        plt.text(
            0.02,
            0.95,
            f"mode = {mode}",
            transform=plt.gca().transAxes,
            fontsize=10,
            verticalalignment="top"
        )

        plt.title("L* high plateau detection for basal bolting limits")
        plt.xlabel("x coordinate")
        plt.ylabel("L* smoothed")
        plt.legend()
        plt.tight_layout()
        plt.savefig(debug_dir / f"{base}_08_Lbase_profiles.png", dpi=150)
        plt.close()

    return xL_final, xR_final, dbg

def build_hybrid_otsu_whitecomp_base_mask(
    inter_mask255,
    otsu_mask255,
    xL,
    xR,
    params=BOLT_LAB,
    debug_dir=None,
    base=None,
    img_bgr=None
):
    """
    Build a hybrid bolting candidate mask.

    Upper part:
        Otsu ∩ white_comp  -> keeps white_comp filtering for upper bolting.

    Lower part:
        Otsu only, constrained between xL/xR -> restores darker basal bolting.
    """

    if inter_mask255 is None or otsu_mask255 is None:
        return inter_mask255

    m_otsu = otsu_mask255 > 0
    ys, xs = np.where(m_otsu)

    if xs.size < 20:
        return inter_mask255

    H, W = otsu_mask255.shape

    y_top = int(ys.min())
    y_bottom = int(ys.max())
    h = y_bottom - y_top + 1

    lower_frac = float(params.get("lbase_lower_otsu_frac", 0.45))
    y_split = int(y_bottom - lower_frac * h)
    y_split = int(np.clip(y_split, y_top, y_bottom))

    vertical_mask = np.zeros_like(otsu_mask255, dtype=np.uint8)
    vertical_mask[:, xL:xR + 1] = 255

    otsu_base = cv2.bitwise_and(otsu_mask255, vertical_mask)

    hybrid = inter_mask255.copy()

    # Lower part comes from Otsu, not from white_comp
    hybrid[y_split:y_bottom + 1, :] = otsu_base[y_split:y_bottom + 1, :]

    # Clean slightly
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    hybrid = cv2.morphologyEx(hybrid, cv2.MORPH_CLOSE, k, iterations=1)

    if debug_dir is not None and base is not None and img_bgr is not None:
        vis = img_bgr.copy()

        # upper/intersection in white
        vis = overlay_mask(vis, inter_mask255, color=(255, 255, 255), alpha=0.35)

        # lower restored Otsu base in yellow
        lower_debug = np.zeros_like(otsu_mask255)
        lower_debug[y_split:y_bottom + 1, :] = otsu_base[y_split:y_bottom + 1, :]
        vis = overlay_mask(vis, lower_debug, color=(0, 255, 255), alpha=0.55)

        cv2.line(vis, (0, y_split), (W - 1, y_split), (0, 165, 255), 2)
        cv2.line(vis, (xL, 0), (xL, H - 1), (0, 255, 0), 3)
        cv2.line(vis, (xR, 0), (xR, H - 1), (0, 255, 0), 3)

        cv2.putText(
            vis,
            "hybrid mask: top=intersection, bottom=Otsu base",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

    return hybrid

# Apply vertical continuity constraint to keep central stable region
def constrain_mask_by_lower_half_vertical_continuity(
        mask255,
        bottom_frac=0.20,
        low_half_frac=0.50,
        ignore_bottom_frac=0.2,
        min_coverage=0.95,
        gap_close_px=3,
        center_search_radius=10,
        min_band_height_px=12,
        anchor_mask255=None):
    """
    Vertical crop stable avec légère exclusion du bas irrégulier.
    """

    m = (mask255 > 0)
    ys, xs = np.where(m)

    if xs.size < 20:
        return mask255.copy(), None

    H, W = mask255.shape

    y_top = int(ys.min())
    y_bottom = int(ys.max())
    h = y_bottom - y_top + 1

    ignore_bottom_frac = float(ignore_bottom_frac)
    ignore_bottom_frac = np.clip(ignore_bottom_frac, 0.0, 0.20)

    y_analysis_bottom = int(y_bottom - ignore_bottom_frac * h)
    y_analysis_bottom = int(np.clip(y_analysis_bottom, y_top, y_bottom))

    # --------------------------------------------------
    # 1) Solid baseline levels in the low end
    #    but without capturing the very latest irregular low point
    # --------------------------------------------------
    y_base_low = int(y_bottom - bottom_frac * h)
    y_base_low = int(np.clip(y_base_low, y_top, y_bottom))

    keep_bottom = (ys >= y_base_low) & (ys <= y_analysis_bottom)

    # Fallback if the band becomes too small
    if keep_bottom.sum() < 10:
        keep_bottom = (ys >= y_base_low)

    if keep_bottom.sum() < 10:
        return mask255.copy(), None

    xs_bottom = xs[keep_bottom]

    xL0 = int(np.percentile(xs_bottom, 5))
    xR0 = int(np.percentile(xs_bottom, 95))

    if xR0 <= xL0:
        return mask255.copy(), None

    xC0 = int(round(0.5 * (xL0 + xR0)))

    # --------------------------------------------------
    # 2) lower half analyzed
    # --------------------------------------------------
    y_mid = int(y_bottom - low_half_frac * h)
    y_mid = max(y_top, y_mid)

    # analyzed range = y_mid -> y_analysis_bottom
    # if it becomes invalid, return to y_bottom
    if y_analysis_bottom <= y_mid:
        y_analysis_bottom = y_bottom

    band_h = y_analysis_bottom - y_mid + 1

    if band_h < min_band_height_px:
        return mask255.copy(), None

    valid_col = np.zeros(W, dtype=bool)
    coverage_arr = np.zeros(W, dtype=np.float32)

    col_first = np.full(W, -1, dtype=np.int32)
    col_last = np.full(W, -1, dtype=np.int32)
    col_has_data = np.zeros(W, dtype=bool)

    # --------------------------------------------------
    # 3) column-by-column test
    # --------------------------------------------------
    for x in range(xL0, xR0 + 1):

        col = (mask255[y_mid:y_analysis_bottom + 1, x] > 0).astype(np.uint8) * 255

        if col.sum() == 0:
            continue

        col2 = cv2.morphologyEx(
            col.reshape(-1, 1),
            cv2.MORPH_CLOSE,
            np.ones((gap_close_px, 1), np.uint8),
            iterations=1
        ).ravel()

        colb = (col2 > 0)
        idx = np.where(colb)[0]

        if idx.size == 0:
            continue

        i0 = int(idx.min())
        i1 = int(idx.max())

        col_first[x] = y_mid + i0
        col_last[x] = y_mid + i1
        col_has_data[x] = True

        span_len = i1 - i0 + 1

        if span_len < min_band_height_px:
            continue

        occ = int(colb[i0:i1 + 1].sum())
        coverage = occ / float(span_len)

        coverage_arr[x] = coverage

        if coverage >= min_coverage:
            valid_col[x] = True

    # --------------------------------------------------
    # 4) Find a valid column near the center
    # --------------------------------------------------
    xC = None

    for d in range(center_search_radius + 1):

        cand = []

        if xC0 - d >= xL0:
            cand.append(xC0 - d)

        if d > 0 and xC0 + d <= xR0:
            cand.append(xC0 + d)

        found = False

        for xc in cand:
            if valid_col[xc]:
                xC = xc
                found = True
                break

        if found:
            break

    if xC is None:
        xC = xC0

        return mask255.copy(), {
            "xL0": xL0,
            "xR0": xR0,
            "xC0": xC0,
            "xC": xC,
            "xL": xL0,
            "xR": xR0,
            "y_mid": y_mid,
            "y_bottom": y_bottom,
            "y_analysis_bottom": y_analysis_bottom,
            "y_ignore_bottom": y_analysis_bottom,
            "valid_col": valid_col,
            "coverage_arr": coverage_arr,
            "col_first": col_first,
            "col_last": col_last,
            "col_has_data": col_has_data,
            "fallback_used": True
        }

    # --------------------------------------------------
    # 5) Expansion to the left/right from the center
    # --------------------------------------------------
    xL = xC

    while xL - 1 >= xL0 and valid_col[xL - 1]:
        xL -= 1

    xR = xC

    while xR + 1 <= xR0 and valid_col[xR + 1]:
        xR += 1

    # --------------------------------------------------
    # Security :
    # if the vertical crop becomes too narrow,
    # we fall back to the base crop
    # --------------------------------------------------

    MIN_VERTICAL_WIDTH_PX = 25

    crop_width = xR - xL + 1

    if crop_width < MIN_VERTICAL_WIDTH_PX:

        xL = xL0
        xR = xR0

        fallback_used = True

    else:

        fallback_used = False


    # --------------------------------------------------
    # 6) constrained final mask
    # --------------------------------------------------
    vertical_mask = np.zeros_like(mask255, dtype=np.uint8)
    vertical_mask[:, xL:xR + 1] = 255

    constrained = cv2.bitwise_and(mask255, vertical_mask)

    dbg = {
        "xL0": xL0,
        "xR0": xR0,
        "xC0": xC0,
        "xC": xC,
        "xL": xL,
        "xR": xR,
        "y_mid": y_mid,
        "y_bottom": y_bottom,
        "y_analysis_bottom": y_analysis_bottom,
        "y_ignore_bottom": y_analysis_bottom,
        "valid_col": valid_col,      
        "coverage_arr": coverage_arr,
        "col_first": col_first,
        "col_last": col_last,
        "col_has_data": col_has_data,
        "fallback_used": fallback_used
    }

    return constrained, dbg


# Build a half-ellipse based on detected lateral bounds (xL/xR)
def build_half_ellipse_from_intersection(mask255, bottom_frac=0.10, center_search_halfwidth=8):
    """
    Construit une demi-ellipse supérieure à partir de inter_otsu_whitecomp.

    CONTRAINTES :
    - xL / xR = bornes de base
    - xC = milieu EXACT entre xL et xR
    - le point haut est recherché autour de xC mais xC NE BOUGE PAS
    - l'ellipse touche exactement xL et xR à la base
    """

    m = (mask255 > 0)
    ys, xs = np.where(m)

    if xs.size < 20:
        return None, None

    H, W = mask255.shape

    y_min = int(ys.min())
    y_max = int(ys.max())
    h = y_max - y_min + 1

    # --------------------------------------------------
    # 1) bornes de base sur les 10 % les plus bas
    # --------------------------------------------------
    y_thresh = int(y_max - bottom_frac * h)
    keep_bottom = (ys >= y_thresh)

    if keep_bottom.sum() < 10:
        return None, None

    xs_bottom = xs[keep_bottom]

    # bornes robustes
    xL = int(np.percentile(xs_bottom, 5))
    xR = int(np.percentile(xs_bottom, 95))

    if xR <= xL:
        return None, None

    # --------------------------------------------------
    # 2) CENTER : between green limits
    # --------------------------------------------------
    xC = int(round(0.5 * (xL + xR)))

    # --------------------------------------------------
    # 3) higher point
    # --------------------------------------------------
    best_y_top = None

    x0 = max(0, xC - center_search_halfwidth)
    x1 = min(W - 1, xC + center_search_halfwidth)

    # on cherche le y min dans une petite fenêtre centrale
    window = mask255[:, x0:x1+1]
    yy_w, xx_w = np.where(window > 0)

    if yy_w.size == 0:
        return None, None

    best_y_top = int(yy_w.min())
    y_top = best_y_top

    # --------------------------------------------------
    # 4) demi-ellipse :
    # sommet = (xC, y_top)
    # base   = (xL, y_max) et (xR, y_max)
    #
    # ellipse centrée en (xC, y_max)
    # --------------------------------------------------
    a = 0.5 * (xR - xL)
    b = float(y_max - y_top)

    if a < 5 or b < 5:
        return None, None

    yy_grid, xx_grid = np.indices((H, W), dtype=np.float32)

    ellipse_eq = ((xx_grid - xC) / a) ** 2 + ((yy_grid - y_max) / b) ** 2
    ellipse_mask = (ellipse_eq <= 1.0) & (yy_grid <= y_max)

    ellipse_mask_u8 = ellipse_mask.astype(np.uint8) * 255

    dbg = {
        "xL": int(xL),
        "xR": int(xR),
        "xC": int(xC),          # centre EXACT
        "y_top": int(y_top),
        "y_bottom": int(y_max),
        "y_thresh": int(y_thresh),
        "a": float(a),
        "b": float(b)
    }

    return ellipse_mask_u8, dbg

def save_half_ellipse_debug(img_bgr, inter_mask, ellipse_mask, dbg, out_path):
    """
    Debug :
    - inter_otsu_whitecomp en cyan
    - demi-ellipse en jaune
    - intersection finale en blanc
    - bornes / centre affichés
    """
    vis = img_bgr.copy()

    if inter_mask is not None:
        vis = overlay_mask(vis, inter_mask, color=(0, 220, 255), alpha=0.30)

    if ellipse_mask is not None:
        vis = overlay_mask(vis, ellipse_mask, color=(255, 255, 0), alpha=0.20)

    if inter_mask is not None and ellipse_mask is not None:
        final_mask = cv2.bitwise_and(inter_mask, ellipse_mask)
        vis = overlay_mask(vis, final_mask, color=(255, 255, 255), alpha=0.60)

    if dbg is not None:
        xL = dbg["xL"]
        xR = dbg["xR"]
        xC = dbg["xC"]
        y_top = dbg["y_top"]
        y_bottom = dbg["y_bottom"]
        y_thresh = dbg["y_thresh"]

        # verticale centrale
        cv2.line(vis, (xC, 0), (xC, vis.shape[0]-1), (255, 0, 255), 2)

        # bornes de base
        cv2.line(vis, (xL, 0), (xL, vis.shape[0]-1), (0, 255, 0), 2)
        cv2.line(vis, (xR, 0), (xR, vis.shape[0]-1), (0, 255, 0), 2)

        # point haut
        cv2.circle(vis, (xC, y_top), 7, (0, 0, 255), -1)

        # ligne seuil base
        cv2.line(vis, (0, y_thresh), (vis.shape[1]-1, y_thresh), (255, 255, 0), 1)

    imwrite_unicode(out_path, vis)

def constrain_mask_by_vertical_continuity(
        mask255,
        bottom_frac=0.10,
        low_half_frac=0.50,
        min_run_frac=0.85,
        gap_close_px=3):
    """
    Keep only columns that have strong vertical continuity in the lower half.
    """

    m = (mask255 > 0)
    ys, xs = np.where(m)

    if xs.size < 20:
        return mask255.copy(), None

    H, W = mask255.shape

    y_min = int(ys.min())
    y_bottom = int(ys.max())
    h = y_bottom - y_min + 1

    # --------------------------------------------------
    # BASE 
    # --------------------------------------------------
    y_base = int(y_bottom - bottom_frac * h)
    xs_bottom = xs[ys >= y_base]

    if xs_bottom.size < 10:
        return mask255.copy(), None

    xL0 = int(np.percentile(xs_bottom, 10))
    xR0 = int(np.percentile(xs_bottom, 90))

    width0 = xR0 - xL0

    if width0 > 350:
        xL0 = int(np.percentile(xs_bottom, 20))
        xR0 = int(np.percentile(xs_bottom, 80))
        width0 = xR0 - xL0   

    # thresholds for width
    WIDTH_MIN_PX = 200
    WIDTH_MAX_PX = 600

    if width0 < WIDTH_MIN_PX or width0 > WIDTH_MAX_PX:
        return mask255.copy(), {
            "xL0": xL0,
            "xR0": xR0,
            "width0": width0,
            "fallback_used": True,
            "reject_reason": "base_width_out_of_range"
        }

    xC = int((xL0 + xR0) / 2)

    # --------------------------------------------------
    # ZONE TEST = bottom
    # --------------------------------------------------
    y_mid = int(y_bottom - low_half_frac * h)

    valid = np.zeros(W, dtype=bool)

    for x in range(xL0, xR0 + 1):

        col = (mask255[y_mid:y_bottom+1, x] > 0).astype(np.uint8) * 255

        if col.sum() == 0:
            continue

        col = cv2.morphologyEx(
            col.reshape(-1, 1),
            cv2.MORPH_CLOSE,
            np.ones((gap_close_px, 1), np.uint8)
        ).ravel()

        colb = (col > 0)

        if not colb[-1]:
            continue

        j = len(colb) - 1
        while j >= 0 and colb[j]:
            j -= 1

        run_len = len(colb) - (j + 1)
        frac = run_len / len(colb)

        if frac >= min_run_frac:
            valid[x] = True

    if not valid[xC]:
        return mask255.copy(), None

    xL = xC
    while xL - 1 >= xL0 and valid[xL - 1]:
        xL -= 1

    xR = xC
    while xR + 1 <= xR0 and valid[xR + 1]:
        xR += 1

    out = np.zeros_like(mask255)
    out[:, xL:xR+1] = mask255[:, xL:xR+1]

    return out, {
        "xL": xL,
        "xR": xR,
        "xC": xC,
        "y_mid": y_mid,
        "y_bottom": y_bottom,
        "base_width_px": width0
    }


def build_half_ellipse_from_bounds(mask255, xL, xR, center_search_halfwidth=8):
    """
    Construit une demi-ellipse à partir de bornes xL/xR déjà fixées.
    """
    m = (mask255 > 0)
    ys, xs = np.where(m)

    if xs.size < 20:
        return None, None

    H, W = mask255.shape

    y_bottom = int(ys.max())
    xC = int(round(0.5 * (xL + xR)))

    # recherche du point haut dans la petite fenêtre centrale
    x0 = max(0, xC - center_search_halfwidth)
    x1 = min(W - 1, xC + center_search_halfwidth)

    window = mask255[:, x0:x1+1]
    yy_w, xx_w = np.where(window > 0)

    if yy_w.size == 0:
        return None, None

    y_top = int(yy_w.min())

    a = 0.5 * (xR - xL)
    b = float(y_bottom - y_top)

    if a < 5 or b < 5:
        return None, None

    yy_grid, xx_grid = np.indices((H, W), dtype=np.float32)

    ellipse_eq = ((xx_grid - xC) / a) ** 2 + ((yy_grid - y_bottom) / b) ** 2
    ellipse_mask = (ellipse_eq <= 1.0) & (yy_grid <= y_bottom)

    dbg = {
        "xL": int(xL),
        "xR": int(xR),
        "xC": int(xC),
        "y_top": int(y_top),
        "y_bottom": int(y_bottom),
        "a": float(a),
        "b": float(b)
    }

    return ellipse_mask.astype(np.uint8) * 255, dbg

# Compute plant volume using 3 geometric approximations and optional weight
def compute_volumes_and_weight(height_cm, height_bis_cm, width_cm, top_area_cm2=None, density=None):
    """
    Compute raw and cut-area-corrected plant volume estimates.

    Raw volumes are based on simple geometric approximations using the full cut object.
    Corrected volumes are multiplied by:

        Cut_area_ratio = Cut_Area_cm2 / (Cut_Height_cm * Cut_Width_cm)

    This ratio represents how much of the bounding rectangle is actually occupied
    by the segmented cut object.
    """

    empty = {
        "Volume_V1_cm3": None,
        "Volume_V1_bis_cm3": None,

        "Volume_V2_cm3": None,
        "Volume_V2_bis_cm3": None,

        "Volume_V3_cm3": None,
        "Volume_V3_bis_cm3": None,

        "Weight_V1_g": None,
        "Weight_V2_g": None,
        "Weight_V3_g": None,
    }

    if height_cm is None or width_cm is None:
        return empty

    H_old = float(height_cm)
    H_bis = float(height_bis_cm) if height_bis_cm is not None else None
    W = float(width_cm)

    if H_old <= 0 or W <= 0:
        return empty

    # =========================
    # Raw volume estimates
    # =========================

    # V1: ellipsoid-like approximation using width as main horizontal diameter
    V1 = (4 / 3) * np.pi * (W / 2) ** 2 * (H_old / 2)
 
    # V2: alternative ellipsoid-like approximation giving more weight to height
    V2 = (4 / 3) * np.pi * (H_old / 2) ** 2 * (W / 2)

    if H_bis is not None and H_bis > 0:
        V1_bis = (4 / 3) * np.pi * (W / 2) ** 2 * (H_bis / 2)

        V2_bis = (4 / 3) * np.pi * (H_bis / 2) ** 2 * (W / 2)

    else:

        V1_bis = None
        V2_bis = None

    # V3: top projected area multiplied by cut-object height
    if top_area_cm2 is not None:
        V3 = (4 / 3) * float(top_area_cm2) * (H_old / 2)
    else:
        V3 = None
    if top_area_cm2 is not None and H_bis is not None:
        V3_bis = (4 / 3) * float(top_area_cm2) * (H_bis / 2)
    else:
        V3_bis = None

    # =========================
    # Weight conversion
    # =========================
    if density is not None:
        W1 = V1 * density if V1 is not None else None
        W2 = V2 * density if V2 is not None else None
        W3 = V3 * density if V3 is not None else None
    else:
        W1 = None
        W2 = None
        W3 = None


    return {
        "Volume_V1_cm3": V1,
        "Volume_V1_bis_cm3": V1_bis,
        "Volume_V2_cm3": V2,
        "Volume_V2_bis_cm3": V2_bis,
        "Volume_V3_cm3": V3,
        "Volume_V3_bis_cm3": V3_bis,
        "Weight_V1_g": W1,
        "Weight_V2_g": W2,
        "Weight_V3_g": W3,
    }

# Safely extract max value from grouped dataframe column
def safe_group_max(g, col):
    if col not in g.columns:
        return None
    s = g[col].dropna()
    if len(s) == 0:
        return None
    return s.max()

def debug_homogeneous_seed(
    img_bgr,
    obj_mask255,
    otsu_mask255,
    debug_dir=None,
    base=None
):

    obj = (obj_mask255 > 0)
    otsu = (otsu_mask255 > 0)

    ys_o, xs_o = np.where(otsu)

    if xs_o.size < 100:
        return None

    # --------------------------------------------------
    # centre de la PLUS GROSSE COMPOSANTE OTSU
    # --------------------------------------------------

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(
        otsu.astype(np.uint8),
        8
    )

    if num <= 1:
        return None

    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    x0 = int(centroids[k][0])
    y0 = int(centroids[k][1])

    # --------------------------------------------------
    # Lab
    # --------------------------------------------------

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    L = lab[:, :, 0].astype(np.float32)
    A = lab[:, :, 1].astype(np.float32)
    B = lab[:, :, 2].astype(np.float32)

    # --------------------------------------------------
    # std locale
    # --------------------------------------------------

    def local_std(img, k=11):

        mu = cv2.blur(img, (k, k))
        mu2 = cv2.blur(img * img, (k, k))

        var = np.maximum(0.0, mu2 - mu * mu)

        return np.sqrt(var)

    stdL = local_std(L, 11)
    stdA = local_std(A, 11)
    stdB = local_std(B, 11)

    # --------------------------------------------------
    # texture
    # --------------------------------------------------

    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, 3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, 3)

    tex = cv2.magnitude(gx, gy)

    # --------------------------------------------------
    # seed OTSU
    # --------------------------------------------------

    Ls = float(L[y0, x0])
    As = float(A[y0, x0])
    Bs = float(B[y0, x0])

    # --------------------------------------------------
    # homogénéité couleur
    # --------------------------------------------------

    homogeneous = (
        (np.abs(L - Ls) < 22)
        &
        (np.abs(A - As) < 10)
        &
        (np.abs(B - Bs) < 10)
        &
        (stdL < np.percentile(stdL[obj], 60))
        &
        (tex < np.percentile(tex[obj], 60))
        &
        obj
    )

    homogeneous = homogeneous.astype(np.uint8) * 255
    homogeneous = cv2.bitwise_and(
        homogeneous.astype(np.uint8)*255,
        otsu_mask255
    )
    homogeneous = keep_largest_component(homogeneous)

    # --------------------------------------------------
    # debug
    # --------------------------------------------------

    if debug_dir is not None and base is not None:

        vis = overlay_mask(
            img_bgr,
            homogeneous,
            color=(0, 255, 255),
            alpha=0.60
        )

        cv2.circle(
            vis,
            (x0, y0),
            8,
            (0, 0, 255),
            -1
        )

        imwrite_unicode(
            debug_dir / f"{base}_05_homogeneous_heart.png",
            vis
        )

    return homogeneous

# =========================================================
# PROCESS SINGLE IMAGE
# =========================================================
# Process a single image: segmentation, feature extraction, bolting, debug outputs
def process_one_image(img_path: Path, out_seg_dir: Path, global_px_per_cm=None, label_w_cm=None, label_h_cm=None):
    img0 = imread_unicode(img_path)
    if img0 is None:
        return None

    img = crop_sides(img0, CROP_SIDE_FRAC)

    view = detect_view_from_name(img_path.name)

    calib_info = None
    label_box_pts = None

    if view == "top":
        px_local, label_box_pts, label_angle, calib_info = \
            detect_label_px_per_cm(img, debug=True, label_w_cm=label_w_cm, label_h_cm=label_h_cm)

    px_per_cm = global_px_per_cm if global_px_per_cm is not None else None

    meta = parse_name_metadata(img_path.name)
    variety = meta["Variety"]
    plot = meta["Plot"]
    plant = meta["Plant"]
    lettuce_id = f"{meta['SessionID']}_{variety}_{plot}_{plant}"

    obj_mask = segment_object_nonblue(img)
    if obj_mask is None or (obj_mask > 0).sum() == 0:
        return None

    area_px, area_cm2 = area_cm2_from_mask(obj_mask, px_per_cm)

    vis_obj = draw_object_contour(img, obj_mask)

    if label_box_pts is not None:
        cv2.polylines(
            vis_obj,
            [label_box_pts.reshape((-1, 1, 2))],
            True,
            (255, 255, 0),
            2
        )

        if px_per_cm is not None:
            txt = f"px/cm={px_per_cm:.2f}"
            cv2.putText(
                vis_obj,
                txt,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

        if calib_info is not None:
            txt2 = (
                f"label px: {calib_info['label_long_px']:.0f} x "
                f"{calib_info['label_short_px']:.0f}"
            )
            cv2.putText(
                vis_obj,
                txt2,
                (30, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 0),
                2,
                cv2.LINE_AA
            )

    
    row = dict(
        image=img_path.name,
        lettuce_id=lettuce_id,
        Variety=variety,
        Plot=plot,
        Plant=plant,
        view=view,

        # areas in cm²
        TopArea_cm2=None,
        Bottom_Area_cm2=None,
        Cut_Area_cm2=None,

        # cut dimensions in cm
        Cut_Height_cm=None,
        Cut_Width_cm=None,

        # bolting
        Cut_Height_To_BoltingBase_cm=None,
        Bolting_height=None,
        Bolting_Width=None,
        Bolting_Area_cm2=None,

        # cut dimensions in pixels
        Cut_Height_px=None,
        Cut_Width_px=None,

        # areas in pixels
        TopArea_px=None,
        Bottom_Area_px=None,
        Cut_Area_px=None,

        # bolting px
        Cut_Height_To_BoltingBase_px=None,
    )

    if view == "top":
        row["TopArea_cm2"] = area_cm2
        row["TopArea_px"] = area_px
        imwrite_unicode(out_seg_dir / f"{img_path.stem}_Top_obj.png", vis_obj)

    elif view in ["bottom_raw", "bottom_clean"]:
        row["Bottom_Area_cm2"] = area_cm2
        row["Bottom_Area_px"] = area_px
        imwrite_unicode(out_seg_dir / f"{img_path.stem}_Bottom_obj.png", vis_obj)

    elif view == "cut":
        cut_dims = cut_object_dimensions_cm_from_mask(obj_mask, px_per_cm)
        row.update(cut_dims)
        row["Cut_Height_px"] = cut_dims["Cut_Height_px"]
        row["Cut_Width_px"] = cut_dims["Cut_Width_px"]
        row["Object_Top_Center_y"] = cut_dims["Object_Top_Center_y"]
        row["Object_Bottom_Center_y"] = cut_dims["Object_Bottom_Center_y"]

        base = img_path.stem

        half_ellipse_mask, metrics = detect_bolting_lab_texture(
            img, obj_mask, px_per_cm=px_per_cm, params=BOLT_LAB,
            debug_dir=out_seg_dir, base=base, debug=True
        )
        overlay = draw_object_contour(img, obj_mask)
        row["Cut_Area_cm2"] = area_cm2
        row["Cut_Area_px"] = area_px
        if half_ellipse_mask is not None and metrics is not None:
            overlay = overlay_mask(overlay, half_ellipse_mask, color=(255, 255, 255), alpha=0.45)
            imwrite_unicode(out_seg_dir / f"{img_path.stem}_11_Final_halfellipse_mask.png", half_ellipse_mask)
            row.update({
                "Bolting_height": metrics.get("Bolting_height"),
                "Bolting_Width": metrics.get("Bolting_Width"),
            })
            row["bolting_height_px"] = metrics.get("bolting_height_px")
            row["bolting_width_px"] = metrics.get("bolting_width_px")
            row["half_ellipse_area_px"] = metrics.get("half_ellipse_area_px")
            row["half_ellipse_y_base"] = metrics.get("half_ellipse_y_base")
        # =========================
        # AREA MONTAISON
        # =========================

        if half_ellipse_mask is not None:
            bolt_area_px = (half_ellipse_mask > 0).sum()

            if px_per_cm is not None and px_per_cm > 0:
                bolt_area_cm2 = bolt_area_px / (px_per_cm ** 2)
            else:
                bolt_area_cm2 = None

            row["Bolting_Area_cm2"] = bolt_area_cm2
        else:
            row["Bolting_Area_cm2"] = None

        imwrite_unicode(out_seg_dir / f"{img_path.stem}_11_Final_halfellipse.png", overlay)
        imwrite_unicode(out_seg_dir / f"{img_path.stem}_01_Cutin2_obj.png", vis_obj)
        h_px = cut_dims["Cut_Height_px"]
        w_px = cut_dims["Cut_Width_px"]

        vis_dim = draw_object_contour(img, obj_mask)
        cv2.putText(vis_dim, f"H={h_px:.0f}px W={w_px:.0f}px",
                    (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0,255,255), 2, cv2.LINE_AA)


    return row



def resolve_output_dir(input_dir, output_dir=None):
    input_dir = Path(input_dir).expanduser()
    if output_dir is None or str(output_dir).strip() == "":
        return input_dir / "output"

    output_dir = Path(output_dir).expanduser()
    if not output_dir.is_absolute():
        return input_dir / output_dir
    return output_dir


# =========================================================
# FOLDER PROCESS 
# =========================================================
# Process all images, aggregate per plant, compute volumes and export CSV results
def process_folder(input_dir, output_dir, reference_image=None, label_w_cm=None, label_h_cm=None):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seg_dir = output_dir / "segmented"
    seg_dir.mkdir(parents=True, exist_ok=True)

    images = [
        p for p in input_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]
        and "colorchecker" not in p.stem.lower()
        and "colorchart" not in p.stem.lower()
        and "qp" not in p.stem.lower()
    ]

    if reference_image is not None:
        try:
            global_px_per_cm, calib_values = estimate_px_per_cm_from_reference(
                reference_image,
                label_w_cm=label_w_cm,
                label_h_cm=label_h_cm,
            )
            print(f"[INFO] calibration reference px/cm = {global_px_per_cm:.4f}")
            print(f"[INFO] calibration reference info = {calib_values}")
        except Exception as exc:
            print(f"[WARN] calibration reference failed: {exc}")
            global_px_per_cm, calib_values = estimate_global_px_per_cm_from_first_plants(
                images,
                n_images=10,
                label_w_cm=label_w_cm,
                label_h_cm=label_h_cm,
            )
    else:
        global_px_per_cm, calib_values = estimate_global_px_per_cm_from_first_plants(
            images,
            n_images=10,
            label_w_cm=label_w_cm,
            label_h_cm=label_h_cm,
        )

        if global_px_per_cm is not None:
            print(f"[INFO] calibration globale px/cm = {global_px_per_cm:.4f}")

            if isinstance(calib_values, dict):
                print("[INFO] calibration reference info:")
                for k, v in calib_values.items():
                    if isinstance(v, (int, float, np.integer, np.floating)):
                        print(f"  {k}: {float(v):.4f}")
                    else:
                        print(f"  {k}: {v}")

            elif isinstance(calib_values, (list, tuple, np.ndarray)):
                print(f"[INFO] valeurs individuelles = {[round(float(v), 4) for v in calib_values]}")

            else:
                print(f"[INFO] calibration values = {calib_values}")

        else:
            print("[WARN] calibration globale impossible, fallback sur detection locale")

    rows = []
    for p in images:
        print(f"[INFO] processing {p.name}")
        r = process_one_image(
            p,
            seg_dir,
            global_px_per_cm=global_px_per_cm,
            label_w_cm=label_w_cm,
            label_h_cm=label_h_cm,
        )
        if r is not None:
            rows.append(r)

    if not rows:
        print("[ERR] aucun resultat image")
        return

    df = pd.DataFrame(rows)

    agg_rows = []
    for lettuce_id, g in df.groupby("lettuce_id", dropna=False):
        first = g.iloc[0]

        top_area = safe_group_max(g, "TopArea_cm2")
        bottom_area = safe_group_max(g, "Bottom_Area_cm2")
        cut_area = safe_group_max(g, "Cut_Area_cm2")

        top_area_px = safe_group_max(g, "TopArea_px")
        bottom_area_px = safe_group_max(g, "Bottom_Area_px")
        cut_area_px = safe_group_max(g, "Cut_Area_px")

        bolting_height = safe_group_max(g, "Bolting_height")
        bolting_width = safe_group_max(g, "Bolting_Width")
        bolting_area = safe_group_max(g, "Bolting_Area_cm2")

        H_old = safe_group_max(g, "Cut_Height_cm")
        W = safe_group_max(g, "Cut_Width_cm")
        Cut_Height_px = safe_group_max(g, "Cut_Height_px")
        Cut_Width_px = safe_group_max(g, "Cut_Width_px")
        object_top_y = safe_group_max(g, "Object_Top_Center_y")
        half_ellipse_y_base = safe_group_max(g, "half_ellipse_y_base")

        bolting_height_px = safe_group_max(g, "bolting_height_px")
        bolting_width_px = safe_group_max(g, "bolting_width_px")

        half_ellipse_area_px = safe_group_max(g, "half_ellipse_area_px")
  
        if (
            object_top_y is not None
            and half_ellipse_y_base is not None
        ):
            H_bis_px = float(half_ellipse_y_base - object_top_y)

            if global_px_per_cm is not None and global_px_per_cm > 0:
                H_bis_cm = H_bis_px / global_px_per_cm
            else:
                H_bis_cm = None

        else:
            H_bis_px = None
            H_bis_cm = None



        # =========================
        # GEOMETRIC FEATURES
        # =========================
        def safe_div(a, b):
            return a / b if (a is not None and b is not None and b != 0) else None

        bolting_ratio_height = safe_div(bolting_height, H_bis_cm)

        volumes = compute_volumes_and_weight(
            height_cm=H_old,
            height_bis_cm=H_bis_cm,
            width_cm=W,
            top_area_cm2=top_area,
            density=None
        )


        agg_rows.append({
            "Variety": first.get("Variety", ""),
            "Plot": first.get("Plot", ""),
            "Plant": first.get("Plant", ""),
            "Image": first.get("image", ""),
            "px_per_cm": global_px_per_cm,

            **volumes,

            "TopArea_cm²": top_area,
            "Bottom_Area_cm²": bottom_area,
            "Cut_Area_cm2": cut_area,
            "Cut_Height_cm": H_old,
            "Cut_Height_To_BoltingBase_cm": H_bis_cm,
            "Cut_Width_cm": W,

            "Bolting_height_cm": bolting_height,
            "Bolting_Width_cm": bolting_width,
            "Bolting_Area_cm2": bolting_area,
            "Bolting_ratio_height": bolting_ratio_height,

            "TopArea_px": top_area_px,
            "Bottom_Area_px": bottom_area_px,
            "Cut_Area_px": cut_area_px,
            "Cut_Height_px": Cut_Height_px,
            "Cut_Height_To_BoltingBase_px": H_bis_px,
            "Cut_Width_px": Cut_Width_px,

            "bolting_height_px": bolting_height_px,
            "bolting_width_px": bolting_width_px,
            "half_ellipse_area_px": half_ellipse_area_px,
        })
        
    final_cols = [

        # =====================
        # Plant information
        # =====================
        "Image",
        "Variety",
        "Plot",
        "Plant",

        # =====================
        # Calibration
        # =====================
        "px_per_cm",

        # =====================
        # Measurements in cm / cm²
        # =====================
        "TopArea_cm²",
        "Bottom_Area_cm²",

        "Cut_Area_cm2",
        "Cut_Height_cm",
        "Cut_Height_To_BoltingBase_cm",
        "Cut_Width_cm",

        "Bolting_height_cm",
        "Bolting_Width_cm",
        "Bolting_Area_cm2",
        "Bolting_ratio_height",

        # =====================
        # Volumes
        # =====================
        "Volume_V1_cm3",
        "Volume_V1_bis_cm3",
        "Volume_V2_cm3",
        "Volume_V2_bis_cm3",
        "Volume_V3_cm3",
        "Volume_V3_bis_cm3",

        # =====================
        # Measurements in pixels
        # =====================
        "TopArea_px",
        "Bottom_Area_px",

        "Cut_Area_px",
        "Cut_Height_px",
        "Cut_Height_To_BoltingBase_px",
        "Cut_Width_px",

        "bolting_height_px",
        "bolting_width_px",
        "half_ellipse_area_px",
    ]
    df_final = pd.DataFrame(agg_rows, columns=final_cols)
    df_final.to_csv(output_dir / "lettuce_image_results.csv", index=False, encoding="utf-8-sig")

    print("[OK] done")
    print(f"[OK] CSV propre : {output_dir / 'lettuce_image_results.csv'}")



def run_analysis(input_dir, output_dir=None, reference_image=None, label_w_cm=None, label_h_cm=None, status_cb=None):
    input_dir = Path(input_dir).expanduser()
    output_dir = resolve_output_dir(input_dir, output_dir)
    if status_cb is not None:
        status_cb(f"Starting analysis for {input_dir}")
    process_folder(
        input_dir,
        output_dir,
        reference_image=reference_image,
        label_w_cm=label_w_cm,
        label_h_cm=label_h_cm,
    )
    if status_cb is not None:
        status_cb(f"Analysis completed. Results saved in {output_dir}")
    return output_dir


class LettuceAnalysisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lettuce Image Analysis App")
        self.geometry("1200x700")
        self.minsize(1040, 620)
        self.resizable(True, True)

        self.input_var = tk.StringVar(value=INPUT_DEFAULT)
        self.output_var = tk.StringVar(value=OUTPUT_DEFAULT)
        self.qp_image_var = tk.StringVar(value=QP_IMAGE_PATH_DEFAULT)
        self.width_var = tk.StringVar()
        self.height_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Select the input folder, a ColorChecker image, and label dimensions.")

        self._build_ui()

    def _build_ui(self):
        tk.Label(self, text="Lettuce image analysis", font=("Segoe UI", 16, "bold")).pack(pady=(12, 8))

        frame = tk.Frame(self, padx=16, pady=8)
        frame.pack(fill="both", expand=True)

        tk.Label(frame, text="Input folder").grid(row=0, column=0, sticky="w", pady=4)
        input_entry = tk.Entry(frame, textvariable=self.input_var, width=70)
        input_entry.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        tk.Button(frame, text="Browse", command=self._browse_input).grid(row=1, column=1)

        tk.Label(frame, text="Output folder (defaults to <input>/output)").grid(row=2, column=0, sticky="w", pady=(10, 4))
        output_entry = tk.Entry(frame, textvariable=self.output_var, width=70)
        output_entry.grid(row=3, column=0, sticky="ew", padx=(0, 8))
        tk.Button(frame, text="Browse", command=self._browse_output).grid(row=3, column=1)

        tk.Label(frame, text="ColorChecker image file").grid(row=4, column=0, sticky="w", pady=(10, 4))
        qp_entry = tk.Entry(frame, textvariable=self.qp_image_var, width=70)
        qp_entry.grid(row=5, column=0, sticky="ew", padx=(0, 8))
        tk.Button(frame, text="Browse", command=self._browse_qp_image).grid(row=5, column=1)

        tk.Label(frame, text="Label width (cm)").grid(row=6, column=0, sticky="w", pady=(10, 4))
        tk.Entry(frame, textvariable=self.width_var, width=20).grid(row=7, column=0, sticky="w")

        tk.Label(frame, text="Label height (cm)").grid(row=6, column=1, sticky="w", pady=(10, 4))
        tk.Entry(frame, textvariable=self.height_var, width=20).grid(row=7, column=1, sticky="w")

        button_row = tk.Frame(frame)
        button_row.grid(row=8, column=0, columnspan=2, sticky="w", pady=(16, 8))
        self.run_button = tk.Button(button_row, text="Start analysis", command=self._start_analysis, width=18)
        self.run_button.pack(side="left")

        tk.Label(frame, textvariable=self.status_var, wraplength=760, justify="left", fg="#23527c").grid(row=9, column=0, columnspan=2, sticky="w", pady=(8, 0))

        frame.columnconfigure(0, weight=1)

    def _browse_input(self):
        folder = filedialog.askdirectory(title="Select the folder containing lettuce images")
        if folder:
            self.input_var.set(folder)
            if not self.output_var.get().strip():
                self.output_var.set(str(Path(folder) / "output"))

    def _browse_output(self):
        folder = filedialog.askdirectory(title="Select the output folder")
        if folder:
            self.output_var.set(folder)

    def _browse_qp_image(self):
        file_path = filedialog.askopenfilename(
            title="Select the ColorChecker image file",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*")]
        )
        if file_path:
            self.qp_image_var.set(file_path)

    def _start_analysis(self):
        input_dir = self.input_var.get().strip()
        if not input_dir:
            messagebox.showerror("Missing folder", "Please select an input folder.")
            return

        qp_image_path = self.qp_image_var.get().strip()
        if not qp_image_path:
            messagebox.showerror("Missing ColorChecker image", "Please select the ColorChecker image file.")
            return

        try:
            label_w = float(self.width_var.get())
            label_h = float(self.height_var.get())
        except ValueError:
            messagebox.showerror("Invalid values", "Please enter valid numeric values for the label size.")
            return

        self.run_button.config(state="disabled")
        self.status_var.set("Analysis is running. This can take a few minutes...")

        thread = threading.Thread(
            target=self._run_analysis,
            args=(input_dir, self.output_var.get().strip(), qp_image_path, label_w, label_h),
            daemon=True,
        )
        thread.start()

    def _run_analysis(self, input_dir, output_dir, reference_image, label_w, label_h):
        try:
            output_path = run_analysis(
                input_dir,
                output_dir=output_dir,
                reference_image=reference_image,
                label_w_cm=label_w,
                label_h_cm=label_h,
                status_cb=self._update_status,
            )
            self.after(0, lambda output_path=output_path: self._finish_success(output_path))
        except Exception as exc:
            self.after(0, lambda exc=exc: self._finish_error(exc))

    def _update_status(self, message):
        self.after(0, lambda: self.status_var.set(message))

    def _finish_success(self, output_path):
        self.run_button.config(state="normal")
        self.status_var.set(f"Analysis completed. Results saved in {output_path}")
        messagebox.showinfo("Done", f"Analysis completed.\nResults folder: {output_path}")

    def _finish_error(self, exc):
        self.run_button.config(state="normal")
        self.status_var.set("Analysis failed.")
        messagebox.showerror("Analysis failed", str(exc))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lettuce analysis pipeline")
    parser.add_argument("--input", default=str(INPUT_DEFAULT))
    parser.add_argument("--output", default="")
    parser.add_argument("--label-width-cm", type=float, default=None)
    parser.add_argument("--label-height-cm", type=float, default=None)
    parser.add_argument("--gui", action="store_true", help="Show the graphical interface")
    args = parser.parse_args()

    if args.gui or len(sys.argv) == 1:
        app = LettuceAnalysisApp()
        app.mainloop()
    else:
        output_dir = resolve_output_dir(args.input, args.output)

        process_folder(
            args.input,
            output_dir,
            reference_image=None,
            label_w_cm=args.label_width_cm,
            label_h_cm=args.label_height_cm,
        )


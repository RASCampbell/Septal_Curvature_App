"""
Septal curvature ratio from a 4D SAX segmentation mask (ported from auto_septal_curvature.ipynb).

Usage:
    from septal_curvature import calculate_septal_curvature_ratio, calculate_septal_curvature_all_frames

    # End-systole only (dict)
    results = calculate_septal_curvature_ratio(mask_path, output_dir='septal_curvature_plots')
    results['septal_curvature_ratio']

    # Every frame of the cardiac cycle (pandas DataFrame, one row per frame)
    df = calculate_septal_curvature_all_frames(mask_path, output_dir='septal_curvature_plots')
    df[['frame', 'is_es', 'septal_curvature_ratio']]

Labels: 1 = LV bloodpool, 2 = RV bloodpool, 3 = LV myo, 4 = RV myo.

Steps (per frame):
1. Load the 4D mask (H, W, S, T) and orient slices base-to-apex. End-systole (ES) = frame with the smallest LV
   bloodpool volume. Measurement slice = the middle of the slices containing both LV and RV.
2. Resample that slice in-plane (default 0.5 mm pixels; smoothed signed distance maps for the mask, cubic for the
   image). The slice is NOT rotated.
3. Box frame from the LV -> RV bloodpool centre-of-mass vector: e_right = from the RV towards the LV (septum ->
   lateral wall), e_down = e_right turned 90 degrees clockwise as displayed. 'Left' = septal (RV) side throughout.
   The box around the LV bloodpool has its sides parallel to e_right and e_down (auto_septal_curvature_use_underlying_
   image.ipynb).

Three measures on that slice:
- septal_curvature_ratio (mask): the first/last LV bloodpool pixels along the two box diagonals give the top-left,
  bottom-left, top-right and bottom-right points. The LV bloodpool boundary is traced between the left points (septum)
  and the right points (free wall), and its top, middle and bottom points are moved along e_right to the centre of
  the LV myo. A circle is fitted through the 3 points of each wall; curvature = 1 / radius, signed so a wall bowing
  outwards from the LV is +ve and a wall bowing into the LV is -ve. Ratio = septal / free-wall curvature.
- septal_curvature_area_norm (mask): the same septal curvature x the equivalent radius (sqrt(area / pi)) of the region
  enclosed by the LV myo skeleton. Dimensionless; ~1 for a round LV, ~0 for a flat septum, < 0 for a septum bowing
  into the LV.
- septal_curvature_image (only if an image is given): all 3 septal points are the LV bloodpool -> myo edge found on the
  IMAGE (sigmoid fit, edge_sharpness.py), searching outwards from the box centre:
    top / bottom: along two lines through the box centre, each turned inside its box diagonal (towards e_right) by
                  DIAGONAL_INSET_FRACTION (10%) of the angle between the diagonals at the septum;
    middle:       along the line through the box centre parallel to the LV -> RV vector.
  A failed fit falls back to the mask's LV bloodpool edge on that line. Septal curvature x the equivalent radius of
  the (holes filled) LV bloodpool, sqrt(area / pi). Dimensionless, as septal_curvature_area_norm.
"""
import math
import os

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes, center_of_mass
from skimage.morphology import skeletonize

from mask_smooth import rotate_mask_sdf, rotate_slice


# ---------------------------------------------------------------------------------------------------------------------
# 1. Loading, end-systole and slice selection
# ---------------------------------------------------------------------------------------------------------------------

def orient_base_to_apex_4d(mask, verbose=False):
    """
    Ensure the slices of a 4D mask (T, H, W, S) are ordered base to apex, assuming the base has a larger bloodpool
    (labels 1 and 2) than the apex. Uses the first timepoint. Returns (mask, whether the slices were flipped).
    """
    mask_3d = mask[0].astype(np.int8)
    bloodpool_slices = []
    for i in range(mask_3d.shape[2]):
        bloodpool_size = np.sum((mask_3d[:, :, i] == 1) | (mask_3d[:, :, i] == 2))
        if bloodpool_size > 0:
            bloodpool_slices.append((i, bloodpool_size))
    if len(bloodpool_slices) < 4:
        if verbose:
            print("Not enough slices with bloodpool present to determine orientation. Skipping orientation check.")
        return mask, False
    first_avg = np.mean([size for _, size in bloodpool_slices[:2]])
    last_avg = np.mean([size for _, size in bloodpool_slices[-2:]])
    if first_avg < last_avg:
        mask = np.flip(mask, axis=3)
        if verbose:
            print("Flipped mask to ensure base-to-apex orientation.")
        return mask, True
    if verbose:
        print("Mask already in base-to-apex orientation.")
    return mask, False


def load_mask_4d(mask_path, verbose=False):
    """
    Load a 4D mask (T, H, W, S) as integer labels, oriented base to apex.
    Returns (mask, in-plane pixel spacing (H, W) in mm, whether the slices were flipped).
    """
    nii = nib.load(mask_path)
    mask = np.rint(nii.get_fdata()).astype(np.int16)
    spacing = tuple(float(s) for s in nii.header.get_zooms()[:2])
    if verbose:
        print(f'Loaded mask from {mask_path} with shape {mask.shape}, in-plane spacing {spacing} mm, '
              f'labels {np.unique(mask)}')
    mask, flipped = orient_base_to_apex_4d(mask, verbose=verbose)
    return mask, spacing, flipped


def load_image_4d(image_path, frame_offset, n_frames, flipped):
    """
    Load the cine image matching a cycle-selected mask: the (H, W, S, T) image as (T, H, W, S), frames
    frame_offset:frame_offset + n_frames, with the slices flipped if the mask's were (see load_mask_4d).
    """
    image = np.transpose(nib.load(image_path).get_fdata(dtype=np.float32), (3, 0, 1, 2))
    image = image[frame_offset:frame_offset + n_frames]
    if len(image) != n_frames:
        raise ValueError(f"{image_path}: only {len(image)} frames from offset {frame_offset}, mask has {n_frames}.")
    return np.flip(image, axis=3) if flipped else image


def es_frame_index(mask_4d, lv_label=1):
    """End-systolic frame of a (T, H, W, S) mask: the frame with the smallest LV bloodpool volume."""
    return int(np.argmin([np.count_nonzero(mask_4d[t] == lv_label) for t in range(mask_4d.shape[0])]))


def mid_lv_rv_slice(mask_3d, lv_label=1, rv_label=2):
    """Index of the middle slice of those (H, W, S) slices that contain both LV and RV (None if there are none)."""
    slices_with_lv_rv = [s for s in range(mask_3d.shape[2])
                         if np.any(mask_3d[:, :, s] == lv_label) and np.any(mask_3d[:, :, s] == rv_label)]
    if not slices_with_lv_rv:
        return None
    return slices_with_lv_rv[len(slices_with_lv_rv) // 2]


# ---------------------------------------------------------------------------------------------------------------------
# 2. Resampling (no rotation)
# ---------------------------------------------------------------------------------------------------------------------

def resample_mask_slice(mask_slice, spacing=(1.0, 1.0), out_spacing=None, sigma_mm=1.0):
    """
    2D label slice (H, W) resampled in-plane onto a grid with out_spacing mm pixels (default: same grid), NOT rotated,
    via smoothed signed distance maps of each ventricle (smooth edges, see mask_smooth.py).
    spacing: in-plane pixel size (H, W) of mask_slice in mm. sigma_mm: Gaussian smoothing of the distance maps in mm.
    """
    mask_slice = np.asarray(mask_slice).astype(np.int32)
    resampled = rotate_mask_sdf(mask_slice, 0.0, spacing=spacing, out_spacing=out_spacing, sigma_mm=sigma_mm)
    if not np.array_equal(np.unique(resampled), np.unique(mask_slice)):
        raise ValueError(f"Resampled slice labels do not match original labels. "
                         f"Original: {np.unique(mask_slice)}, resampled: {np.unique(resampled)}")
    return resampled


def resample_image_slice(image_slice, spacing=(1.0, 1.0), out_spacing=None):
    """2D image slice (H, W) resampled (cubic) onto the same grid as resample_mask_slice, NOT rotated."""
    return rotate_slice(image_slice, 0.0, spacing=spacing, out_spacing=out_spacing, order=3)


# ---------------------------------------------------------------------------------------------------------------------
# 3. Box orientated along the LV -> RV vector, and the lines through it
# ---------------------------------------------------------------------------------------------------------------------

DIAGONAL_INSET_FRACTION = 0.10  # image septal points: lines this fraction of the inter-diagonal angle inside the diagonals


def crop_bounds(mask_2d):
    """(row slice, col slice) of the bounding box of a 2D mask's non-zero pixels."""
    rows = np.where(np.any(mask_2d > 0, axis=1))[0]
    cols = np.where(np.any(mask_2d > 0, axis=0))[0]
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def lv_bounding_box(mask_2d, lv_label=1):
    """(x_min, y_min, x_max, y_max) of the LV bloodpool (axis-aligned; used by edge_sharpness)."""
    lv_coords = np.argwhere(mask_2d == lv_label)
    y_min, x_min = lv_coords.min(axis=0)
    y_max, x_max = lv_coords.max(axis=0)
    return x_min, y_min, x_max, y_max


def lv_rv_unit_vector(mask_2d, lv_label=1, rv_label=2):
    """Unit (dx, dy) vector from the LV bloodpool centre of mass to the RV bloodpool centre of mass, plus both centres
    of mass as (x, y)."""
    if not (np.any(mask_2d == lv_label) and np.any(mask_2d == rv_label)):
        raise ValueError("LV or RV not found on the slice; cannot compute the LV -> RV vector.")
    com_lv = np.array(center_of_mass(mask_2d == lv_label))[::-1]
    com_rv = np.array(center_of_mass(mask_2d == rv_label))[::-1]
    v = com_rv - com_lv
    return v / np.linalg.norm(v), com_lv, com_rv


def box_frame(lv_rv_vector):
    """
    (e_right, e_down) unit (dx, dy) vectors of the box frame: e_right = -LV->RV vector (septum -> lateral wall),
    e_down = e_right turned 90 degrees clockwise as displayed (image rows go down). If the RV is directly left of the
    LV, these are +x and +y, i.e. the frame of the old rotated slice: 'left' = septal (RV) side, 'top'/'bottom' as there.
    """
    v = np.asarray(lv_rv_vector, float)
    return -v, np.array([v[1], -v[0]])


def oriented_lv_box(mask_2d, e_right, e_down, lv_label=1):
    """
    Box around the LV bloodpool (pixel centres) with sides parallel to e_right and e_down.
    Returns {'top_left', 'top_right', 'bottom_right', 'bottom_left', 'centre'} as (x, y) arrays, and 'extent' =
    (a_min, a_max, b_min, b_max), the bloodpool's extent along e_right (a) and e_down (b).
    """
    xy = np.argwhere(mask_2d == lv_label)[:, ::-1].astype(float)
    a, b = xy @ e_right, xy @ e_down
    a_min, a_max, b_min, b_max = a.min(), a.max(), b.min(), b.max()

    def to_xy(a_, b_):
        return a_ * e_right + b_ * e_down

    return {
        'top_left': to_xy(a_min, b_min), 'top_right': to_xy(a_max, b_min),
        'bottom_right': to_xy(a_max, b_max), 'bottom_left': to_xy(a_min, b_max),
        'centre': to_xy((a_min + a_max) / 2, (b_min + b_max) / 2),
        'extent': (a_min, a_max, b_min, b_max),
    }


def line_through_point_to_image_edge(centre_xy, direction_xy, shape):
    """
    End points ((x0, y0), (x1, y1)) of the line through centre_xy along direction_xy (dx, dy), extended both ways to
    the edge of an image of the given (H, W) shape. Ordered so the line runs in the +direction_xy sense.
    """
    h, w = shape
    centre = np.asarray(centre_xy, dtype=float)
    direction = np.asarray(direction_xy, dtype=float)
    direction = direction / np.linalg.norm(direction)
    ends = []
    for sign in (-1, 1):
        d = sign * direction
        # Distance along d to each image border; the nearest is where the line leaves the image
        t_x = (w - 1 - centre[0]) / d[0] if d[0] > 0 else -centre[0] / d[0] if d[0] < 0 else np.inf
        t_y = (h - 1 - centre[1]) / d[1] if d[1] > 0 else -centre[1] / d[1] if d[1] < 0 else np.inf
        ends.append(tuple(float(v) for v in centre + min(t_x, t_y) * d))
    return tuple(ends)


def crossing_lines(box, e_right, e_down, shape, inset_fraction=0.0):
    """
    The two lines through the box centre along which the top/bottom septal and free-wall points are picked, each
    extended to the edge of an image of the given (H, W) shape.

    A box diagonal makes an angle alpha = atan(box height / box width) with e_right, so the diagonals are 2 * alpha
    apart at the septum. Each line is turned inset_fraction of that angle from its diagonal towards e_right, i.e. the
    lines are at +/-(alpha - inset_fraction * 2 * alpha) to e_right. inset_fraction=0 gives the box diagonals.
    The angles are in pixel space, so they are only true in mm if the pixels are square.

    Returns (line_topL_bottomR, line_bottomL_topR, line_angle_deg), each line as ((x_start, y_start), (x_end, y_end))
    running from its top-left / bottom-left end to its bottom-right / top-right end (in the box frame).
    """
    a_min, a_max, b_min, b_max = box['extent']
    alpha_deg = np.degrees(np.arctan2(b_max - b_min, a_max - a_min))
    line_angle_deg = alpha_deg * (1 - 2 * inset_fraction)
    if line_angle_deg <= 0:
        raise ValueError(f"inset_fraction={inset_fraction} puts the lines at {line_angle_deg:.1f} deg "
                         f"(box {a_max - a_min:.1f} x {b_max - b_min:.1f} px); it must be < 0.5.")
    beta = np.radians(line_angle_deg)
    dir_down_right = np.cos(beta) * e_right + np.sin(beta) * e_down  # top-left -> bottom-right
    dir_up_right = np.cos(beta) * e_right - np.sin(beta) * e_down    # bottom-left -> top-right
    return (line_through_point_to_image_edge(box['centre'], dir_down_right, shape),
            line_through_point_to_image_edge(box['centre'], dir_up_right, shape),
            float(line_angle_deg))


def diagonal_intersections(mask_2d, start_xy, end_xy, lv_label=1):
    """
    Walk the line from start_xy to end_xy (x, y) and return the first and last LV bloodpool pixels along it,
    i.e. the bloodpool points nearest the start corner and nearest the end corner.
    """
    start_xy, end_xy = np.asarray(start_xy, float), np.asarray(end_xy, float)
    num_points = int(np.ceil(np.linalg.norm(end_xy - start_xy)))
    diag_xy = np.rint(np.linspace(start_xy, end_xy, num_points)).astype(int)
    diag_labels = mask_2d[diag_xy[:, 1], diag_xy[:, 0]]
    bp_idx = np.where(diag_labels == lv_label)[0]
    if len(bp_idx) == 0:
        raise ValueError(f"No LV bloodpool pixels found along the diagonal {tuple(start_xy)} -> {tuple(end_xy)}.")
    return tuple(int(v) for v in diag_xy[bp_idx[0]]), tuple(int(v) for v in diag_xy[bp_idx[-1]])


# ---------------------------------------------------------------------------------------------------------------------
# 4-5. Mask points on the septum and free wall
# ---------------------------------------------------------------------------------------------------------------------

def lv_bloodpool_contour(mask_2d, lv_label=1):
    """Outer boundary of the (largest) LV bloodpool as an ordered, closed loop of (x, y) pixels."""
    lv_bp_mask = (mask_2d == lv_label).astype(np.uint8)
    contours, _ = cv2.findContours(lv_bp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)[:, 0, :]


def closest_contour_idx(contour, point_xy):
    return int(np.argmin(np.linalg.norm(contour - np.array(point_xy), axis=1)))


def wall_boundary(contour, start_xy, end_xy, side, e_right):
    """
    Pixels of the closed contour between the points nearest start_xy and end_xy (both included), ordered start -> end.
    Of the two ways round, keeps the one on the given side along e_right: 'left' (septum) or 'right' (free wall).
    """
    i_start = closest_contour_idx(contour, start_xy)
    i_end = closest_contour_idx(contour, end_xy)
    n = len(contour)
    path_fwd = contour[np.arange(i_start, i_start + (i_end - i_start) % n + 1) % n]
    path_bwd = contour[np.arange(i_start, i_start - (i_start - i_end) % n - 1, -1) % n]
    e_right = np.asarray(e_right, float)
    fwd_is_left = (path_fwd @ e_right).mean() < (path_bwd @ e_right).mean()
    return path_fwd if fwd_is_left == (side == 'left') else path_bwd


def shift_to_myo_centre(mask_2d, point_xy, direction_xy, bp_label=1, myo_label=3, step_px=0.25):
    """
    Move a point on the LV bloodpool boundary along direction_xy (dx, dy) to the centre of the LV myocardium:
    walk (nearest neighbour, step_px steps) past the bloodpool, then to the middle of the first myo run.
    Returns (x, y), which can be sub-pixel.
    """
    h, w = mask_2d.shape
    p = np.asarray(point_xy, float)
    u = np.asarray(direction_xy, float)
    u = u / np.linalg.norm(u)
    t, run_start, run_end, found = 0.0, None, None, 'the image edge'
    while True:
        x, y = np.rint(p + t * u).astype(int)
        if not (0 <= x < w and 0 <= y < h):
            break
        lab = mask_2d[y, x]
        if run_start is None:
            if lab == myo_label:
                run_start = t
            elif lab != bp_label:
                found = f'label {lab}'
                break
        elif lab != myo_label:
            break
        if run_start is not None:
            run_end = t
        t += step_px
    if run_start is None:
        raise ValueError(f"Expected LV myo next to the bloodpool stepping along ({u[0]:.2f}, {u[1]:.2f}) from "
                         f"{tuple(point_xy)}, found {found}.")
    return tuple(float(v) for v in p + 0.5 * (run_start + run_end) * u)


# ---------------------------------------------------------------------------------------------------------------------
# 6-7. Circles and curvature
# ---------------------------------------------------------------------------------------------------------------------

def circle_through_3_points(p1, p2, p3):
    """
    Circle through 3 (x, y) points. Returns (centre (x, y) array, radius in pixels), or (None, np.inf) if the points
    are collinear.
    """
    (x1, y1), (x2, y2), (x3, y3) = [np.asarray(p, dtype=float) for p in (p1, p2, p3)]
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if np.isclose(d, 0):
        return None, np.inf
    s1, s2, s3 = x1**2 + y1**2, x2**2 + y2**2, x3**2 + y3**2
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    centre = np.array([cx, cy])
    return centre, float(np.linalg.norm(centre - np.array([x1, y1])))


def septal_circle(septal_points, e_right):
    """Circle through the 3 septal points: (centre, radius, signed curvature in 1/pixel; +ve = bowing away from the LV,
    i.e. the circle centre lies towards the lateral wall (along e_right) from the middle point)."""
    centre, radius = circle_through_3_points(*septal_points)
    curvature = 0.0 if centre is None else \
        float(np.sign(np.dot(centre - np.asarray(septal_points[1], float), e_right)) / radius)
    return centre, radius, curvature


def free_wall_circle(free_wall_points, e_right):
    """Circle through the 3 free-wall points: (centre, radius, signed curvature in 1/pixel; +ve = bowing away from the
    LV, i.e. the circle centre lies towards the septum (against e_right) from the middle point)."""
    centre, radius = circle_through_3_points(*free_wall_points)
    curvature = 0.0 if centre is None else \
        float(np.sign(np.dot(np.asarray(free_wall_points[1], float) - centre, e_right)) / radius)
    return centre, radius, curvature


def lv_myo_skeleton_equivalent_radius(mask_2d, lv_myo_label=3):
    """
    Radius (pixels) of the circle with the same area as the region enclosed by the LV myo skeleton (skeleton line itself
    excluded). binary_fill_holes' default 4-connected structure still treats an 8-connected skeleton as a closed loop,
    and spurs off the loop don't change the result. np.nan if the skeleton doesn't form a closed loop.
    """
    skeleton = skeletonize(mask_2d == lv_myo_label)
    n_enclosed = int((binary_fill_holes(skeleton) & ~skeleton).sum())
    return float(np.sqrt(n_enclosed / np.pi)) if n_enclosed else np.nan


def lv_bloodpool_equivalent_radius(mask_2d, lv_bp_label=1):
    """Radius (pixels) of the circle with the same area as the LV bloodpool (holes, e.g. papillary muscles labelled as
    myo, filled in). np.nan if there is no LV bloodpool."""
    n_bp = int(binary_fill_holes(mask_2d == lv_bp_label).sum())
    return float(np.sqrt(n_bp / np.pi)) if n_bp else np.nan


def measure_slice(mask_slice, lv_bp_label=1, rv_bp_label=2, lv_myo_label=3):
    """
    Mask-based measures on a (resampled, NOT rotated) 2D slice. The slice is cropped to its non-zero pixels, and the
    box around the LV bloodpool is orientated along the LV -> RV vector (see box_frame).

    Returns a dict with the cropped slice ('mid_slice') and its crop bounds, the box frame and box, the two box
    diagonals ('lines'), 3 myo-centre points, circle centre and radius and signed curvature (1/pixel) per wall, the
    curvature ratio, and the septal curvature normalised by the equivalent radius of the area enclosed by the LV myo
    skeleton.
    """
    crop = crop_bounds(mask_slice)
    mid_slice = mask_slice[crop]
    lv_rv_vector, com_lv, com_rv = lv_rv_unit_vector(mid_slice, lv_bp_label, rv_bp_label)
    e_right, e_down = box_frame(lv_rv_vector)
    box = oriented_lv_box(mid_slice, e_right, e_down, lv_bp_label)

    # Box diagonals (extended to the image edge), first/last LV bloodpool pixels on each
    line_topL_bottomR, line_bottomL_topR, _ = crossing_lines(box, e_right, e_down, mid_slice.shape, inset_fraction=0.0)
    top_left, bottom_right = diagonal_intersections(mid_slice, *line_topL_bottomR, lv_bp_label)
    bottom_left, top_right = diagonal_intersections(mid_slice, *line_bottomL_topR, lv_bp_label)

    contour = lv_bloodpool_contour(mid_slice, lv_bp_label)
    septal_boundary = wall_boundary(contour, top_left, bottom_left, side='left', e_right=e_right)
    free_wall_boundary = wall_boundary(contour, top_right, bottom_right, side='right', e_right=e_right)

    def top_mid_bottom(boundary):
        return [tuple(boundary[0]), tuple(boundary[len(boundary) // 2]), tuple(boundary[-1])]

    septal_points = [shift_to_myo_centre(mid_slice, p, -e_right, lv_bp_label, lv_myo_label)
                     for p in top_mid_bottom(septal_boundary)]
    free_wall_points = [shift_to_myo_centre(mid_slice, p, e_right, lv_bp_label, lv_myo_label)
                        for p in top_mid_bottom(free_wall_boundary)]

    # Signed curvatures: +ve = wall bowing outwards from the LV (circle centre inside the LV)
    septal_centre, septal_radius, septal_curvature = septal_circle(septal_points, e_right)
    free_wall_centre, free_wall_radius, free_wall_curvature = free_wall_circle(free_wall_points, e_right)
    ratio = np.nan if free_wall_curvature == 0 else septal_curvature / free_wall_curvature

    # Septal curvature x equivalent radius of the area enclosed by the LV myo skeleton (dimensionless)
    equivalent_radius = lv_myo_skeleton_equivalent_radius(mid_slice, lv_myo_label)

    return {
        'mid_slice': mid_slice, 'crop': crop,
        'lv_rv_vector': lv_rv_vector, 'com_lv_xy': com_lv, 'com_rv_xy': com_rv, 'e_right': e_right, 'e_down': e_down,
        'box': box, 'centre_xy': tuple(box['centre']), 'lines': [line_topL_bottomR, line_bottomL_topR],
        'septal_points': septal_points, 'septal_centre': septal_centre, 'septal_radius': septal_radius,
        'septal_curvature': septal_curvature,
        'free_wall_points': free_wall_points, 'free_wall_centre': free_wall_centre,
        'free_wall_radius': free_wall_radius, 'free_wall_curvature': free_wall_curvature,
        'septal_curvature_ratio': ratio,
        'equivalent_radius': equivalent_radius, 'septal_curvature_area_norm': septal_curvature * equivalent_radius,
    }


def measure_septal_image_points(image_crop, m, pixel_spacing, lv_bp_label=1, lv_myo_label=3,
                                inset_fraction=DIAGONAL_INSET_FRACTION, inner_mm=5.0, outer_mm=3.0):
    """
    Image-based septal curvature: all 3 septal points are the LV bloodpool -> myo edge found on the IMAGE
    (edge_sharpness.find_edge_along_line: midpoint of a sigmoid fitted to the image profile, in a window from inner_mm
    inside the mask's bloodpool edge to the middle of the LV myo), searching outwards from the box centre along
    - top / bottom: the two lines through the box centre inset_fraction of the inter-diagonal angle inside the box
      diagonals (crossing_lines); the mask point is the first LV bloodpool pixel along the line from its septal end;
    - middle: the line through the box centre along e_right (parallel to the LV -> RV vector); the mask point is the
      first LV bloodpool pixel on it, projected back onto the line.
    A failed fit falls back to the mask point. The curvature is normalised by the LV bloodpool equivalent radius.

    image_crop: the resampled image slice, cropped like m['mid_slice']; m: the measure_slice dict of that slice.
    """
    # Imported here: edge_sharpness imports from this module
    from edge_sharpness import find_edge_along_line

    mid_slice, box, e_right, e_down = m['mid_slice'], m['box'], m['e_right'], m['e_down']
    centre = np.asarray(box['centre'], float)

    line_topL_bottomR, line_bottomL_topR, line_angle_deg = crossing_lines(box, e_right, e_down, mid_slice.shape,
                                                                          inset_fraction)
    top_mask, _ = diagonal_intersections(mid_slice, *line_topL_bottomR, lv_bp_label)
    bottom_mask, _ = diagonal_intersections(mid_slice, *line_bottomL_topR, lv_bp_label)

    line_septal_lateral = line_through_point_to_image_edge(centre, e_right, mid_slice.shape)
    left_px, right_px = diagonal_intersections(mid_slice, *line_septal_lateral, lv_bp_label)
    t_left, t_right = np.dot(np.asarray(left_px) - centre, e_right), np.dot(np.asarray(right_px) - centre, e_right)
    if not t_left < 0 < t_right:
        raise ValueError(f"Box centre {tuple(centre.round(1))} is not between the LV bloodpool edges on the "
                         f"septal-lateral line (septal {left_px}, lateral {right_px}).")
    middle_mask = centre + t_left * e_right

    edges = [find_edge_along_line(image_crop, mid_slice, centre, mask_xy, pixel_spacing, inner_mm=inner_mm,
                                  outer_mm=outer_mm, bp_label=lv_bp_label, myo_label=lv_myo_label)
             for mask_xy in (top_mask, middle_mask, bottom_mask)]
    septal_points = [e['xy'] for e in edges]
    centre_fit, radius, curvature = septal_circle(septal_points, e_right)
    lv_bp_radius = lv_bloodpool_equivalent_radius(mid_slice, lv_bp_label)
    return {
        'septal_image_points': septal_points, 'septal_image_edges_ok': [bool(e['ok']) for e in edges],
        'septal_image_centre': centre_fit, 'septal_image_radius': radius, 'septal_image_curvature': curvature,
        'septal_image_lines': [line_topL_bottomR, line_septal_lateral, line_bottomL_topR],
        'septal_image_line_angle_deg': line_angle_deg,
        'n_septal_image_edges_ok': int(sum(e['ok'] for e in edges)),
        # Mean signed image - mask edge distance over the 3 points used (+ve = image edge further into the myo)
        'septal_image_shift_mm': float(np.mean([e['shift_mm'] for e in edges])),
        'lv_bp_equivalent_radius': lv_bp_radius,
        'septal_curvature_image': curvature * lv_bp_radius,
    }


def _measure_frame(frame_3d, slice_idx, spacing, lv_bp_label, rv_bp_label, lv_myo_label, out_spacing, sdf_sigma_mm,
                   image_3d=None):
    """
    Resample (no rotation) and measure one slice of one frame. If image_3d (the matching (H, W, S)
    image frame) is given, its slice is resampled onto the same grid (cubic) and the image-based septal curvature is
    added; an image failure only sets m['image_error']. Returns (measure_slice dict, pixel spacing in mm).
    """
    resampled = resample_mask_slice(frame_3d[:, :, slice_idx], spacing=spacing, out_spacing=out_spacing,
                                    sigma_mm=sdf_sigma_mm)
    m = measure_slice(resampled, lv_bp_label, rv_bp_label, lv_myo_label)
    pixel_spacing = out_spacing or spacing

    m['image_error'] = None if image_3d is not None else 'no image'
    if image_3d is not None:
        try:
            image_resampled = resample_image_slice(image_3d[:, :, slice_idx], spacing=spacing, out_spacing=out_spacing)
            if image_resampled.shape != resampled.shape:
                raise ValueError(f"resampled image {image_resampled.shape} and mask {resampled.shape} grids differ.")
            m['image_crop'] = image_resampled[m['crop']]
            m.update(measure_septal_image_points(m['image_crop'], m, pixel_spacing, lv_bp_label, lv_myo_label))
        except ValueError as e:
            m['image_error'] = str(e)
    return m, pixel_spacing


IMAGE_RESULT_KEYS = ('septal_curvature_image', 'septal_curvature_image_px', 'septal_curvature_image_mm',
                     'septal_image_radius_px', 'septal_image_radius_mm',
                     'lv_bp_equivalent_radius_px', 'lv_bp_equivalent_radius_mm', 'n_septal_image_edges_ok',
                     'septal_image_shift_px', 'septal_image_shift_mm')


def _results_row(m, pixel_spacing):
    """Flat results (curvatures in 1/pixel and 1/mm, radii in pixels and mm) from a measure_slice dict."""
    px_mm = float(np.mean(pixel_spacing))  # in-plane pixels are square in these scans
    row = {
        'septal_curvature_ratio': m['septal_curvature_ratio'],
        'septal_curvature_area_norm': m['septal_curvature_area_norm'],
        'septal_curvature_px': m['septal_curvature'],
        'free_wall_curvature_px': m['free_wall_curvature'],
        'septal_curvature_mm': m['septal_curvature'] / px_mm,
        'free_wall_curvature_mm': m['free_wall_curvature'] / px_mm,
        'septal_radius_px': m['septal_radius'],
        'free_wall_radius_px': m['free_wall_radius'],
        'septal_radius_mm': m['septal_radius'] * px_mm,
        'free_wall_radius_mm': m['free_wall_radius'] * px_mm,
        'equivalent_radius_px': m['equivalent_radius'],
        'equivalent_radius_mm': m['equivalent_radius'] * px_mm,
        'septal_points': m['septal_points'],
        'free_wall_points': m['free_wall_points'],
        'pixel_spacing_mm': tuple(pixel_spacing),
        **{k: np.nan for k in IMAGE_RESULT_KEYS}, 'septal_image_points': None, 'image_error': m['image_error'],
    }
    if 'septal_curvature_image' in m:
        row.update({
            'septal_curvature_image': m['septal_curvature_image'],
            'septal_curvature_image_px': m['septal_image_curvature'],
            'septal_curvature_image_mm': m['septal_image_curvature'] / px_mm,
            'septal_image_radius_px': m['septal_image_radius'],
            'septal_image_radius_mm': m['septal_image_radius'] * px_mm,
            'lv_bp_equivalent_radius_px': m['lv_bp_equivalent_radius'],
            'lv_bp_equivalent_radius_mm': m['lv_bp_equivalent_radius'] * px_mm,
            'n_septal_image_edges_ok': m['n_septal_image_edges_ok'],
            'septal_image_shift_px': m['septal_image_shift_mm'] / px_mm,
            'septal_image_shift_mm': m['septal_image_shift_mm'],
            'septal_image_points': m['septal_image_points'],
        })
    return row


# ---------------------------------------------------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------------------------------------------------

def plot_name_from_mask_path(mask_path):
    """'<patient_id>_<scan_id>_<series_id>_<mask name>' from .../patient_id/scan_id/series_id/mask_name.nii.gz"""
    stem = os.path.basename(mask_path).rsplit("__", 1)[0]       # drop the "__initial_176_pred_mask.nii.gz" suffix
    pseudoID, scan_id, series_id = stem.split("__", 2)           # series_id keeps any internal "__"
    mask_name = f"{pseudoID}__{scan_id}__{series_id}"
    return mask_name


def draw_circles(ax, m, legend=True):
    """
    Draw a measure_slice result on ax: the slice, the LV -> RV vector, the orientated LV box and its diagonals, the
    mask points and fitted circles. If the image-based septal points were measured, the image is shown under the mask
    outlines, with the lines they were searched along and the image-based septal fit in magenta (x = failed fit,
    mask point used).
    """
    mask_2d = m['mid_slice']
    if 'image_crop' in m:
        ax.imshow(m['image_crop'], cmap='gray')
        ax.contour(mask_2d, levels=np.unique(mask_2d)[1:] - 0.5, colors='yellow', linewidths=0.5, alpha=0.6)
    else:
        ax.imshow(mask_2d, cmap='gray')
    box = m['box']
    corners = np.array([box[c] for c in ('top_left', 'top_right', 'bottom_right', 'bottom_left', 'top_left')])
    ax.plot(corners[:, 0], corners[:, 1], color='red', linewidth=1)
    ax.annotate('', xy=m['com_rv_xy'], xytext=m['com_lv_xy'],
                arrowprops=dict(arrowstyle='->', color='yellow', lw=1.5 if legend else 1))
    # The box diagonals (mask points)
    for (x0, y0), (x1, y1) in m.get('lines', []):
        ax.plot([x0, x1], [y0, y1], color='white', linewidth=0.6, linestyle='--', alpha=0.7)
    # The lines the image-based septal points were searched along
    for (x0, y0), (x1, y1) in m.get('septal_image_lines', []):
        ax.plot([x0, x1], [y0, y1], color='magenta', linewidth=0.6, linestyle=':', alpha=0.8)
    theta = np.linspace(0, 2 * np.pi, 200)
    walls = [
        (m['septal_points'], m['septal_centre'], m['septal_radius'], 'cyan', 'Septal'),
        (m['free_wall_points'], m['free_wall_centre'], m['free_wall_radius'], 'orange', 'Free-wall'),
    ]
    if 'septal_image_points' in m:
        walls.append((m['septal_image_points'], m['septal_image_centre'], m['septal_image_radius'], 'magenta',
                      'Septal (image)'))
    for points, centre, radius, colour, name in walls:
        points = np.array(points)
        if name == 'Septal (image)':
            ok = np.array(m['septal_image_edges_ok'])
            ax.scatter(points[ok, 0], points[ok, 1], color=colour, s=20 if legend else 6, zorder=3)
            ax.scatter(points[~ok, 0], points[~ok, 1], color=colour, marker='x', s=30 if legend else 10, zorder=3)
        else:
            ax.scatter(points[:, 0], points[:, 1], color=colour, s=20 if legend else 6, zorder=3)
        if centre is not None:
            ax.plot(centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta), color=colour,
                    linewidth=1.5 if legend else 1, label=f'{name} circle (r={radius:.1f} px)')
            ax.scatter(*centre, color=colour, marker='x', s=30 if legend else 10)
        else:
            ax.plot(points[:, 0], points[:, 1], color=colour, linewidth=1.5 if legend else 1,
                    label=f'{name} (straight line, r=inf)')
    # Keep the axes on the image (large circles would otherwise zoom the plot out)
    ax.set_xlim(-0.5, mask_2d.shape[1] - 0.5)
    ax.set_ylim(mask_2d.shape[0] - 0.5, -0.5)
    ax.axis('off')
    if legend:
        ax.legend(fontsize=8)


def save_circle_plot(m, save_path, title_prefix=''):
    """Single-frame circle plot, saved to save_path."""
    fig, ax = plt.subplots(figsize=(6, 6))
    draw_circles(ax, m)
    ax.set_title(f'{title_prefix}Circles Fitted to Septal and Free-wall Points\n'
                 f'Septal curvature ratio = {m["septal_curvature_ratio"]:.3f}, '
                 f'area-normalised = {m["septal_curvature_area_norm"]:.3f}, '
                 f'image (LV bp radius-normalised) = {m.get("septal_curvature_image", np.nan):.3f}', fontsize=9)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)



def save_all_frames_plot(df, measurements, save_path, title=''):
    """
    All-frames plot, saved to save_path: the septal curvature measures over the cardiac cycle (ES marked) on top, and
    the circle plot of every frame below (title: septal curvature ratio).
    """
    n_frames = len(df)
    ncols = min(6, n_frames)
    nrows = math.ceil(n_frames / ncols)
    fig = plt.figure(figsize=(2.6 * ncols, 3.2 + 2.8 * nrows))
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[1.3] + [1] * nrows)

    ax = fig.add_subplot(gs[0, :])
    for col, colour, label in [('septal_curvature_ratio', 'k', 'ratio (mask)'),
                               ('septal_curvature_area_norm', 'tab:blue', 'area-normalised'),
                               ('septal_curvature_image', 'magenta', 'image (LV bp radius-normalised)')]:
        if df[col].notna().any():
            ax.plot(df['frame'], df[col], 'o-', color=colour, markersize=3, label=label)
    ax.axhline(0, color='grey', linewidth=0.8, linestyle='--')
    es = df[df['is_es']]
    if len(es):
        ax.axvline(es['frame'].iloc[0], color='red', linewidth=1, label='ES')
    ax.legend(fontsize=8)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Septal curvature')
    ax.set_title(title, fontsize=9)

    for i, (row, m) in enumerate(zip(df.itertuples(), measurements)):
        ax = fig.add_subplot(gs[1 + i // ncols, i % ncols])
        if m is None:
            ax.text(0.5, 0.5, 'failed', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
        else:
            draw_circles(ax, m, legend=False)
        ax.set_title(f"t={row.frame}{' (ES)' if row.is_es else ''}: {row.septal_curvature_ratio:.2f}", fontsize=8,
                     color='red' if row.is_es else 'black')

    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# Main functions
# ---------------------------------------------------------------------------------------------------------------------

def calculate_septal_curvature_ratio(mask_path, output_dir=None, lv_bp_label=1, rv_bp_label=2, lv_myo_label=3,
                                     out_spacing=(0.5, 0.5), sdf_sigma_mm=1.0,
                                     image_path=None, image_frame_offset=0, verbose=False):
    """
    Septal curvature ratio (septal curvature / free-wall curvature) at END-SYSTOLE from a 4D SAX segmentation mask,
    on the middle slice of the ES slices that contain both LV and RV.

    Args:
    - mask_path: path to the 4D mask (H, W, S, T) NIfTI file, laid out as .../patient_id/scan_id/series_id/mask.nii.gz
    - output_dir: directory to save the circle plot to, named '<patient_id>_<scan_id>_<series_id>_<mask name>.png'
                  (created if needed). None = don't save a plot.
    - lv_bp_label, rv_bp_label, lv_myo_label: label values in the mask
    - out_spacing: in-plane pixel size (H, W) in mm to resample the slice to (no rotation; the mask is resampled
                   with smoothed signed distance maps, the image cubic) (default 0.5 x 0.5 mm; None = keep the native
                   grid). Finer grids make the measurement much less sensitive to pixel snapping.
    - sdf_sigma_mm: Gaussian smoothing of the mask's signed distance maps in mm
    - image_path: the matching 4D cine image (H, W, S, T) NIfTI, for septal_curvature_image (None = not measured)
    - image_frame_offset: image frame matching the mask's first frame (cycle-selected masks keep only some frames)
    - verbose: print progress

    Returns: dict with
    - 'septal_curvature_ratio': septal / free-wall curvature (np.nan if the free-wall points are collinear).
      ~1 = round LV, ~0 = flat septum, < 0 = septum bowing into the LV.
    - 'septal_curvature_area_norm': septal curvature x equivalent radius of the area enclosed by the LV myo skeleton
      (np.nan if the skeleton is not a closed loop). ~1 = round LV, ~0 = flat septum, < 0 = bowing into the LV.
    - 'septal_curvature_image': curvature of the circle through the 3 image-based septal points (LV bloodpool -> myo
      edge on the image, see measure_septal_image_points) x the LV bloodpool equivalent radius (np.nan without an
      image). ~1 = round LV, ~0 = flat septum, < 0 = bowing into the LV. 'n_septal_image_edges_ok': how many of the 3
      image edges were found (failed ones use the mask's bloodpool edge); 'septal_image_shift_px' (and '_mm'): mean
      signed image - mask edge distance over the 3 points (+ve = image edge further into the myo);
      'lv_bp_equivalent_radius_px' (and '_mm'); 'image_error': why it could not be measured (None if it was)
    - 'septal_curvature_px', 'free_wall_curvature_px', 'septal_curvature_image_px' (and '_mm'): signed curvatures in
      1/pixel (and 1/mm)
    - 'septal_radius_px', 'free_wall_radius_px', 'septal_image_radius_px', 'equivalent_radius_px' (and '_mm'): radii
      (np.inf if collinear)
    - 'septal_points', 'free_wall_points', 'septal_image_points': the 3 (x, y) points per wall on the cropped slice
    - 'frame', 'slice_index': the ES frame and the slice measured
    - 'pixel_spacing_mm': in-plane pixel size of the slice the curvature was measured on
    - 'plot_path': path of the saved plot (None if not saved)
    """
    mask_4d, spacing, flipped = load_mask_4d(mask_path, verbose=verbose)
    image_4d = None if image_path is None else load_image_4d(image_path, image_frame_offset, len(mask_4d), flipped)
    es = es_frame_index(mask_4d, lv_bp_label)
    slice_idx = mid_lv_rv_slice(mask_4d[es], lv_bp_label, rv_bp_label)
    if slice_idx is None:
        raise ValueError(f"{mask_path}: no ES slices with both LV and RV.")

    try:
        m, pixel_spacing = _measure_frame(mask_4d[es], slice_idx, spacing, lv_bp_label, rv_bp_label, lv_myo_label,
                                          out_spacing, sdf_sigma_mm,
                                          image_3d=None if image_4d is None else image_4d[es])
    except ValueError as e:
        raise ValueError(f"{mask_path}: {e}") from None

    plot_path = None
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        plot_name = plot_name_from_mask_path(mask_path)
        plot_path = os.path.join(output_dir, f'{plot_name}.png')
        save_circle_plot(m, plot_path, title_prefix=f'{plot_name}\n')

    results = {'mask_path': mask_path, 'frame': es, 'slice_index': slice_idx,
               **_results_row(m, pixel_spacing),
               'plot_path': plot_path}
    if verbose:
        print(f"ES frame {es}, slice {slice_idx}: septal curvature ratio {results['septal_curvature_ratio']:.3f}")
    return results


def calculate_septal_curvature_all_frames(mask_path, output_dir=None, slice_mode='es', lv_bp_label=1, rv_bp_label=2,
                                          lv_myo_label=3, out_spacing=(0.5, 0.5), sdf_sigma_mm=1.0, image_path=None,
                                          image_frame_offset=0, verbose=False):
    """
    Septal curvature measures at EVERY FRAME of a 4D SAX segmentation mask. Each frame is measured independently (its
    own LV -> RV vector orientates its LV box); a frame that fails gets NaNs and its error message, and the rest
    carry on.

    Args (as calculate_septal_curvature_ratio, plus):
    - slice_mode: which slice to measure in each frame
        'es'        (default) the same slice in every frame: the middle of the ES slices containing both LV and RV.
                    Tracks one slice position through the cycle.
        'per_frame' the middle of the slices containing both LV and RV in each frame (can change between frames).
    - output_dir: saves one plot, '<patient_id>_<scan_id>_<series_id>_<mask name>_all_frames.png': the ratio over the
                  cardiac cycle and the circle plot of every frame.

    Returns: pandas DataFrame, one row per frame, with columns
    'mask_path', 'frame', 'is_es', 'slice_index', 'septal_curvature_ratio', 'septal_curvature_area_norm',
    'septal_curvature_image', curvatures/radii in px and mm, 'septal_points', 'free_wall_points',
    'septal_image_points', 'n_septal_image_edges_ok', 'septal_image_shift_px/_mm', 'lv_bp_equivalent_radius_px/_mm',
    'pixel_spacing_mm', 'image_error' (None if the image-based septum was measured), 'error' (None if the frame worked), and df.attrs['plot_path'] (None if not saved).
    """
    if slice_mode not in ('es', 'per_frame'):
        raise ValueError(f"Unknown slice_mode: {slice_mode}. Use 'es' or 'per_frame'.")
    mask_4d, spacing, flipped = load_mask_4d(mask_path, verbose=verbose)
    image_4d = None if image_path is None else load_image_4d(image_path, image_frame_offset, len(mask_4d), flipped)
    es = es_frame_index(mask_4d, lv_bp_label)
    es_slice = mid_lv_rv_slice(mask_4d[es], lv_bp_label, rv_bp_label)
    if es_slice is None and slice_mode == 'es':
        raise ValueError(f"{mask_path}: no ES slices with both LV and RV.")

    rows, measurements = [], []
    nan_row = {k: np.nan for k in ('septal_curvature_ratio', 'septal_curvature_area_norm', 'septal_curvature_px',
                                   'free_wall_curvature_px', 'septal_curvature_mm', 'free_wall_curvature_mm',
                                   'septal_radius_px', 'free_wall_radius_px', 'septal_radius_mm', 'free_wall_radius_mm',
                                   'equivalent_radius_px', 'equivalent_radius_mm') + IMAGE_RESULT_KEYS}
    for t in range(mask_4d.shape[0]):
        slice_idx = es_slice if slice_mode == 'es' else mid_lv_rv_slice(mask_4d[t], lv_bp_label, rv_bp_label)
        row = {'mask_path': mask_path, 'frame': t, 'is_es': t == es, 'slice_index': slice_idx}
        try:
            if slice_idx is None:
                raise ValueError("no slices with both LV and RV in this frame.")
            m, pixel_spacing = _measure_frame(mask_4d[t], slice_idx, spacing, lv_bp_label, rv_bp_label, lv_myo_label,
                                              out_spacing, sdf_sigma_mm,
                                              image_3d=None if image_4d is None else image_4d[t])
            row.update(_results_row(m, pixel_spacing), error=None)
        except ValueError as e:
            m = None
            row.update(nan_row, septal_points=None, free_wall_points=None, septal_image_points=None,
                       pixel_spacing_mm=None, image_error=str(e), error=str(e))
            if verbose:
                print(f"Frame {t} failed: {e}")
        rows.append(row)
        measurements.append(m)

    df = pd.DataFrame(rows)

    plot_path = None
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        plot_name = plot_name_from_mask_path(mask_path)
        plot_path = os.path.join(output_dir, f'{plot_name}_all_frames.png')
        save_all_frames_plot(df, measurements, plot_path, title=plot_name)
    df.attrs['plot_path'] = plot_path

    if verbose:
        n_ok = int(df['error'].isna().sum())
        print(f"{n_ok}/{len(df)} frames measured; ES frame {es}")
    return df


def calculate_septal_curvature_single_frame(mask_path, output_dir=None, lv_bp_label=1, rv_bp_label=2, lv_myo_label=3,
                                            out_spacing=(0.5, 0.5), sdf_sigma_mm=1.0,
                                            image_path=None, verbose=False):
    """
    Septal curvature measures for a SINGLE-FRAME 3D SAX segmentation mask (H, W, S), e.g. an ED or ES training
    mask, on the middle slice of those containing both LV and RV. Same measurement as
    calculate_septal_curvature_ratio, but without picking an ES frame (the mask is already a single phase).

    Args (as calculate_septal_curvature_ratio, except):
    - mask_path: path to the 3D mask (H, W, S) NIfTI file (a 4D mask with a single frame is also accepted)
    - output_dir: directory to save the circle plot to, named '<mask file name without .nii.gz>.png'. None = no plot.
    - image_path: the matching 3D image (H, W, S) NIfTI, for septal_curvature_image (None = not measured)

    Returns: dict with 'mask_path', 'image_path', 'slice_index', the measures from _results_row (see
    calculate_septal_curvature_ratio) and 'plot_path'.
    """
    nii = nib.load(mask_path)
    mask = np.rint(nii.get_fdata()).astype(np.int16)
    if mask.ndim == 4 and mask.shape[3] == 1:
        mask = mask[..., 0]
    if mask.ndim != 3:
        raise ValueError(f"{mask_path}: expected a 3D (H, W, S) mask, got shape {mask.shape}.")
    spacing = tuple(float(s) for s in nii.header.get_zooms()[:2])

    # orient_base_to_apex_4d works on (T, H, W, S): add a single-frame axis
    mask_4d, flipped = orient_base_to_apex_4d(mask[None], verbose=verbose)
    frame_3d = mask_4d[0]

    image_3d = None
    if image_path is not None:
        image_3d = nib.load(image_path).get_fdata(dtype=np.float32)
        if image_3d.ndim == 4 and image_3d.shape[3] == 1:
            image_3d = image_3d[..., 0]
        if image_3d.shape != mask.shape:
            raise ValueError(f"{image_path}: image shape {image_3d.shape} does not match mask shape {mask.shape}.")
        if flipped:
            image_3d = np.flip(image_3d, axis=2)

    slice_idx = mid_lv_rv_slice(frame_3d, lv_bp_label, rv_bp_label)
    if slice_idx is None:
        raise ValueError(f"{mask_path}: no slices with both LV and RV.")

    try:
        m, pixel_spacing = _measure_frame(frame_3d, slice_idx, spacing, lv_bp_label, rv_bp_label, lv_myo_label,
                                          out_spacing, sdf_sigma_mm, image_3d=image_3d)
    except ValueError as e:
        raise ValueError(f"{mask_path}: {e}") from None

    plot_path = None
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        plot_name = os.path.basename(mask_path).replace('.nii.gz', '').replace('.nii', '')
        plot_path = os.path.join(output_dir, f'{plot_name}.png')
        save_circle_plot(m, plot_path, title_prefix=f'{plot_name}\n')

    results = {'mask_path': mask_path, 'image_path': image_path, 'slice_index': slice_idx,
               **_results_row(m, pixel_spacing), 'plot_path': plot_path}
    if verbose:
        print(f"Slice {slice_idx}: septal curvature ratio {results['septal_curvature_ratio']:.3f}")
    return results



def calculate_septal_curvature_single_frame_from_image(mask, output_dir=None, lv_bp_label=1, rv_bp_label=2, lv_myo_label=3,
                                            out_spacing=(0.5, 0.5), sdf_sigma_mm=1.0,
                                            image=None, verbose=False, mask_path='example'):
    """
    Septal curvature measures for a SINGLE-FRAME 3D SAX segmentation mask (H, W, S), e.g. an ED or ES training
    mask, on the middle slice of those containing both LV and RV. Same measurement as
    calculate_septal_curvature_ratio, but without picking an ES frame (the mask is already a single phase).

    Args (as calculate_septal_curvature_ratio, except):
    - mask: the 3D mask (H, W, S) NIfTI file (a 4D mask with a single frame is also accepted)
    - output_dir: directory to save the circle plot to, named '<mask file name without .nii.gz>.png'. None = no plot.
    - image: the matching 3D image (H, W, S) NIfTI, for septal_curvature_image (None = not measured)

    Returns: dict with 'mask_path', 'slice_index', the measures from _results_row (see
    calculate_septal_curvature_ratio) and 'plot_path'.
    """
    nii = nib.load(mask_path)
    if mask.ndim == 4 and mask.shape[3] == 1:
        mask = mask[..., 0]
    if mask.ndim != 3:
        raise ValueError(f"{mask_path}: expected a 3D (H, W, S) mask, got shape {mask.shape}.")
    spacing = tuple(float(s) for s in nii.header.get_zooms()[:2])

    # orient_base_to_apex_4d works on (T, H, W, S): add a single-frame axis
    mask_4d, flipped = orient_base_to_apex_4d(mask[None], verbose=verbose)
    frame_3d = mask_4d[0]

    image_3d = image
    if image_3d is not None:
        image_3d = np.asarray(image_3d, dtype=np.float32)
        if image_3d.ndim == 4 and image_3d.shape[3] == 1:
            image_3d = image_3d[..., 0]
        if image_3d.shape != mask.shape:
            raise ValueError(f"{mask_path}: image shape {image_3d.shape} does not match mask shape {mask.shape}.")
        if flipped:
            image_3d = np.flip(image_3d, axis=2)

    slice_idx = mid_lv_rv_slice(frame_3d, lv_bp_label, rv_bp_label)
    if slice_idx is None:
        raise ValueError(f"{mask_path}: no slices with both LV and RV.")

    try:
        m, pixel_spacing = _measure_frame(frame_3d, slice_idx, spacing, lv_bp_label, rv_bp_label, lv_myo_label,
                                          out_spacing, sdf_sigma_mm, image_3d=image_3d)
    except ValueError as e:
        raise ValueError(f"{mask_path}: {e}") from None

    plot_path = None
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        plot_name = os.path.basename(mask_path).replace('.nii.gz', '').replace('.nii', '')
        plot_path = os.path.join(output_dir, f'{plot_name}.png')
        save_circle_plot(m, plot_path, title_prefix=f'{plot_name}\n')

    results = {'mask_path': mask_path, 'slice_index': slice_idx,
               **_results_row(m, pixel_spacing), 'plot_path': plot_path}
    if verbose:
        print(f"Slice {slice_idx}: septal curvature ratio {results['septal_curvature_ratio']:.3f}")
    return results

# ---- Rotating label masks smoothly: signed distance maps rotated, smoothed, thresholded ----
# Adapted from a (T, Z, H, W) 3D version for short-axis stacks in the notebook's layout: (H, W), (H, W, S) or (H, W, S, T).
# Each 2D slice is handled on its own: the rotation is in-plane, and SAX slices are far apart (e.g. 5 mm vs ~2 mm in-plane),
# so building 3D distance maps / smoothing across slices would blur each slice with its neighbours.
import numpy as np
from scipy.ndimage import affine_transform, distance_transform_edt, gaussian_filter

# Default label groups for the GOSH SAX masks: (outer = whole ventricle, inner = its blood pool).
# 1 = LV bloodpool, 2 = RV bloodpool, 3 = LV myo, 4 = RV myo.
# Groups later in the list are painted on top, so the LV (last) wins where the smoothed RV and LV overlap.
DEFAULT_GROUPS = (
    ((2, 4), 2),  # RV: myo + bloodpool, bloodpool
    ((1, 3), 1),  # LV: myo + bloodpool, bloodpool
)
DEFAULT_MYO_LABEL = {2: 4, 1: 3}  # bloodpool label -> its myocardium label


def sdf2d(mask, spacing=(1.0, 1.0), far=1e3):
    """0/1 (H, W) -> signed distance map in mm (spacing = pixel size (H, W) in mm):
    negative inside, 0 halfway between the last pixel in and the first out."""
    m = np.asarray(mask, bool)
    if not m.any():
        return np.full(m.shape, far, np.float32)
    if m.all():
        return np.full(m.shape, -far, np.float32)
    return (distance_transform_edt(~m, sampling=spacing) - distance_transform_edt(m, sampling=spacing)).astype(np.float32)


def rotation_2d(angle_deg):
    """2 x 2 rotation of (row, col) coordinates. A positive angle turns the image anticlockwise as imshow draws it
    (rows going down), the same convention as albumentations' A.Rotate."""
    a = np.deg2rad(angle_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def output_shape(shape_hw, spacing, out_spacing):
    """(H, W) of a grid covering the same field of view as shape_hw at spacing, with pixels of out_spacing."""
    return tuple(int(round(n * s / o)) for n, s, o in zip(shape_hw, spacing, out_spacing))


def rotate_slice(v, angle_deg, spacing=(1.0, 1.0), out_spacing=None, centre=None, order=1, mode="nearest", cval=0.0):
    """One 2D slice v (H, W) rotated by angle_deg about centre ((row, col) in input pixels; default: middle of the grid),
    and resampled onto a grid with pixels of out_spacing mm covering the same field of view (default: same grid).
    Works in mm, so non-square pixels rotate correctly. order 1 = linear (distance maps), 0 = nearest."""
    v = np.asarray(v, np.float32)
    s_in = np.asarray(spacing, float)
    s_out = s_in if out_spacing is None else np.asarray(out_spacing, float)
    out_hw = output_shape(v.shape, s_in, s_out)
    c_in = (np.array(v.shape) - 1) / 2 if centre is None else np.asarray(centre, float)
    c_out = c_in * s_in / s_out  # the same physical point on the output grid
    # Output pixel -> mm about the centre -> rotate back -> input pixel
    m = np.diag(1 / s_in) @ rotation_2d(angle_deg).T @ np.diag(s_out)
    return affine_transform(v, m, offset=c_in - m @ c_out, output_shape=out_hw, order=order, mode=mode, cval=cval)


def _smooth(v, sigma_px):
    return gaussian_filter(v, sigma=sigma_px) if max(sigma_px) > 0 else v


def _inside(sharp, smoothed, keep_area):
    """Pixels inside: smoothed < 0, or, with keep_area, below the level that keeps the area of the unsmoothed rotated
    shape (smoothing a distance map shrinks rounded shapes, the blood pool most)."""
    if not keep_area:
        return smoothed < 0
    n = int((sharp < 0).sum())
    if n == 0:
        return np.zeros(smoothed.shape, bool)
    return smoothed <= np.partition(smoothed.ravel(), n - 1)[n - 1]


def rotate_labels_slice(lab, angle_deg, spacing=(1.0, 1.0), out_spacing=None, sigma_mm=1.0, centre=None,
                        keep_area=True, groups=DEFAULT_GROUPS, myo_label=DEFAULT_MYO_LABEL):
    """One 2D label slice (H, W) rotated (and optionally resampled to out_spacing mm) with smooth outlines.
    For each ventricle, the signed distance maps of the whole ventricle (myo + bloodpool) and of its bloodpool are
    rotated (linear), smoothed (Gaussian, sigma_mm in mm) and thresholded; myo = ventricle without its bloodpool, so
    the two never overlap or leave a gap. Labels not in any group are dropped (set to 0)."""
    lab = np.asarray(lab)
    s_out = np.asarray(spacing if out_spacing is None else out_spacing, float)
    sigma_px = tuple(sigma_mm / s_out)

    def rot(m):
        sharp = rotate_slice(sdf2d(m, spacing), angle_deg, spacing, out_spacing, centre)
        return _inside(sharp, _smooth(sharp, sigma_px), keep_area)

    out = None
    for outer_labels, bp_label in groups:
        whole, bp = rot(np.isin(lab, outer_labels)), rot(lab == bp_label)
        if out is None:
            out = np.zeros(whole.shape, np.uint8)
        out[whole] = myo_label[bp_label]
        out[bp & whole] = bp_label
    return out


def rotate_mask_sdf(lab, angle_deg, spacing=(1.0, 1.0), out_spacing=None, sigma_mm=1.0, centre=None,
                    keep_area=True, groups=DEFAULT_GROUPS, myo_label=DEFAULT_MYO_LABEL):
    """Label mask (H, W), (H, W, S) or (H, W, S, T) rotated in-plane by angle_deg (anticlockwise as imshow draws it),
    slice by slice, with smooth outlines. spacing = in-plane pixel size (H, W) in mm; out_spacing = in-plane pixel size
    of the output in mm (e.g. (1, 1) to resample to 1 mm; default: same as input). See rotate_labels_slice."""
    lab = np.asarray(lab)
    trailing = lab.shape[2:]
    flat = lab.reshape(lab.shape[0], lab.shape[1], -1)
    kw = dict(spacing=spacing, out_spacing=out_spacing, sigma_mm=sigma_mm, centre=centre,
              keep_area=keep_area, groups=groups, myo_label=myo_label)
    out = np.stack([rotate_labels_slice(flat[:, :, i], angle_deg, **kw) for i in range(flat.shape[2])], axis=-1)
    return out.reshape(out.shape[0], out.shape[1], *trailing)

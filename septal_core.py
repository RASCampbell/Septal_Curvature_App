"""Loading, measurement and saving for the septal curvature annotation app.

Kept free of Streamlit so it can be tested or used from a plain Python session.

Conventions
-----------
- A volume is a 3D NIfTI (H, W, S); slice k is ``volume[:, :, k]``, shown like ``imshow`` (rows down).
- Points are (x, y) = (column, row) in that 2D slice, as sub-pixel floats with pixel centres at
  integers (as in septal_curvature_4d.py).
- Circles are fitted in mm, using the in-plane spacing from the header: (x, y) px -> (x * col_mm, y * row_mm).
- Signed curvature (as in septal_curvature_4d.py): +ve = the wall bows outwards from the LV (its circle centre
  lies inside the LV), -ve = it bows into the LV. The septum -> lateral direction, which the template takes from
  the LV -> RV vector of a mask, is here the direction from the mean septal point to the mean free-wall point.
- septal_curvature_ratio = septal curvature / free-wall curvature (= +/- R_free / R_septal).
  ~1 = round LV, ~0 = flat septum, < 0 = septum bowing into the LV.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

NIFTI_SUFFIXES = (".nii.gz", ".nii")
SUMMARY_NAME = "summary.csv"
ANNOTATION_NAME = "annotation.json"
SLICE_NAME = "mid_slice.nii.gz"
OVERLAY_NAME = "overlay.png"

SEPTAL = "septal"
FREE_WALL = "free_wall"
WALL_COLOURS = {SEPTAL: "cyan", FREE_WALL: "orange"}
WALL_LABELS = {SEPTAL: "Septal", FREE_WALL: "Free wall"}


# --------------------------------------------------------------------------- #
# Volumes
# --------------------------------------------------------------------------- #
def case_id(path: str | Path) -> str:
    name = Path(path).name
    for suffix in NIFTI_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def list_volumes(data_dir: str | Path) -> list[Path]:
    """NIfTI files directly inside data_dir, sorted by name."""
    data_dir = Path(data_dir)
    return sorted(p for p in data_dir.iterdir() if p.is_file() and p.name.endswith(NIFTI_SUFFIXES))


def load_volume(path: str | Path):
    """
    Load a 3D (H, W, S) volume. A 4D volume with a single frame is accepted.
    Returns (data float32 (H, W, S), nibabel image, in-plane spacing (row_mm, col_mm), slice thickness mm).
    """
    import nibabel as nib

    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{Path(path).name}: expected a 3D (H, W, S) volume, got shape {data.shape}.")
    zooms = img.header.get_zooms()
    spacing = (float(zooms[0]), float(zooms[1]))
    thickness = float(zooms[2]) if len(zooms) > 2 else float("nan")
    return data, img, spacing, thickness


def display_slice(slice_2d: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Percentile-windowed uint8 copy of a slice, for display."""
    lo, hi = np.percentile(slice_2d, [lo_pct, hi_pct])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((slice_2d - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Measurement
# --------------------------------------------------------------------------- #
def circle_through_3_points(p1, p2, p3):
    """
    Circle through 3 (x, y) points. Returns (centre (x, y) array, radius), or (None, np.inf) if the points are
    collinear. Copied from septal_curvature_4d.circle_through_3_points.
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


def px_to_mm(points_px, spacing) -> np.ndarray:
    """(x, y) pixel points -> (x, y) in mm. spacing = (row_mm, col_mm)."""
    row_mm, col_mm = spacing
    return np.array([[x * col_mm, y * row_mm] for x, y in points_px], dtype=float).reshape(-1, 2)


def mm_to_px(points_mm, spacing) -> np.ndarray:
    row_mm, col_mm = spacing
    pts = np.asarray(points_mm, dtype=float).reshape(-1, 2)
    return np.column_stack([pts[:, 0] / col_mm, pts[:, 1] / row_mm])


def wall_circle(points_px, spacing):
    """Circle through 3 pixel points, fitted in mm: (centre in mm or None, radius in mm)."""
    return circle_through_3_points(*px_to_mm(points_px, spacing))


def measure(septal_px, free_wall_px, spacing) -> dict:
    """
    Septal curvature ratio from 3 septal and 3 free-wall points (pixel (x, y)); spacing = (row_mm, col_mm).

    Returns a dict with, per wall, the circle centre (mm and px), radius (mm, and px = mm / mean spacing),
    signed curvature (1/mm and 1/px), plus 'septal_curvature_ratio' (np.nan if the free wall is straight).
    """
    if len(septal_px) != 3 or len(free_wall_px) != 3:
        raise ValueError("Need exactly 3 septal and 3 free-wall points.")
    s_mm, f_mm = px_to_mm(septal_px, spacing), px_to_mm(free_wall_px, spacing)
    s_mean, f_mean = s_mm.mean(axis=0), f_mm.mean(axis=0)
    d = f_mean - s_mean
    if np.isclose(np.linalg.norm(d), 0):
        raise ValueError("The septal and free-wall points have the same centre; cannot tell the walls apart.")
    d = d / np.linalg.norm(d)  # septum -> lateral wall

    s_centre, s_radius = circle_through_3_points(*s_mm)
    f_centre, f_radius = circle_through_3_points(*f_mm)
    # +ve: septal circle centre lies towards the lateral wall (septal_curvature_4d.septal_circle)
    s_curv = 0.0 if s_centre is None else float(np.sign(np.dot(s_centre - s_mean, d)) / s_radius)
    # +ve: free-wall circle centre lies towards the septum (septal_curvature_4d.free_wall_circle)
    f_curv = 0.0 if f_centre is None else float(np.sign(np.dot(f_mean - f_centre, d)) / f_radius)
    ratio = float("nan") if f_curv == 0 else s_curv / f_curv

    px_mm = float(np.mean(spacing))
    return {
        "septal_curvature_ratio": ratio,
        "septal_radius_mm": s_radius,
        "free_wall_radius_mm": f_radius,
        "septal_radius_px": s_radius / px_mm,
        "free_wall_radius_px": f_radius / px_mm,
        "septal_curvature_per_mm": s_curv,
        "free_wall_curvature_per_mm": f_curv,
        "septal_curvature_per_px": s_curv * px_mm,
        "free_wall_curvature_per_px": f_curv * px_mm,
        "septal_centre_mm": None if s_centre is None else s_centre.tolist(),
        "free_wall_centre_mm": None if f_centre is None else f_centre.tolist(),
        "septal_centre_px": None if s_centre is None else mm_to_px(s_centre, spacing)[0].tolist(),
        "free_wall_centre_px": None if f_centre is None else mm_to_px(f_centre, spacing)[0].tolist(),
    }


def circle_outline_px(centre_mm, radius_mm, spacing, n: int = 360) -> np.ndarray:
    """(n, 2) pixel (x, y) points on a circle given in mm (an ellipse in px if the pixels are not square)."""
    theta = np.linspace(0, 2 * np.pi, n)
    pts_mm = np.column_stack([centre_mm[0] + radius_mm * np.cos(theta), centre_mm[1] + radius_mm * np.sin(theta)])
    return mm_to_px(pts_mm, spacing)


# --------------------------------------------------------------------------- #
# Overlay figure (saved PNG)
# --------------------------------------------------------------------------- #
def _draw_on_axis(ax, slice_2d, points, spacing, title, xlim=None, ylim=None):
    row_mm, col_mm = spacing
    ax.imshow(display_slice(slice_2d), cmap="gray", aspect=row_mm / col_mm, interpolation="bilinear")
    for wall, pts in points.items():
        if not pts:
            continue
        colour = WALL_COLOURS[wall]
        arr = np.asarray(pts, float)
        ax.scatter(arr[:, 0], arr[:, 1], color=colour, s=25, zorder=3, edgecolors="black", linewidths=0.5)
        if len(pts) == 3:
            centre, radius = wall_circle(pts, spacing)
            label = WALL_LABELS[wall]
            if centre is None:
                ax.plot(arr[:, 0], arr[:, 1], color=colour, lw=1.5, label=f"{label} (straight, r=inf)")
            else:
                outline = circle_outline_px(centre, radius, spacing)
                ax.plot(outline[:, 0], outline[:, 1], color=colour, lw=1.5, label=f"{label} r = {radius:.1f} mm")
                c_px = mm_to_px(centre, spacing)[0]
                ax.scatter(*c_px, color=colour, marker="x", s=30)
    h, w = slice_2d.shape
    ax.set_xlim(xlim if xlim is not None else (-0.5, w - 0.5))
    ax.set_ylim(ylim if ylim is not None else (h - 0.5, -0.5))
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def render_overlay(slice_2d, septal_px, free_wall_px, spacing, m: dict | None, title: str = ""):
    """Matplotlib figure: the full slice, and a zoom on the annotated points, with the fitted circles."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = {SEPTAL: list(septal_px), FREE_WALL: list(free_wall_px)}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    _draw_on_axis(axes[0], slice_2d, points, spacing, "Full slice")

    all_pts = np.asarray(list(septal_px) + list(free_wall_px), float).reshape(-1, 2)
    if len(all_pts):
        h, w = slice_2d.shape
        (x0, y0), (x1, y1) = all_pts.min(axis=0), all_pts.max(axis=0)
        margin = max(x1 - x0, y1 - y0) * 0.6 + 5
        xlim = (max(-0.5, x0 - margin), min(w - 0.5, x1 + margin))
        ylim = (min(h - 0.5, y1 + margin), max(-0.5, y0 - margin))
        _draw_on_axis(axes[1], slice_2d, points, spacing, "Zoom", xlim, ylim)
        axes[1].legend(fontsize=8, loc="lower right")
    else:
        axes[1].axis("off")

    ratio_text = "" if m is None else f"Septal curvature ratio = {m['septal_curvature_ratio']:.3f}"
    fig.suptitle(f"{title}\n{ratio_text}", fontsize=11)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def annotation_dir(out_dir: str | Path, case: str) -> Path:
    return Path(out_dir) / case


def is_annotated(out_dir: str | Path, case: str) -> bool:
    return (annotation_dir(out_dir, case) / ANNOTATION_NAME).is_file()


def load_annotation(out_dir: str | Path, case: str) -> dict | None:
    path = annotation_dir(out_dir, case) / ANNOTATION_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _world_mm(affine, points_px, slice_idx) -> list[list[float]]:
    """Scanner (world) coordinates of (x=col, y=row) points on slice k: voxel index (i=row, j=col, k)."""
    vox = np.array([[y, x, slice_idx, 1.0] for x, y in points_px])
    return (vox @ np.asarray(affine).T)[:, :3].round(4).tolist()


def _json_safe(v):
    if isinstance(v, float) and not np.isfinite(v):
        return None if np.isnan(v) else ("inf" if v > 0 else "-inf")
    return v


def save_annotation(out_dir, case, volume_path, slice_idx, volume, nifti_img, spacing, thickness,
                    septal_px, free_wall_px, m, annotator="", comment="") -> Path:
    """
    Write <out_dir>/<case>/{mid_slice.nii.gz, annotation.json, overlay.png} and rebuild <out_dir>/summary.csv.
    Returns the case folder.
    """
    import matplotlib.pyplot as plt
    import nibabel as nib

    folder = annotation_dir(out_dir, case)
    folder.mkdir(parents=True, exist_ok=True)

    # 2D slice as (H, W, 1), keeping its position in the scanner: shift the affine by k slices
    slice_2d = volume[:, :, slice_idx]
    shift = np.eye(4)
    shift[2, 3] = slice_idx
    affine = nifti_img.affine @ shift
    header = nifti_img.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(slice_2d[:, :, None].astype(np.float32), affine, header), str(folder / SLICE_NAME))

    record = {
        "case": case,
        "volume_path": str(Path(volume_path).resolve()),
        "slice_index": int(slice_idx),
        "n_slices": int(volume.shape[2]),
        "image_shape": [int(s) for s in slice_2d.shape],
        "pixel_spacing_mm": list(spacing),
        "slice_thickness_mm": thickness,
        "point_convention": "(x, y) = (column, row) in mid_slice, pixel centres at integers",
        "septal_points_px": [[float(x), float(y)] for x, y in septal_px],
        "free_wall_points_px": [[float(x), float(y)] for x, y in free_wall_px],
        "septal_points_world_mm": _world_mm(nifti_img.affine, septal_px, slice_idx),
        "free_wall_points_world_mm": _world_mm(nifti_img.affine, free_wall_px, slice_idx),
        **{k: _json_safe(v) for k, v in m.items()},
        "annotator": annotator,
        "comment": comment,
        "annotated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (folder / ANNOTATION_NAME).write_text(json.dumps(record, indent=2))

    fig = render_overlay(slice_2d, septal_px, free_wall_px, spacing, m,
                         title=f"{case}  (slice {slice_idx + 1}/{volume.shape[2]})")
    fig.savefig(folder / OVERLAY_NAME, dpi=150, bbox_inches="tight")
    plt.close(fig)

    write_summary(out_dir)
    return folder


SUMMARY_COLUMNS = [
    "case", "septal_curvature_ratio", "septal_radius_mm", "free_wall_radius_mm",
    "septal_curvature_per_mm", "free_wall_curvature_per_mm", "slice_index", "n_slices",
    "pixel_spacing_mm", "slice_thickness_mm", "septal_points_px", "free_wall_points_px",
    "annotator", "comment", "annotated_at", "volume_path",
]


def write_summary(out_dir: str | Path) -> Path:
    """Rebuild <out_dir>/summary.csv from every <case>/annotation.json (one row per case)."""
    out_dir = Path(out_dir)
    rows = []
    for path in sorted(out_dir.glob(f"*/{ANNOTATION_NAME}")):
        rec = json.loads(path.read_text())
        rows.append({k: json.dumps(rec.get(k)) if isinstance(rec.get(k), list) else rec.get(k)
                     for k in SUMMARY_COLUMNS})
    summary = out_dir / SUMMARY_NAME
    with open(summary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return summary

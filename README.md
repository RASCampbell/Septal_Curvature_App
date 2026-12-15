# Septal Curvature App

A Streamlit app for annotating the **septal curvature ratio** on 3D short-axis cMRI volumes (for example, the end-systolic RV volumes in `RV_ES_3d/`).

For each volume, the annotator:
1. chooses the mid-ventricular slice;
2. clicks 3 points along the interventricular septum and 3 points along the LV free wall;
3. checks the two fitted circles and the septal curvature ratio, which update live;
4. saves the 2D slice, the points and the measurements.

## Running the app

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run septal_app.py -- --data-dir RV_ES_3d [--out-dir /path/to/output] [--annotator NAME]
```

Everything after the bare `--` is passed to the app rather than to Streamlit.

The app opens in your browser automatically.

- `--data-dir`: folder of 3D (H, W, S) NIfTI volumes (`.nii` / `.nii.gz`). A 4D volume with a single frame is accepted too.
- `--out-dir`: where annotations are written. Default: `<data-dir>/septal_annotations`.
- `--annotator`: name stored with each annotation. It can also be changed in the sidebar.

## Annotating

- **Sidebar**
  - Show *Pending*, *Annotated* or *All* volumes, and pick a case.
  - The progress bar counts the volumes that have an `annotation.json` in the output folder, so you can stop at any time and carry on later.
  - Zoom, pan and brightness controls.
- **Slice**: starts at the middle slice, `S // 2`. Changing the slice clears the points.
- **Points**:
  - Choose *Septal* or *Free wall*, then click on the image.
  - After the 3rd septal point, the app switches to the free wall.
  - Click order within a wall does not matter.
  - *Undo*, *Clear septal* and *Clear free wall* remove points.
- **Save and go to next**:
  - Enabled once both walls have 3 points.
  - Re-opening an annotated case loads its saved slice and points. Saving it again overwrites the saved files.

## Method

The method follows `septal_curvature_4d.py`, using clicked points instead of points taken from a segmentation mask.

- A circle is fitted through the 3 points of each wall, in mm. Pixel coordinates are scaled by the in-plane spacing from the NIfTI header.
- Curvature = 1 / radius, with a sign:
  - **+** means the wall bows outwards from the LV (its circle centre lies inside the LV);
  - **−** means it bows into the LV.
- The septum → lateral direction runs from the mean septal point to the mean free-wall point. In the template this direction comes from the LV → RV vector of the mask.
- **Septal curvature ratio = septal curvature / free-wall curvature** (= ± R_free / R_septal).
  - ~1: round LV.
  - ~0: flat septum (3 collinear septal points give exactly 0).
  - < 0: septum bowing into the LV.
  - Undefined (blank) if the free-wall points are collinear.

## Outputs

```
<out-dir>/
  summary.csv                 one row per annotated case (rebuilt on every save)
  <case>/
    mid_slice.nii.gz          the chosen slice, shape (H, W, 1); affine shifted so it keeps its position in the scanner
    annotation.json           points, measurements and metadata (below)
    overlay.png               full slice + zoom with the points and fitted circles
```

`<case>` is the volume file name without `.nii.gz`. `annotation.json` holds:

| key | meaning |
|---|---|
| `slice_index` | 0-based index of the slice in the volume (the app shows it 1-based) |
| `septal_points_px`, `free_wall_points_px` | 3 × (x, y) = (column, row) in `mid_slice`, sub-pixel, pixel centres at integers |
| `septal_points_world_mm`, `free_wall_points_world_mm` | the same points in scanner coordinates (NIfTI affine) |
| `septal_curvature_ratio` | the ratio (`null` if undefined) |
| `septal_radius_mm`, `free_wall_radius_mm` (and `_px`) | circle radii (`"inf"` for a straight line) |
| `septal_curvature_per_mm`, `free_wall_curvature_per_mm` (and `_per_px`) | signed curvatures |
| `septal_centre_px`, `free_wall_centre_px` (and `_mm`) | circle centres |
| `pixel_spacing_mm`, `slice_thickness_mm`, `image_shape`, `n_slices`, `volume_path` | source info |
| `annotator`, `comment`, `annotated_at` | who, notes, when |

To load a point back into the volume: `volume[round(y), round(x), slice_index]`.

## Files

- `septal_app.py`: the Streamlit app.
- `septal_core.py`: loading, measurement and saving, with no Streamlit code, so it can be used from a notebook.
- `septal_curvature_4d.py`, `mask_smooth.py`: the mask-based reference implementation. The app does not import them.

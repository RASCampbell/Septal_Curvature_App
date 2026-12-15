"""Streamlit app for annotating the septal curvature ratio on short-axis cMRI volumes.

Run with:
    streamlit run septal_app.py -- --data-dir /path/to/volumes [--out-dir /path/to/output] [--annotator NAME]

Everything after the bare "--" is passed to this script rather than to Streamlit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_image_coordinates import streamlit_image_coordinates

import septal_core as core

DEFAULT_OUT_NAME = "septal_annotations"
DISPLAY_WIDTH = 640  # px; the cropped slice is scaled to this width
POINT_RADIUS = 5
MODES = {"Septal": core.SEPTAL, "Free wall": core.FREE_WALL}
RGB = {core.SEPTAL: (0, 255, 255), core.FREE_WALL: (255, 165, 0)}
FILTERS = ("Pending", "Annotated", "All")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Septal curvature annotation app")
    parser.add_argument("--data-dir", help="Folder of 3D SAX NIfTI volumes (.nii / .nii.gz)")
    parser.add_argument("--out-dir", help=f"Output folder (default: <data-dir>/{DEFAULT_OUT_NAME})")
    parser.add_argument("--annotator", default="", help="Annotator name stored with each annotation")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-left: 2rem; padding-right: 2rem; padding-top: 2rem; }
</style>
"""


@st.cache_resource(max_entries=8, show_spinner=False)
def load_volume(path: str):
    return core.load_volume(path)


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Septal curvature annotation", layout="wide")
st.markdown(PAGE_CSS, unsafe_allow_html=True)
args = parse_args()

if not args.data_dir:
    st.error("No data folder given. Start the app with:\n\n"
             "`streamlit run septal_app.py -- --data-dir /path/to/volumes`")
    st.stop()
data_dir = Path(args.data_dir).expanduser().resolve()
if not data_dir.is_dir():
    st.error(f"Data folder not found: `{data_dir}`")
    st.stop()
out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else data_dir / DEFAULT_OUT_NAME

volume_paths = {core.case_id(p): p for p in core.list_volumes(data_dir)}
all_cases = list(volume_paths)
if not all_cases:
    st.error(f"No .nii / .nii.gz files in `{data_dir}`")
    st.stop()

ss = st.session_state
ss.setdefault("annotator", args.annotator)
ss.setdefault("filter", "Pending")
ss.setdefault("mode", "Septal")
ss.setdefault("zoom", 2.0)
ss.setdefault("pan_x", 0.5)
ss.setdefault("pan_y", 0.5)
ss.setdefault("hi_pct", 99.5)
ss.setdefault("last_click", None)
ss.setdefault("flash", None)

annotated = {c for c in all_cases if core.is_annotated(out_dir, c)}


def in_filter(case: str, filt: str) -> bool:
    return filt == "All" or (case in annotated) == (filt == "Annotated")


queue = [c for c in all_cases if in_filter(c, ss.filter)]


# --------------------------------------------------------------------------- #
# Per-case state: points, slice and comment live in plain (non-widget) keys so they
# survive switching between cases.
# --------------------------------------------------------------------------- #
def case_state(case: str, n_slices: int) -> dict:
    key = f"state_{case}"
    if key not in ss:
        ann = core.load_annotation(out_dir, case)
        if ann:
            ss[key] = {
                core.SEPTAL: [tuple(p) for p in ann["septal_points_px"]],
                core.FREE_WALL: [tuple(p) for p in ann["free_wall_points_px"]],
                "history": [],
                "slice": int(ann["slice_index"]),
                "comment": ann.get("comment", ""),
            }
        else:
            ss[key] = {core.SEPTAL: [], core.FREE_WALL: [], "history": [], "slice": n_slices // 2, "comment": ""}
    return ss[key]


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
def go_to(case: str) -> None:
    ss.case = case


def step(delta: int) -> None:
    if ss.case in queue:
        ss.case = queue[(queue.index(ss.case) + delta) % len(queue)]


def on_slice_change(case: str) -> None:
    st_ = ss[f"state_{case}"]
    new = ss[f"slice_widget_{case}"] - 1
    if new != st_["slice"] and (st_[core.SEPTAL] or st_[core.FREE_WALL]):
        st_[core.SEPTAL], st_[core.FREE_WALL], st_["history"] = [], [], []
        ss.flash = ("warning", "Slice changed: the points were cleared.")
        ss.mode = "Septal"
    st_["slice"] = new


def on_comment_change(case: str) -> None:
    ss[f"state_{case}"]["comment"] = ss[f"comment_widget_{case}"]


def handle_click(widget_key: str) -> None:
    val = ss.get(widget_key)
    if not val or val.get("unix_time") == ss.last_click:
        return
    ss.last_click = val["unix_time"]
    view = ss.view
    # Pixel-centre convention: display pixel offsetX covers [offsetX, offsetX + 1) of the rendered width
    x = view["c0"] - 0.5 + (val["x"] + 0.5) * view["cw"] / val["width"]
    y = view["r0"] - 0.5 + (val["y"] + 0.5) * view["ch"] / val["height"]
    st_ = ss[f"state_{view['case']}"]
    wall = MODES[ss.mode]
    if len(st_[wall]) >= 3:
        ss.flash = ("warning", f"{ss.mode} already has 3 points. Undo or clear them first, or switch wall.")
        return
    st_[wall].append((round(float(x), 2), round(float(y), 2)))
    st_["history"].append(wall)
    if wall == core.SEPTAL and len(st_[wall]) == 3 and len(st_[core.FREE_WALL]) < 3:
        ss.mode = "Free wall"
    elif wall == core.FREE_WALL and len(st_[wall]) == 3 and len(st_[core.SEPTAL]) < 3:
        ss.mode = "Septal"


def undo(case: str) -> None:
    st_ = ss[f"state_{case}"]
    if st_["history"]:
        wall = st_["history"].pop()
    else:  # points loaded from a saved annotation have no history
        wall = MODES[ss.mode] if st_[MODES[ss.mode]] else next((w for w in MODES.values() if st_[w]), None)
    if wall and st_[wall]:
        st_[wall].pop()
        ss.mode = "Septal" if wall == core.SEPTAL else "Free wall"


def clear(case: str, wall: str) -> None:
    st_ = ss[f"state_{case}"]
    st_[wall] = []
    st_["history"] = [w for w in st_["history"] if w != wall]
    ss.mode = "Septal" if wall == core.SEPTAL else "Free wall"


def save(case: str, m: dict) -> None:
    st_ = ss[f"state_{case}"]
    vol, img, spacing, thickness = load_volume(str(volume_paths[case]))
    try:
        folder = core.save_annotation(out_dir, case, volume_paths[case], st_["slice"], vol, img, spacing, thickness,
                                      st_[core.SEPTAL], st_[core.FREE_WALL], m, ss.annotator, st_["comment"])
    except OSError as e:
        ss.flash = ("error", f"Could not save to `{out_dir}`: {e}")
        return
    ss.flash = ("success", f"Saved {case} (ratio {m['septal_curvature_ratio']:.3f}) to `{folder}`")
    annotated.add(case)
    # Move on to the next case (after this one) that is still in the current filter
    i = all_cases.index(case)
    for c in all_cases[i + 1:] + all_cases[:i]:
        if in_filter(c, ss.filter):
            ss.case = c
            break
    ss.mode = "Septal"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Septal curvature")
    st.text_input("Annotator", key="annotator")
    st.radio("Show", FILTERS, key="filter", horizontal=True)
    st.progress(len(annotated) / len(all_cases), text=f"{len(annotated)} / {len(all_cases)} annotated")
    if queue:
        if ss.get("case") not in queue:
            ss.case = queue[0]
        st.selectbox("Case", queue, key="case",
                     format_func=lambda c: f"{'✅ ' if c in annotated else ''}{c}")
    st.divider()
    st.subheader("Display")
    st.slider("Zoom", 1.0, 4.0, step=0.25, key="zoom")
    st.slider("Pan left / right", 0.0, 1.0, step=0.01, key="pan_x")
    st.slider("Pan up / down", 0.0, 1.0, step=0.01, key="pan_y")
    st.slider("Brightness (upper percentile)", 90.0, 100.0, step=0.1, key="hi_pct",
              help="Lower values make the image brighter.")
    st.divider()
    st.caption(f"Volumes: `{data_dir}`")
    st.caption(f"Output: `{out_dir}`")

if ss.flash:
    kind, msg = ss.flash
    getattr(st, kind)(msg)
    ss.flash = None

if not queue:
    st.success(f"Nothing to show for “{ss.filter}”." + (" All volumes are annotated." if ss.filter == "Pending" else ""))
    st.stop()

# --------------------------------------------------------------------------- #
# Main panel
# --------------------------------------------------------------------------- #
case = ss.case
try:
    vol, nifti_img, spacing, thickness = load_volume(str(volume_paths[case]))
except Exception as e:  # noqa: BLE001 - show any load problem in the app
    st.error(f"Could not load `{volume_paths[case].name}`: {e}")
    st.stop()
H, W, S = vol.shape
state = case_state(case, S)

head_l, head_r = st.columns([5, 2])
head_l.subheader(f"{'✅ ' if case in annotated else ''}{case}")
head_l.caption(f"Case {queue.index(case) + 1} of {len(queue)} ({ss.filter.lower()}) · {H}×{W}×{S} · "
               f"pixel {spacing[0]:.3g}×{spacing[1]:.3g} mm · slice thickness {thickness:.3g} mm"
               + (" · already annotated: saving again overwrites it" if case in annotated else ""))
b_back, b_next = head_r.columns(2)
b_back.button("◀ Back", on_click=step, args=(-1,), width="stretch")
b_next.button("Next ▶", on_click=step, args=(1,), width="stretch")

col_img, col_ctrl = st.columns([3, 2], gap="large")

with col_ctrl:
    st.slider("Slice", 1, S, value=state["slice"] + 1, key=f"slice_widget_{case}",
              on_change=on_slice_change, args=(case,),
              help="Choose the mid-ventricular slice. Changing the slice clears the points.")
    st.radio("Placing points on", list(MODES), key="mode", horizontal=True)
    n_s, n_f = len(state[core.SEPTAL]), len(state[core.FREE_WALL])
    st.caption(f":blue[**Septal {n_s}/3**] · :orange[**Free wall {n_f}/3**]. Click on the image to add a point "
               "at the centre of the wall.")
    c1, c2, c3 = st.columns(3)
    c1.button("↶ Undo", on_click=undo, args=(case,), width="stretch", disabled=not (n_s or n_f))
    c2.button("Clear septal", on_click=clear, args=(case, core.SEPTAL), width="stretch", disabled=not n_s)
    c3.button("Clear free wall", on_click=clear, args=(case, core.FREE_WALL), width="stretch",
              disabled=not n_f)

slice_idx = state["slice"]
slice_2d = vol[:, :, slice_idx]

# Crop (zoom / pan) in pixel units, then scale for display (stretched rows if the pixels are not square)
cw, ch = max(8, int(round(W / ss.zoom))), max(8, int(round(H / ss.zoom)))
c0 = int(np.clip(round(ss.pan_x * W - cw / 2), 0, W - cw))
r0 = int(np.clip(round(ss.pan_y * H - ch / 2), 0, H - ch))
disp = core.display_slice(slice_2d, 0.5, ss.hi_pct)[r0:r0 + ch, c0:c0 + cw]
sx = DISPLAY_WIDTH / cw
sy = sx * spacing[0] / spacing[1]
pil = Image.fromarray(disp).resize((int(round(cw * sx)), int(round(ch * sy))), Image.BICUBIC).convert("RGB")
ss.view = {"case": case, "c0": c0, "r0": r0, "cw": cw, "ch": ch}


def to_disp(x: float, y: float) -> tuple[float, float]:
    return (x - c0 + 0.5) * sx, (y - r0 + 0.5) * sy


draw = ImageDraw.Draw(pil)
for wall in (core.SEPTAL, core.FREE_WALL):
    pts = state[wall]
    if len(pts) == 3:
        centre, radius = core.wall_circle(pts, spacing)
        if centre is None:
            draw.line([to_disp(*p) for p in pts], fill=RGB[wall], width=2)
        else:
            outline = core.circle_outline_px(centre, radius, spacing, n=720)
            draw.line([to_disp(x, y) for x, y in outline], fill=RGB[wall], width=2)
    for i, (x, y) in enumerate(pts, 1):
        u, v = to_disp(x, y)
        draw.ellipse([u - POINT_RADIUS, v - POINT_RADIUS, u + POINT_RADIUS, v + POINT_RADIUS],
                     fill=RGB[wall], outline=(0, 0, 0))
        draw.text((u + POINT_RADIUS + 2, v - POINT_RADIUS - 8), f"{'S' if wall == core.SEPTAL else 'F'}{i}",
                  fill=RGB[wall])

with col_img:
    click_key = f"click_{case}"
    streamlit_image_coordinates(pil, key=click_key, width="content", cursor="crosshair",
                                on_click=lambda: handle_click(click_key))
    st.caption(f"Slice {slice_idx + 1} of {S}. Cyan = septal, orange = LV free wall.")

with col_ctrl:
    st.divider()
    m = None
    if n_s == 3 and n_f == 3:
        try:
            m = core.measure(state[core.SEPTAL], state[core.FREE_WALL], spacing)
        except ValueError as e:
            st.error(str(e))
    if m is not None:
        ratio = m["septal_curvature_ratio"]
        st.metric("Septal curvature ratio", "undefined" if np.isnan(ratio) else f"{ratio:.3f}")
        if np.isnan(ratio):
            st.warning("The free-wall points are in a straight line, so the ratio is undefined. Move one of them.")
        elif m["septal_curvature_per_mm"] == 0:
            st.info("The septal points are in a straight line (flat septum): ratio 0.")
        r1, r2 = st.columns(2)
        r1.metric("Septal radius", f"{m['septal_radius_mm']:.1f} mm")
        r2.metric("Free-wall radius", f"{m['free_wall_radius_mm']:.1f} mm")
        r1.caption(f"Curvature {m['septal_curvature_per_mm']:+.4f} /mm")
        r2.caption(f"Curvature {m['free_wall_curvature_per_mm']:+.4f} /mm")
        st.caption("Ratio = septal curvature / free-wall curvature. ~1 = round LV, ~0 = flat septum, "
                   "< 0 = septum bowing into the LV.")
    else:
        st.info("Place 3 septal and 3 free-wall points to calculate the ratio.")

    st.text_input("Comment (optional)", value=state["comment"], key=f"comment_widget_{case}",
                  on_change=on_comment_change, args=(case,))
    if not ss.annotator:
        st.caption(":orange[No annotator name set (sidebar).]")
    st.button(("💾 Save (overwrite)" if case in annotated else "💾 Save") + " and go to next",
              type="primary", width="stretch", disabled=m is None,
              on_click=save, args=(case, m))

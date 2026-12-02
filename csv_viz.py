"""
3-D animation / snapshots of the VIC-3D stereo-DIC flapping-wing frames.

VIC-3D export convention:
    X, Y, Z  = REFERENCE (undeformed) coordinates  -> identical in every frame
    U, V, W  = displacement from the reference
    current position in a frame = (X+U, Y+V, Z+W)
This script plots the CURRENT position by default (COORD_MODE = "current").
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.ticker import MaxNLocator


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path("/home/dysco/FLOWUnsteady/LTF/LearnToFly-Flapping-Simulation/expt_data_highspeedcam/")
if len(sys.argv) > 1:                       # optional: python csv_viz.py <data_dir>
    DATA_DIR = Path(sys.argv[1])

OUTPUT_FILE = "flapping_wing_3D.mp4"
MAKE_VIDEO = True
VIDEO_FPS = 30
FRAME_STRIDE = 1                            # animate every Nth frame

# "current"   -> X+U, Y+V, Z+W  (the actual wing shape in that frame)
# "reference" -> X, Y, Z        (undeformed shape; the same in every frame)
COORD_MODE = "current"

# Faint grey copy of the reference shape behind the moving wing
SHOW_REFERENCE_GHOST = True

# Colour points by out-of-plane displacement W (None = single colour)
COLOR_BY = None                             # or "W"
W_CMAP = "coolwarm"

# Rotate about Z so the tip-to-tip axis lies along X (same as ALIGN_SPAN_AXIS
# in the FLOWUnsteady script). False keeps the raw VIC-3D axes.
ALIGN_SPAN_AXIS = False

# Still images of selected frame numbers (e.g. for slides). [] to skip.
SNAPSHOT_FRAMES = [2112]
SNAPSHOT_DPI = 300

# Coordinate scaling
# Use 1.0 if coordinates are already in mm.
# Use 1e-3 if coordinates are in mm and you want metres.
COORDINATE_SCALE = 1.0
COORDINATE_UNIT = "mm"

POINT_SIZE = 3
POINT_COLOR = "royalblue"
POINT_ALPHA = 0.85

LIMITS_SAMPLE_COUNT = 100


# ============================================================
# READ CSV FILES
# ============================================================

def frame_number(path):
    match = re.search(r"frame_(\d+)", path.stem) or re.search(r"\d+", path.stem)
    if match is None:
        raise ValueError(f"Cannot identify frame number: {path.name}")
    return int(match.group(1) if match.groups() else match.group())


files = sorted(DATA_DIR.glob("*.csv"), key=frame_number)
if not files:
    raise FileNotFoundError(f"No CSV files found in {DATA_DIR.resolve()}")
LAST_FRAME = frame_number(files[-1])

REQUIRED = ["X", "Y", "Z", "U", "V", "W", "sigma"]


def read_table(path):
    df = pd.read_csv(path, header=0, skipinitialspace=True)
    df.columns = [str(c).strip().strip('"').strip() for c in df.columns]
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# In-plane rotation (computed once from the reference shape of the first frame)
_ref0 = read_table(files[0])
_ref0 = _ref0[_ref0["sigma"] > 0]
if ALIGN_SPAN_AXIS:
    _A = np.c_[_ref0.X - _ref0.X.mean(), _ref0.Y - _ref0.Y.mean()]
    _w, _V = np.linalg.eigh(_A.T @ _A)
    _v1 = _V[:, np.argmax(_w)]
    _v1 = -_v1 if _v1[0] < 0 else _v1
    THETA = float(np.arctan2(_v1[1], _v1[0]))
else:
    THETA = 0.0
_C, _S = np.cos(THETA), np.sin(THETA)
REFERENCE_POINTS = None


def rotate(xyz):
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return np.c_[_C * x + _S * y, -_S * x + _C * y, z]


def load_frame(path, mode=None):
    """Return (points Nx3, W values) for valid subsets of one frame."""
    mode = mode or COORD_MODE
    df = read_table(path)
    mask = np.isfinite(df[REQUIRED]).all(axis=1) & (df["sigma"] > 0)   # drop padded/invalid
    d = df.loc[mask]
    if len(d) == 0:
        raise ValueError(f"No valid points in {path.name}")

    ref = d[["X", "Y", "Z"]].to_numpy(dtype=float)
    if mode == "current":
        pts = ref + d[["U", "V", "W"]].to_numpy(dtype=float)
    elif mode == "reference":
        pts = ref
    else:
        raise ValueError("COORD_MODE must be 'current' or 'reference'")

    return rotate(pts) * COORDINATE_SCALE, d["W"].to_numpy(dtype=float) * COORDINATE_SCALE


# ============================================================
# DETERMINE FIXED 3D AXIS LIMITS
# ============================================================

def determine_limits(files):
    n = min(LIMITS_SAMPLE_COUNT, len(files))
    indices = np.unique(np.linspace(0, len(files) - 1, n, dtype=int))
    print("Determining 3D plotting limits...")
    all_points = np.vstack([load_frame(files[i])[0] for i in indices])
    if SHOW_REFERENCE_GHOST:
        all_points = np.vstack([all_points, load_frame(files[0], "reference")[0]])
    pmin, pmax = all_points.min(axis=0), all_points.max(axis=0)
    padding = 0.08 * np.maximum(pmax - pmin, 1e-6)                      # 8% padding
    return pmin - padding, pmax + padding


# ============================================================
# FIGURE
# ============================================================

def make_figure(pmin, pmax, w_range):
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    if SHOW_REFERENCE_GHOST:
        ref, _ = load_frame(files[0], "reference")
        ax.scatter(ref[:, 0], ref[:, 1], ref[:, 2], s=POINT_SIZE * 0.6, c="0.75",
                   alpha=0.25, linewidths=0, depthshade=False)

    pts, w = load_frame(files[0])
    kw = dict(s=POINT_SIZE, alpha=POINT_ALPHA, linewidths=0, depthshade=False)
    if COLOR_BY == "W":
        scatter = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=w, cmap=W_CMAP,
                             vmin=w_range[0], vmax=w_range[1], **kw)
        cb = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.12)
        cb.set_label(f"W ({COORDINATE_UNIT})")
    else:
        scatter = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=POINT_COLOR, **kw)

    ax.set_xlim(pmin[0], pmax[0])
    ax.set_ylim(pmin[1], pmax[1])
    ax.set_zlim(pmin[2], pmax[2])
    ax.set_box_aspect(np.maximum(pmax - pmin, 1e-6))                  # true aspect ratio

    # Avoid crowded / overlapping tick labels on short axes
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))

    ax.set_xlabel(f"X ({COORDINATE_UNIT})", labelpad=18)
    ax.set_ylabel(f"Y ({COORDINATE_UNIT})", labelpad=14)
    ax.set_zlabel(f"Z ({COORDINATE_UNIT})", labelpad=10)
    ax.view_init(elev=25, azim=-55)
    ax.set_proj_type("ortho")

    title = ax.set_title("", pad=0, y=0.98)
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.04, top=0.98)
    return fig, ax, scatter, title


def update_scatter(scatter, title, path):
    pts, w = load_frame(path)
    scatter._offsets3d = (pts[:, 0], pts[:, 1], pts[:, 2])
    if COLOR_BY == "W":
        scatter.set_array(w)
    label = "current shape" if COORD_MODE == "current" else "reference shape"
    title.set_text(f"Flapping Wing - Frame {frame_number(path)}/{LAST_FRAME}  ({label})")


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Found {len(files)} CSV files  (plotting {COORD_MODE} coordinates)")
    if ALIGN_SPAN_AXIS:
        print(f"Span-axis rotation about Z: {np.degrees(THETA):.2f} deg")

    pmin, pmax = determine_limits(files)
    w_range = (0.0, 1.0)
    if COLOR_BY == "W":
        idx = np.unique(np.linspace(0, len(files) - 1, min(LIMITS_SAMPLE_COUNT, len(files)), dtype=int))
        ws = np.concatenate([load_frame(files[i])[1] for i in idx])
        w_range = (float(np.percentile(ws, 1)), float(np.percentile(ws, 99)))

    fig, ax, scatter, title = make_figure(pmin, pmax, w_range)

    # --- still images for slides -----------------------------------------
    by_number = {frame_number(f): f for f in files}
    for n in SNAPSHOT_FRAMES:
        if n not in by_number:
            print(f"  Snapshot frame {n} not found -- skipped")
            continue
        update_scatter(scatter, title, by_number[n])
        out = f"flapping_wing_frame_{n:06d}_{COORD_MODE}.png"
        fig.savefig(out, dpi=SNAPSHOT_DPI, bbox_inches="tight", pad_inches=0.2)
        print(f"  Snapshot saved: {out}")

    # --- animation ---------------------------------------------------------
    if not MAKE_VIDEO:
        return
    anim_files = files[::FRAME_STRIDE]

    def update(i):
        update_scatter(scatter, title, anim_files[i])
        return scatter, title

    animation = FuncAnimation(fig, update, frames=len(anim_files),
                              interval=1000.0 / VIDEO_FPS, blit=False,
                              repeat=False, cache_frame_data=False)
    print("Generating 3D animation...")
    writer = FFMpegWriter(fps=VIDEO_FPS, codec="libx264", bitrate=6000,
                          extra_args=["-pix_fmt", "yuv420p"])
    animation.save(OUTPUT_FILE, writer=writer, dpi=180)
    print(f"Video saved: {OUTPUT_FILE}")
    plt.show()


if __name__ == "__main__":
    main()

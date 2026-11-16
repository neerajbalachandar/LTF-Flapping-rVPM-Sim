
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


# ============================================================
# USER SETTINGS
# ============================================================

DATA_DIR = Path("/home/dysco/FLOWUnsteady/LTF/LearnToFly-Flapping-Simulation/expt_data_highspeedcam/")

OUTPUT_FILE = "flapping_wing_3D.mp4"

VIDEO_FPS = 30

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
    match = re.search(r"\d+", path.stem)

    if match is None:
        raise ValueError(f"Cannot identify frame number: {path.name}")

    return int(match.group())


files = sorted(
    DATA_DIR.glob("*.csv"),
    key=frame_number
)

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR.resolve()}"
    )


def load_frame(path):

    df = pd.read_csv(
        path,
        header=0,
        skipinitialspace=True
    )

    # Clean column names
    df.columns = [
        str(c).strip().strip('"').strip()
        for c in df.columns
    ]

    required = ["X", "Y", "Z"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path.name}: {missing}"
        )

    # Convert coordinates to numerical values
    for col in ["X", "Y", "Z"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remove invalid coordinates
    mask = np.isfinite(
        df[["X", "Y", "Z"]]
    ).all(axis=1)

    # Remove padded/invalid points
    if "sigma" in df.columns:

        df["sigma"] = pd.to_numeric(
            df["sigma"],
            errors="coerce"
        )

        mask &= (
            np.isfinite(df["sigma"])
            & (df["sigma"] > 0)
        )

    points = df.loc[
        mask,
        ["X", "Y", "Z"]
    ].to_numpy(dtype=float)

    if len(points) == 0:
        raise ValueError(
            f"No valid points in {path.name}"
        )

    return points * COORDINATE_SCALE


# ============================================================
# DETERMINE FIXED 3D AXIS LIMITS
# ============================================================

def determine_limits(files):

    n = min(LIMITS_SAMPLE_COUNT, len(files))

    indices = np.unique(
        np.linspace(
            0,
            len(files) - 1,
            n,
            dtype=int
        )
    )

    all_points = []

    print("Determining 3D plotting limits...")

    for i in indices:

        points = load_frame(files[i])

        all_points.append(points)

    all_points = np.vstack(all_points)

    pmin = np.min(all_points, axis=0)
    pmax = np.max(all_points, axis=0)

    span = pmax - pmin

    # Add 8% padding
    padding = 0.08 * np.maximum(
        span,
        1e-6
    )

    pmin -= padding
    pmax += padding

    return pmin, pmax


# ============================================================
# MAIN ANIMATION
# ============================================================

def main():

    print(f"Found {len(files)} CSV files")

    first_frame = load_frame(files[0])

    print(
        f"Valid points in first frame: {len(first_frame)}"
    )

    pmin, pmax = determine_limits(files)

    # Create ONE 3D figure
    fig = plt.figure(figsize=(11, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # Initial scatter plot
    scatter = ax.scatter(
        first_frame[:, 0],
        first_frame[:, 1],
        first_frame[:, 2],
        s=POINT_SIZE,
        c=POINT_COLOR,
        alpha=POINT_ALPHA,
        linewidths=0,
        depthshade=False
    )

    # Fixed limits for all frames
    ax.set_xlim(pmin[0], pmax[0])
    ax.set_ylim(pmin[1], pmax[1])
    ax.set_zlim(pmin[2], pmax[2])

    # Preserve physical aspect ratio
    ax.set_box_aspect(
        np.maximum(pmax - pmin, 1e-6)
    )

    # Labels
    ax.set_xlabel(f"X ({COORDINATE_UNIT})", labelpad=10)
    ax.set_ylabel(f"Y ({COORDINATE_UNIT})", labelpad=10)
    ax.set_zlabel(f"Z ({COORDINATE_UNIT})", labelpad=10)

    # Camera position
    ax.view_init(
        elev=25,
        azim=-55
    )

    # Orthographic projection
    ax.set_proj_type("ortho")

    title = ax.set_title(
        f"Flapping Wing - Frame 1/{len(files)}",
        pad=20
    )

    # --------------------------------------------------------
    # Update animation
    # --------------------------------------------------------

    def update(i):

        points = load_frame(files[i])

        # Update 3D point coordinates
        scatter._offsets3d = (
            points[:, 0],
            points[:, 1],
            points[:, 2]
        )

        title.set_text(
            f"Flapping Wing - Frame {i+1}/{len(files)}"
        )

        return scatter, title

    animation = FuncAnimation(
        fig,
        update,
        frames=len(files),
        interval=1000.0 / VIDEO_FPS,
        blit=False,
        repeat=False,
        cache_frame_data=False
    )

    # --------------------------------------------------------
    # Save video
    # --------------------------------------------------------

    print("Generating 3D animation...")

    writer = FFMpegWriter(
        fps=VIDEO_FPS,
        codec="libx264",
        bitrate=6000,
        extra_args=[
            "-pix_fmt",
            "yuv420p"
        ]
    )

    animation.save(
        OUTPUT_FILE,
        writer=writer,
        dpi=180
    )

    print(f"Video saved: {OUTPUT_FILE}")

    plt.show()


if __name__ == "__main__":
    main()


import numpy as np
import pandas as pd
from pathlib import Path
import re

DATA_DIR = Path("./expt_data_highspeedcam")

files = sorted(
    DATA_DIR.glob("*.csv"),
    key=lambda f: int(re.search(r"\d+", f.stem).group())
)

def load_frame(path):

    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [
        str(c).strip().strip('"').strip()
        for c in df.columns
    ]

    cols = ["x", "y", "X", "Y", "Z", "sigma"]

    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df[
        (df["sigma"] > 0) &
        np.isfinite(df[cols]).all(axis=1)
    ].copy()

    # Match points by camera pixel coordinates
    df = df.drop_duplicates(["x", "y"])
    df = df.set_index(["x", "y"])

    return df


def compare_frames(path1, path2):

    a = load_frame(path1)
    b = load_frame(path2)

    common = a.index.intersection(b.index)

    A = a.loc[common, ["X", "Y", "Z"]].to_numpy()
    B = b.loc[common, ["X", "Y", "Z"]].to_numpy()

    displacement = np.linalg.norm(B - A, axis=1)

    print(f"\n{path1.name} -> {path2.name}")
    print("Common points:", len(common))
    print("Mean displacement:", np.mean(displacement))
    print("RMS displacement:",
          np.sqrt(np.mean(displacement**2)))
    print("95th percentile:", np.percentile(displacement, 95))
    print("Maximum displacement:", np.max(displacement))


# Consecutive frames
for i in range(10):
    compare_frames(files[i], files[i+1])

# Compare frames approximately one suspected cycle apart
compare_frames(files[0], files[381])
compare_frames(files[381], files[763])

# Compare distant frames
compare_frames(files[0], files[-1])

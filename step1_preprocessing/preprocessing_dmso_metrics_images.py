"""
preprocessing_dmso_metrics_images.py  -  Step 1a (DMSO files only)

Measures the brightness of the DMSO (control) cells. From these numbers the next
script works out how to scale the images of EVERY compound in this replicate, so
all compounds are scaled in the same way.

Usage:   python preprocessing_dmso_metrics_images.py  <czi_file>  <metrics_folder>

Writes into <metrics_folder> (one pair of files per DMSO well, so different
wells never overwrite each other):
    <well>_cell_metrics.csv       brightness numbers for every cell
    <well>_laplacian_montage.png  a picture of cells ordered from blurry to sharp
                                  (use it to check that the focus cut-off is sensible)

You normally never run this by hand: submit_compound.sh -> preprocess_job.sh does it.
"""
import argparse
import os

import numpy as np
import pandas as pd
from aicspylibczi import CziFile
from skimage.filters import laplace
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")          # draw to files (the cluster has no screen)
import matplotlib.pyplot as plt

from czi_helpers import (ANALYSIS_CHANNEL, crop_cells, find_cells,
                         get_well_name, read_tile_channels)


def save_focus_montage(examples, out_path):
    """Draw ~30 cells, evenly spread from the blurriest to the sharpest."""
    if len(examples) == 0:
        print("No cells found - skipping the focus montage.")
        return

    examples = sorted(examples, key=lambda x: x["laplace"])
    n_examples = min(30, len(examples))
    indices = np.linspace(0, len(examples) - 1, n_examples).astype(int)
    selected = [examples[i] for i in indices]

    n_cols = 6
    n_rows = int(np.ceil(len(selected) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 3 * n_rows))
    axes = np.asarray(axes).flatten()

    for ax, example in zip(axes, selected):
        img = example["image"]
        ax.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99))
        ax.set_title(f"{example['laplace']:.2f}")
        ax.axis("off")
    for ax in axes[len(selected):]:      # hide unused panels
        ax.axis("off")

    fig.suptitle("Cell crops (analysis channel, middle z-slice) ordered by Laplacian variance",
                 fontsize=16)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Measure DMSO cell brightness for one .czi file.")
    parser.add_argument("czi_file", help="path to one DMSO .czi file")
    parser.add_argument("metrics_dir", help="folder where the results are written")
    args = parser.parse_args()

    czi = CziFile(args.czi_file)
    dims = czi.get_dims_shape()[0]
    n_tiles = dims["M"][1]
    n_channels = dims["C"][1]
    scene = dims["S"][0]
    mid_z = dims["Z"][1] // 2            # use the middle z-slice to find the cells
    well = get_well_name(args.czi_file)

    os.makedirs(args.metrics_dir, exist_ok=True)

    rows = []
    focus_examples = []
    for tile_num in tqdm(range(n_tiles)):
        channels = read_tile_channels(czi, tile_num, scene, mid_z, n_channels)

        cells, examples = find_cells(channels)     # no focus cut-off here: we want to see everything
        focus_examples.extend(examples)

        for channel_num, img in enumerate(channels):
            for cell_num, cell in enumerate(crop_cells(img, cells)):
                rows.append({
                    "tile": tile_num,
                    "well": well,
                    "cell": cell_num,
                    "channel": channel_num,
                    "p1": np.percentile(cell, 1),
                    "p99": np.percentile(cell, 99),
                    "laplace": laplace(cell.astype(np.float32)).var(),
                })

    columns = ["tile", "well", "cell", "channel", "p1", "p99", "laplace"]
    pd.DataFrame(rows, columns=columns).to_csv(
        os.path.join(args.metrics_dir, well + "_cell_metrics.csv"), index=False)

    save_focus_montage(focus_examples,
                       os.path.join(args.metrics_dir, well + "_laplacian_montage.png"))
    print("Well " + well + ": measured " + str(len(rows) // n_channels) + " cells.")


if __name__ == "__main__":
    main()

"""
preprocessing_dmso_scaling.py  -  Step 1b (every compound, including DMSO)

Finds the cells in one .czi file, crops each cell, scales the brightness using
the DMSO numbers from Step 1a and saves every crop as a 16-bit .png file
(one file per cell, channel and z-slice).

Usage:   python preprocessing_dmso_scaling.py  <czi_file>  <output_folder>  <metrics_folder>

  <output_folder>   where the .png images are written
  <metrics_folder>  the folder written by preprocessing_dmso_metrics_images.py

You normally never run this by hand: submit_compound.sh -> preprocess_job.sh does it.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from aicspylibczi import CziFile
from PIL import Image
from tqdm import tqdm

from czi_helpers import (MIN_LAPLACIAN_VARIANCE, crop_cells, find_cells,
                         get_well_name, read_tile_channels)

# Scaling: (pixel - p1) / (p99 - p1) + OFFSET, then limited to 0 ... CAP, then divided by CAP.
OFFSET = 0.5
CAP = 3.0


def load_dmso_medians(metrics_dir, n_channels):
    """Median 1st and 99th percentile of the DMSO cells, per channel (all DMSO wells combined)."""
    metric_files = sorted(glob.glob(os.path.join(metrics_dir, "*_cell_metrics.csv")))
    if len(metric_files) == 0:
        sys.exit("ERROR: no DMSO metrics found in " + metrics_dir
                 + ". Process the DMSO compound first (see the README).")
    df = pd.concat([pd.read_csv(f) for f in metric_files], ignore_index=True)

    p1_medians = [df.loc[df["channel"] == c, "p1"].median() for c in range(n_channels)]
    p99_medians = [df.loc[df["channel"] == c, "p99"].median() for c in range(n_channels)]
    print("DMSO metrics read from " + str(len(metric_files)) + " well(s).")
    print("p1 medians :", p1_medians)
    print("p99 medians:", p99_medians)
    return p1_medians, p99_medians


def main():
    parser = argparse.ArgumentParser(description="Crop, scale and save the cells of one .czi file.")
    parser.add_argument("czi_file", help="path to one .czi file")
    parser.add_argument("output_dir", help="folder where the .png images are written")
    parser.add_argument("metrics_dir", help="folder with the DMSO metrics from Step 1a")
    args = parser.parse_args()

    czi = CziFile(args.czi_file)
    dims = czi.get_dims_shape()[0]
    n_tiles = dims["M"][1]
    n_channels = dims["C"][1]
    n_z = dims["Z"][1]
    scene = dims["S"][0]
    well = get_well_name(args.czi_file)

    os.makedirs(args.output_dir, exist_ok=True)
    p1_medians, p99_medians = load_dmso_medians(args.metrics_dir, n_channels)

    n_saved = 0
    for tile_num in tqdm(range(n_tiles)):
        # read every z-slice of this tile
        z_stack = [read_tile_channels(czi, tile_num, scene, z, n_channels) for z in range(n_z)]

        # find the cells on the middle z-slice only
        mid_z = len(z_stack) // 2
        cells, _ = find_cells(z_stack[mid_z], min_laplacian_variance=MIN_LAPLACIAN_VARIANCE)

        # crop the same cells out of every z-slice and channel, scale, and save
        for z_index, channels in enumerate(z_stack):
            crops_per_channel = [crop_cells(img, cells) for img in channels]
            for cell_num in range(len(cells)):
                for channel in range(n_channels):
                    crop = crops_per_channel[channel][cell_num]
                    low, high = p1_medians[channel], p99_medians[channel]
                    x = np.clip((crop - low) / (high - low) + OFFSET, 0, CAP) / CAP
                    file_name = ("well_" + well + "_tile_" + str(tile_num) + "_img_" + str(cell_num)
                                 + "_channel_" + str(channel) + "_z" + str(z_index) + ".png")
                    Image.fromarray(np.round(x * 65535).astype(np.uint16)).save(
                        os.path.join(args.output_dir, file_name))
        n_saved += len(cells)

    print("Well " + well + ": saved " + str(n_saved) + " cells.")


if __name__ == "__main__":
    main()

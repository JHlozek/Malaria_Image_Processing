"""
czi_helpers.py  -  functions shared by the two Step 1 scripts.

Both Step 1 scripts must find the cells in EXACTLY the same way, so the code
that does it lives here (once) instead of being copied into each script.

You will not normally run this file. The settings that decide what counts as a
"cell" are the capitalised constants just below.
"""
import os
import re

import numpy as np
import scipy.ndimage as ndimage
from skimage.filters import gaussian, laplace
from skimage.measure import label, regionprops

# ---- Settings -----------------------------------------------------------------
SEGMENT_CHANNEL = 0            # channel used to FIND the cells (zero-indexed)
ANALYSIS_CHANNEL = 2           # channel used to judge whether a cell is in focus (zero-indexed)
INTENSITY_SCALE = 0.017        # converts raw camera values to the range the thresholds expect
SEGMENT_THRESHOLD = 0.15       # after blurring, pixels brighter than this belong to a cell
BLUR_SIGMA = 4                 # amount of blurring before thresholding
MIN_BOX_SIZE = 30              # a cell's bounding box must be larger than this (pixels) ...
MAX_BOX_SIZE = 160             # ... and smaller than this
MIN_AREA = 1000                # cell area range (pixels)
MAX_AREA = 7000
CROP_HALF_SIZE = 80            # every cell is cropped to a 160 x 160 pixel square
MIN_LAPLACIAN_VARIANCE = 2.4   # focus cut-off used when saving images (blurry cells are dropped)


def get_well_name(czi_path):
    """'..._18052026_B2.czi' -> 'B2'  (the well is the text after the last underscore)."""
    stem = os.path.splitext(os.path.basename(czi_path))[0]
    well = stem.split("_")[-1]
    if not re.fullmatch(r"[A-Za-z]{1,2}[0-9]{1,2}", well):
        print("WARNING: could not read a well name like 'B2' from the file name "
              + os.path.basename(czi_path) + " - using '" + well + "' instead.")
    return well


def read_tile_channels(czi, tile_num, scene, z_slice, n_channels):
    """Read one tile at one z-slice. Returns a list with one 2D image per channel."""
    channels = []
    for c in range(n_channels):
        img = czi.read_image(C=c, M=tile_num, S=scene, Z=z_slice)[0]
        img = img.reshape((img.shape[6], img.shape[7]))
        img = img * INTENSITY_SCALE
        channels.append(img)
    return channels


def find_cells(channels, min_laplacian_variance=None):
    """
    Find the cells in one tile.

    channels                : the list returned by read_tile_channels (middle z-slice)
    min_laplacian_variance  : if given, cells whose focus score is not above this are dropped

    Returns (cells, examples):
      cells    - the accepted cells (skimage region objects, used for cropping)
      examples - for each accepted cell: its focus score, area and a small image
                 (used to draw the focus montage)
    """
    seg_img = channels[SEGMENT_CHANNEL]
    analysis_img = channels[ANALYSIS_CHANNEL]

    if np.max(seg_img) == 0:        # completely black tile: nothing to find
        return [], []

    seg_img = seg_img / np.max(seg_img)
    mask = gaussian(seg_img, sigma=BLUR_SIGMA) > SEGMENT_THRESHOLD
    mask = ndimage.binary_fill_holes(mask)
    objects = regionprops(label(mask))
    tile_h, tile_w = seg_img.shape

    cells, examples = [], []
    for obj in objects:
        min_row, min_col, max_row, max_col = obj.bbox
        box_h = max_row - min_row
        box_w = max_col - min_col

        # 1. right size?
        if not (MIN_BOX_SIZE < box_h < MAX_BOX_SIZE and MIN_BOX_SIZE < box_w < MAX_BOX_SIZE):
            continue
        if not (MIN_AREA <= obj.area < MAX_AREA):
            continue

        # 2. far enough from the tile edge for a full 160 x 160 crop?
        r, c = (int(round(v)) for v in obj.centroid)
        if (r - CROP_HALF_SIZE < 0 or c - CROP_HALF_SIZE < 0
                or r + CROP_HALF_SIZE > tile_h or c + CROP_HALF_SIZE > tile_w):
            continue

        # 3. in focus? (variance of the Laplacian: higher = sharper)
        crop = analysis_img[min_row:max_row, min_col:max_col].astype(np.float32)
        focus = laplace(crop).var()
        if min_laplacian_variance is not None and focus <= min_laplacian_variance:
            continue

        cells.append(obj)
        examples.append({"image": crop, "laplace": focus, "area": obj.area})

    return cells, examples


def crop_cells(img, cells):
    """Cut a 160 x 160 square around each cell out of a full-tile image."""
    crops = []
    for obj in cells:
        r, c = (int(round(v)) for v in obj.centroid)
        crops.append(img[r - CROP_HALF_SIZE: r + CROP_HALF_SIZE,
                         c - CROP_HALF_SIZE: c + CROP_HALF_SIZE])
    return crops

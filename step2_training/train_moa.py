"""
train_moa.py  -  Step 2: train a neural network to recognise the mechanism of
action (MoA) of a compound from images of treated cells.

This one script replaces the two notebooks it was converted from:
    --split replicate_split   (was cross_validation_moa_labels.ipynb)
    --split well_split        (was cross_validation_well_split.ipynb)

Usage (normally started for you by submit_training.sh):
    python train_moa.py --split well_split --config training_config.yaml \
                        --images-dir /scratch/USER/malaria_moa/images \
                        --results-dir /scratch/USER/malaria_moa/results

All choices (which replicate, which compounds, which z-slices, learning rate ...)
are in training_config.yaml - you should not need to edit this file.

The script is organised in numbered sections that follow the order of the work:
  1. Settings          4. The neural network
  2. Finding images    5. Training
  3. Splitting data    6. Results (numbers, plots, saved model)
"""
import argparse
import datetime
import glob
import itertools
import os
import re

import numpy as np
import pandas as pd
import yaml

import matplotlib
matplotlib.use("Agg")                 # draw plots to files (the cluster has no screen)
import matplotlib.pyplot as plt
import seaborn as sns

import skimage.io
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Activation, Conv2D, Dense, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

SCALE = 65535.0          # the images are 16-bit .png files: pixel values run from 0 to 65535


# =============================================================================
# 1. SETTINGS
# =============================================================================
def load_settings(config_path, split):
    """Read training_config.yaml: the 'common' section plus the section for this split."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    settings = dict(config["common"])
    settings.update(config[split])

    # basic sanity checks on the MoA labels
    labels = settings["moa_labels"]
    unknown = [c for c in labels if c not in settings["compounds"]]
    if unknown:
        raise ValueError("These compounds are in moa_labels but not in the 'compounds' list: "
                         + ", ".join(unknown))
    if sorted(set(labels.values())) != list(range(len(set(labels.values())))):
        raise ValueError("MoA labels must be numbered 0, 1, 2 ... with no gaps. Got: "
                         + str(sorted(set(labels.values()))))
    settings["n_moa"] = len(set(labels.values()))
    return settings


# =============================================================================
# 2. FINDING THE IMAGES
# =============================================================================
# Step 1 saved one .png per cell, channel and z-slice, named like
#   well_B2_tile_7_img_3_channel_0_z0.png
# A "cell" for training is the whole set of channel/z-slice images of that cell,
# stacked together into one multi-channel image.

def well_from_filename(path):
    """'well_B2_tile_7_...png' -> 'B2'   (older files 'well__B2_tile...' also work)."""
    match = re.search(r"well_+([A-Za-z]+[0-9]+)_tile", os.path.basename(path))
    if match is None:
        raise ValueError("Cannot read the well name from the file name: " + path)
    return match.group(1)


def well_sort_key(well):
    """Sort wells in natural order: B2, B3, ..., B10 (not B10 before B2)."""
    match = re.match(r"([A-Za-z]+)([0-9]+)", well)
    return (match.group(1), int(match.group(2)))


def find_cells(images_dir, concentration, replicate, compound, channels, z_slices):
    """List every cell of one compound in one replicate. Each cell = list of image paths."""
    folder = os.path.join(images_dir, concentration, "rep" + str(replicate), compound)
    first_files = sorted(glob.glob(os.path.join(folder, "*_channel_0_z0.png")))

    cells = []
    for first_file in first_files:
        prefix = first_file[:-len("0_z0.png")]          # everything up to "..._channel_"
        paths = [prefix + str(c) + "_z" + str(z) + ".png" for c in channels for z in z_slices]
        cells.append({"paths": paths, "compound": compound, "well": well_from_filename(first_file)})

    if cells:
        missing = [p for p in cells[0]["paths"] if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError("Expected image missing (are the channels / z_slices in "
                                    "training_config.yaml right?): " + missing[0])
    return cells


def require_images(cells, compound, folder_hint):
    if len(cells) == 0:
        raise RuntimeError("No images found for compound '" + compound + "' in " + folder_hint
                           + ". Has Step 1 been run for it?")


# =============================================================================
# 3. SPLITTING THE DATA INTO TRAIN / VALIDATION / TEST
# =============================================================================
#  train       - the images the network learns from
#  validation  - used during training to decide when to slow down / stop
#  test        - never used for learning; gives the final accuracy and plots

def build_replicate_split(images_dir, s):
    """All images of the chosen replicate(s); randomly split into train / validation / test."""
    cells = []
    for replicate in s["train_replicates"]:
        for compound in s["compounds"]:                 # same order as the compounds list
            if compound not in s["moa_labels"]:
                continue
            found = find_cells(images_dir, s["concentration"], replicate, compound,
                               s["channels"], s["z_slices"])
            require_images(found, compound, images_dir)
            print("rep" + str(replicate), compound, len(found), "cells", flush=True)
            cells += found

    X = np.array([c["paths"] for c in cells])
    y = np.array([s["moa_labels"][c["compound"]] for c in cells])

    # Balance: every MoA class gets as many images as the smallest class (random choice)
    moa_ids, freq = np.unique(y, return_counts=True)
    print("Images per MoA (before balancing):", dict(zip(moa_ids.tolist(), freq.tolist())))
    rng = np.random.default_rng(s["balance_seed"])
    min_count = int(min(freq))
    selected = np.concatenate([
        rng.choice(np.where(y == moa)[0], size=min_count, replace=False) for moa in moa_ids])
    rng.shuffle(selected)
    X, y = X[selected], to_categorical(y[selected], num_classes=s["n_moa"])

    # Split: (train) vs (holdout); the holdout is then split into validation and test.
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=s["holdout_fraction"], random_state=s["split_seed"], stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_hold, y_hold, test_size=1 - s["val_share_of_holdout"],
        random_state=s["split_seed"], stratify=y_hold)
    return X_train, y_train, X_val, y_val, X_test, y_test


def build_well_split(images_dir, s):
    """
    Hold out one well of every compound as the test data; train on all the other wells.
    The held-out wells are split again into a small test set and a larger validation set.
    """
    compounds = s["compounds"]
    train_cells, heldout_cells = [], []
    for compound in compounds:
        found = find_cells(images_dir, s["concentration"], s["replicate"], compound,
                           s["channels"], s["z_slices"])
        require_images(found, compound, images_dir)

        wells = sorted({c["well"] for c in found}, key=well_sort_key)
        index = s["heldout_well_index"]
        if index >= len(wells):
            raise RuntimeError(compound + " only has " + str(len(wells)) + " well(s) ("
                               + ", ".join(wells) + "), so heldout_well_index=" + str(index)
                               + " is too large.")
        heldout_well = wells[index]
        print(compound + ": wells " + ", ".join(wells) + "  -> held out: " + heldout_well, flush=True)

        for cell in found:
            (heldout_cells if cell["well"] == heldout_well else train_cells).append(cell)

    print("Training cells:", len(train_cells), "  Held-out cells:", len(heldout_cells))

    X_train = np.array([c["paths"] for c in train_cells])
    cpd_train = np.array([compounds.index(c["compound"]) for c in train_cells])
    moa_train = np.array([s["moa_labels"][compounds[i]] for i in cpd_train])

    X_hold = np.array([c["paths"] for c in heldout_cells])
    y_hold = to_categorical([s["moa_labels"][c["compound"]] for c in heldout_cells],
                            num_classes=s["n_moa"])

    # Balance the MoAs, sampling evenly across the compounds that share an MoA
    moa_ids, freq = np.unique(moa_train, return_counts=True)
    print("Images per MoA (before balancing):", dict(zip(moa_ids.tolist(), freq.tolist())))
    rng = np.random.default_rng(s["balance_seed"])
    min_count = int(freq.min())

    def sample_moa(moa, n):
        """Draw n images from one MoA, spread as evenly as possible over its compounds."""
        moa_idx = np.where(moa_train == moa)[0]
        per_cpd = [moa_idx[cpd_train[moa_idx] == c] for c in np.unique(cpd_train[moa_idx])]
        for a in per_cpd:
            rng.shuffle(a)
        # take one image from each compound in turn; compounds that run out are skipped
        interleaved = [i for tup in itertools.zip_longest(*per_cpd) for i in tup if i is not None]
        return np.array(interleaved[:n])

    selected = np.concatenate([sample_moa(m, min_count) for m in moa_ids])
    rng.shuffle(selected)
    X_train = X_train[selected]
    y_train = to_categorical(moa_train[selected], num_classes=s["n_moa"])

    # Held-out wells -> test (small) + validation (large), exactly as in the original notebook
    X_test, X_val, y_test, y_val = train_test_split(
        X_hold, y_hold, test_size=1 - s["heldout_test_fraction"],
        random_state=s["split_seed"], stratify=y_hold)
    return X_train, y_train, X_val, y_val, X_test, y_test


class DataGenerator(tf.keras.utils.Sequence):
    """Hands the network batches of images, reading the .png files from disk as needed."""

    def __init__(self, X_paths, y, batch_size=32, datagen=None, shuffle=True):
        super().__init__()
        assert len(X_paths) == len(y)
        self.X_paths, self.y = X_paths, y
        self.batch_size, self.datagen, self.shuffle = batch_size, datagen, shuffle
        self.indexes = np.arange(len(self.X_paths))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.X_paths) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]
        X_batch, y_batch = [], self.y[batch_idx]
        for i in batch_idx:
            slices = [skimage.io.imread(p) for p in self.X_paths[i]]
            img = np.transpose(np.stack(slices).astype(np.float32) / SCALE, (1, 2, 0))
            if self.datagen is not None:                      # random flips: training only
                img = self.datagen.apply_transform(img, self.datagen.get_random_transform(img.shape))
            X_batch.append(img)
        return np.array(X_batch), y_batch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)


# =============================================================================
# 4. THE NEURAL NETWORK
# =============================================================================
def build_model(n_input_channels, n_classes):
    """A convolutional neural network: 6 convolution blocks, then 3 dense layers."""
    inputs = Input(shape=(160, 160, n_input_channels))

    x = Conv2D(16, (3, 3), activation='relu', padding='same')(inputs)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D(pool_size=(2, 2))(x)

    x = Conv2D(512, (3, 3), activation='relu', padding='same')(x)

    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dense(64, activation='relu')(x)
    x = Dense(32, activation='relu')(x)      # the 32 numbers used for the UMAP plot

    x = Dense(n_classes)(x)                  # output: one score per MoA
    outputs = Activation('softmax')(x)
    return Model(inputs=inputs, outputs=outputs)


# =============================================================================
# 5. TRAINING
# =============================================================================
def train_model(model, train_gen, val_gen, s, history_csv):
    model.compile(loss='categorical_crossentropy',
                  optimizer=tf.keras.optimizers.Adam(learning_rate=s["learning_rate"]),
                  metrics=['accuracy'])
    callbacks = [
        # lower the learning rate when the validation loss stops improving ...
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=s["reduce_lr_patience"],
                          mode='min', verbose=1),
        # ... and stop training altogether if it still does not improve
        EarlyStopping(monitor='val_loss', patience=s["early_stop_patience"], verbose=1, mode='min'),
        CSVLogger(history_csv),            # one line per epoch, saved to a file
    ]
    return model.fit(train_gen, epochs=s["max_epochs"], validation_data=val_gen,
                     callbacks=callbacks, verbose=2)


# =============================================================================
# 6. RESULTS
# =============================================================================
def plot_training_curves(history, out_path):
    plt.figure(figsize=(15, 6))
    plt.subplot(121)
    plt.title('Accuracy')
    plt.plot(history.history['accuracy'], label='accuracy')
    plt.plot(history.history['val_accuracy'], label='val_accuracy')
    plt.ylim([0.1, 1.025])
    plt.grid()
    plt.legend()
    plt.subplot(122)
    plt.title('Loss')
    plt.plot(history.history['loss'], label='loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion_matrices(X_test, y_true, y_pred, accuracy, s, out_dir):
    n_moa = s["n_moa"]

    # (a) true MoA vs predicted MoA
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_moa)))
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='g', cmap='Blues')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Multiclass Confusion Matrix | {0}% Accuracy'.format(int(accuracy * 1000) / 10))
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    # (b) rows = individual compounds, columns = predicted MoA
    cpds = sorted([c for c in s["compounds"] if c in s["moa_labels"]], key=s["moa_labels"].get)
    cpd_test = [os.path.basename(os.path.dirname(paths[0])) for paths in X_test]
    cm_cpd = np.zeros((len(cpds), n_moa), dtype=int)
    for cpd, pred in zip(cpd_test, y_pred):
        cm_cpd[cpds.index(cpd), pred] += 1
    ylabels = [c + " (MoA " + str(s["moa_labels"][c]) + ")" for c in cpds]

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_cpd, annot=True, fmt='g', cmap='Blues',
                xticklabels=range(n_moa), yticklabels=ylabels)
    plt.xlabel('Predicted MoA Label')
    plt.ylabel('True Compound')
    plt.title('MoA Confusion Matrix by Compound')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_by_compound.png"), bbox_inches="tight")
    plt.close()


def plot_umap(model, test_gen, y_true, n_moa, out_path):
    """UMAP picture of the network's 32-number summary of each test image."""
    import umap
    embedding_model = Model(inputs=model.input, outputs=model.layers[-3].output)
    embeddings = embedding_model.predict(test_gen, verbose=0)
    coords = umap.UMAP().fit_transform(embeddings)

    colours = plt.get_cmap("tab10")
    plt.figure(figsize=(7, 5))
    for moa in range(n_moa):
        mask = y_true == moa
        plt.scatter(coords[mask, 0], coords[mask, 1], s=2, color=colours(moa), label="MoA " + str(moa))
    plt.legend(markerscale=5)
    plt.title("MoA_32dim", fontsize=14, fontweight='bold', family='sans-serif')
    plt.xlabel('UMAP 1', fontsize=12, fontweight='bold')
    plt.ylabel('UMAP 2', fontsize=12, fontweight='bold')
    plt.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train the MoA classifier (Step 2).")
    parser.add_argument("--split", required=True, choices=["replicate_split", "well_split"])
    parser.add_argument("--config", required=True, help="path to training_config.yaml")
    parser.add_argument("--images-dir", required=True, help="folder written by Step 1")
    parser.add_argument("--results-dir", required=True, help="folder where results are saved")
    args = parser.parse_args()

    s = load_settings(args.config, args.split)

    # a new results folder for every run, so nothing is ever overwritten
    run_name = args.split + "_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if os.environ.get("SLURM_JOB_ID"):
        run_name += "_job" + os.environ["SLURM_JOB_ID"]
    run_dir = os.path.join(args.results_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "settings_used.yaml"), "w") as f:
        yaml.safe_dump(s, f)            # a record of exactly what this run used
    print("Results will be saved in:", run_dir)
    print("GPUs visible to TensorFlow:", tf.config.get_visible_devices('GPU'))

    # ---- data ----
    if args.split == "replicate_split":
        X_train, y_train, X_val, y_val, X_test, y_test = build_replicate_split(args.images_dir, s)
    else:
        X_train, y_train, X_val, y_val, X_test, y_test = build_well_split(args.images_dir, s)
    print("Train per MoA:", y_train.sum(axis=0))
    print("Validation per MoA:", y_val.sum(axis=0))
    print("Test per MoA:", y_test.sum(axis=0), flush=True)

    augmented_datagen = ImageDataGenerator(horizontal_flip=True, vertical_flip=True, fill_mode='nearest')
    train_gen = DataGenerator(X_train, y_train, s["batch_size"], datagen=augmented_datagen, shuffle=True)
    val_gen = DataGenerator(X_val, y_val, s["batch_size"], datagen=None, shuffle=False)
    test_gen = DataGenerator(X_test, y_test, s["batch_size"], datagen=None, shuffle=False)

    # ---- model and training ----
    model = build_model(len(s["channels"]) * len(s["z_slices"]), s["n_moa"])
    model.summary()
    history = train_model(model, train_gen, val_gen, s, os.path.join(run_dir, "history.csv"))
    if s["save_model"]:
        model.save(os.path.join(run_dir, "model.keras"))

    # ---- results ----
    plot_training_curves(history, os.path.join(run_dir, "training_curves.png"))

    test_loss, test_accuracy = model.evaluate(test_gen, verbose=2)
    print("TEST accuracy:", test_accuracy, "  loss:", test_loss)
    with open(os.path.join(run_dir, "test_metrics.txt"), "w") as f:
        f.write("test_accuracy " + str(test_accuracy) + "\ntest_loss " + str(test_loss) + "\n")

    probabilities = model.predict(test_gen, verbose=2)
    y_true = np.argmax(y_test, axis=1)
    y_pred = np.argmax(probabilities, axis=1)
    plot_confusion_matrices(X_test, y_true, y_pred, test_accuracy, s, run_dir)

    predictions = pd.DataFrame({
        "image": [paths[0] for paths in X_test],
        "compound": [os.path.basename(os.path.dirname(paths[0])) for paths in X_test],
        "true_moa": y_true,
        "predicted_moa": y_pred,
    })
    for moa in range(s["n_moa"]):
        predictions["prob_moa" + str(moa)] = probabilities[:, moa]
    predictions.to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False)

    if s["make_umap"]:
        try:
            plot_umap(model, test_gen, y_true, s["n_moa"], os.path.join(run_dir, "umap.png"))
        except Exception as error:      # the UMAP is a "nice to have": never lose the run over it
            print("WARNING: the UMAP plot could not be made:", error)

    print("Finished. Results are in:", run_dir)


if __name__ == "__main__":
    main()

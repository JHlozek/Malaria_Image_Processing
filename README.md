# Malaria image processing

Turns microscope images of malaria parasites into trained neural-network models that
recognise a compound's **mechanism of action (MoA)**.

There are **two steps**. You do Step 1 first, then Step 2.

```
 Microscope files          STEP 1                     Cell images            STEP 2                    Results
   (.czi files)       PREPROCESSING            (.png, one per cell)     MODEL TRAINING          (accuracy, plots,
  on the shared  ──►  runs on the cluster  ──►  on cluster scratch  ──►  runs on the cluster ──►  saved model)
      drive           (normal nodes)                                      (GPU node)
```

| | What it does | Where it runs | How long | How often |
|---|---|---|---|---|
| **Step 1 – Preprocessing** | Finds the cells in the big microscope files, crops each one, scales its brightness and saves small `.png` images | Cluster, normal (CPU) nodes | Hours per compound | Once for every compound of every replicate |
| **Step 2 – Model training** | Teaches a neural network to tell the compounds' MoAs apart using those images, then tests how well it works | Cluster, GPU node | Hours | Whenever you want to train or re-train |

**Everything you normally need to change is in two text files:**
`config.sh` (cluster settings and which replicate Step 1 should process) and
`step2_training/training_config.yaml` (choices for Step 2). You never need to edit the Python code.

> **Stuck or unsure what a command does? Ask Claude.** See [Getting help from Claude](#getting-help-from-claude).

---

## Words you will see

| Word | Meaning |
|---|---|
| **Cluster** | A group of powerful shared computers. You do not run big jobs on your own laptop; you send them to the cluster. |
| **Login node** | The computer you land on when you log in. Fine for typing commands and editing files, **not** for heavy calculations. |
| **SLURM** | The program that decides which job runs where and when. You give it jobs; it queues them and runs them. |
| **Job** | One piece of work sent to SLURM (e.g. "process the DMSO compound"). |
| **Scratch** (`/scratch/$USER`) | Your big working disk on the cluster. Space is limited and old files may be deleted by the administrators. |
| **Conda / environment** | A tool that installs the exact software this project needs, in its own box, so nothing clashes with other software. |
| **Replicate** (`rep1` … `rep6`) | One repeat of the whole experiment. |
| **DMSO** | The control (untreated) cells. Their brightness is used as the reference for scaling every compound. |
| **Well** | One spot on the microscope plate (e.g. `B2`). |
| **MoA** | Mechanism of action: how a compound kills the parasite. This is what the network learns to predict. |
| `$USER` | Shorthand for your cluster username. The computer fills it in for you. |

---

## One-time setup

Do this once, the first time. Lines in grey boxes are commands: copy them one at a time, paste them into the
cluster terminal, and press Enter.

### A. Log in to the cluster

```bash
ssh YOUR_USERNAME@CLUSTER_ADDRESS
```
(Ask your supervisor for the cluster address. You will be asked for your password.)

### B. Get the project files

```bash
cd ~
git clone REPOSITORY_URL Malaria_Image_Processing
cd Malaria_Image_Processing
ls
```
You should see `README.md`, `config.sh`, `step1_preprocessing`, `step2_training` and more.
(If you were given the folder as a zip file instead, upload it with `scp` or your cluster's file-transfer tool, unzip it, and `cd` into it.)

### C. Make conda available

The cluster already has conda installed. You just have to "load" it:

```bash
module load python/miniconda3-py3.12
conda --version
```
If this prints a version number, you are done with this part. (You must run the `module load` line again every time you log in. The job scripts do it for you automatically.)
If you get "module: command not found" or "could not find python/miniconda3…", ask the cluster helpdesk or ask Claude.

### D. Fill in `config.sh`

Open the settings file in the simple text editor `nano`:

```bash
nano config.sh
```
Change at least `EMAIL` to your own address. (Use the arrow keys to move. Save with **Ctrl+O** then **Enter**, leave with **Ctrl+X**.)
Everything else is already set sensibly, and the file explains each line.

### E. Install the two conda environments (takes 10–30 minutes each)

NB: Start an interactive session and install environments from there instead of the head node:
`srun --account=h3d --partition=ada --time=02:00:00 --pty bash`

```bash
source config.sh
mkdir -p "$ENV_DIR"
conda env create -p "$PREPROCESS_ENV" -f environment_preprocessing.yaml
conda env create -p "$TRAINING_ENV"   -f environment_training.yaml
```
Answer `y` if it asks you to proceed. Then check Step 1's environment works:

```bash
conda run -p "$PREPROCESS_ENV" python -c "from aicspylibczi import CziFile; print('Step 1 environment OK')"
```


---

# STEP 1 – Preprocessing

Do this **for every replicate**, and **one compound (or a few) at a time**.

### Why the order matters (DMSO first!)
The DMSO control cells define what "normal brightness" is for this replicate. Every other compound is
scaled using the DMSO numbers, so **DMSO must be finished before any other compound is started**. The
scripts check this for you and refuse to start other compounds too early.

### Why one compound at a time?
The raw microscope files are enormous and scratch space is limited. So: start a few compounds, wait for
them to finish, then start the next few. Each job deletes its temporary copy of the raw files when it
finishes (your originals on the shared drive are never touched).

### 1. Tell the project which replicate to process

```bash
cd ~/Malaria_Image_Processing
nano config.sh
```
In **section 3** set:
- `REPLICATE` – e.g. `"rep6"`
- `CONCENTRATION` – e.g. `"10xIC50"`
- `RAW_DATA_DIR` – the folder on the shared drive that contains one sub-folder per compound

### 2. See which compounds there are

```bash
cd step1_preprocessing
./submit_compound.sh --list
```

### 3. Process DMSO first

```bash
./submit_compound.sh DMSO
```
This sends the job to SLURM and returns straight away.

### 4. Watch it

```bash
squeue -u $USER
```
Your job is listed while it is waiting (`PD`) or running (`R`). When it disappears from the list, it has finished
(you also get an email if you set one). Check that it worked by looking at the end of its log file:

```bash
ls -t /scratch/$USER/malaria_moa/logs | head -3
tail -n 20 /scratch/$USER/malaria_moa/logs/NAME_OF_THE_NEWEST_LOG_FILE
```
The last line should say **`Finished DMSO`**. If you see `ERROR`, see [Troubleshooting](#troubleshooting).

**Please look at the focus pictures** once: `/scratch/$USER/malaria_moa/metrics/<concentration>/<replicate>/<well>_laplacian_montage.png`
shows cells ordered from blurry to sharp. They show whether the focus cut-off keeps good cells and drops out-of-focus ones.
(Copy a picture to your laptop with the `scp` command shown in Step 2, or ask Claude how.)

### 5. Process the other compounds, a few at a time

```bash
./submit_compound.sh MMV048 O3 AZD0156
```
(Use the real compound names from `--list`. Names are case-sensitive and must not contain spaces.)
Wait for them to finish (`squeue -u $USER`), check the space you are using, then start the next few:

```bash
du -sh /scratch/$USER/malaria_moa/*
```
Keep going until every compound is done. Then repeat from "1." for the next replicate.

### What Step 1 creates

```
/scratch/<you>/malaria_moa/
├── images/<concentration>/<replicate>/<compound>/    ← the cell images (.png). Step 2 reads these.
├── metrics/<concentration>/<replicate>/              ← DMSO brightness numbers + focus pictures
├── logs/                                             ← one log file per job
└── raw_copy/ …                                       ← temporary; emptied automatically
```
Each cell is saved as one `.png` per channel and z-slice, named like
`well_B2_tile_7_img_3_channel_0_z1.png`.

### If a job fails
Read the end of its log file, fix the cause, and simply **run the same `submit_compound.sh` command again** –
it is safe to repeat (files are overwritten). A failed job leaves its temporary raw copy behind; the next run replaces it.
To force the DMSO brightness numbers to be recalculated, delete their folder first:
`rm -r /scratch/$USER/malaria_moa/metrics/<concentration>/<replicate>`

---

# STEP 2 – Model training

Do this when Step 1 has finished for the replicate(s) you want to use. Training runs on a **GPU** node, and
as many times as you like (for example with different replicates or wells).

### Two kinds of run

| Run | In plain words | Why |
|---|---|---|
| `replicate_split` | Take all images from the chosen replicate(s), balance the MoA groups, and split them randomly into training / validation / test. | Quick check that the network can learn the MoAs at all. |
| `well_split` | Hold out one well of every compound as the test data and train on the rest. | Tougher check: does it work on wells it has never seen? |

(They were the notebooks `cross_validation_moa_labels` and `cross_validation_well_split`.)

### 1. One-time: tell the project about the GPU nodes
In `config.sh`, section 4, set `SLURM_GPU_PARTITION` (the name of the GPU partition) and, if needed,
`SLURM_GPU_OPTION` (how this cluster requests one GPU). Ask the cluster helpdesk if you do not know them.

### 2. Choose what to train on
Open `step2_training/training_config.yaml`. It is full of explanations. The things you will change most often:
- `train_replicates` / `replicate` – which replicate number(s) to use (`5` means the folder `rep5`)
- `moa_labels` – which compounds to include and which MoA number each belongs to
- `z_slices`, `channels` – which z-slices and channels the network sees
- `heldout_well_index` – (well split) which well of each compound is held out

### 3. Start the run

```bash
cd ~/Malaria_Image_Processing/step2_training
./submit_training.sh well_split        # or:  ./submit_training.sh replicate_split
squeue -u $USER
```
Watch the log with `tail -f /scratch/$USER/malaria_moa/logs/<newest train_… file>` (press Ctrl+C to stop watching;
the job keeps running).

### 4. Look at the results
Each run makes its own folder, so nothing is ever overwritten:
`/scratch/$USER/malaria_moa/results/<run type>_<date>_<time>_job<number>/`

| File | What it is |
|---|---|
| `test_metrics.txt` | The headline number: accuracy on the test images |
| `confusion_matrix.png` | True MoA (rows) vs predicted MoA (columns). A strong diagonal is good. |
| `confusion_matrix_by_compound.png` | The same, but with one row per compound |
| `training_curves.png` / `history.csv` | How accuracy and loss changed during training |
| `umap.png` | A map of how the network groups the test images |
| `test_predictions.csv` | The prediction for every test image |
| `model.keras` | The trained network, for reuse |
| `settings_used.yaml` | Exactly which settings this run used (so you can reproduce it) |

To copy a results folder to your own computer, run this **on your laptop** (not on the cluster):

```bash
scp -r YOUR_USERNAME@CLUSTER_ADDRESS:/scratch/YOUR_USERNAME/malaria_moa/results/RUN_FOLDER_NAME .
```

---

## Getting help from Claude

Claude (the AI assistant) is very good at explaining commands, reading error messages and adapting
these instructions to your situation. You do not need to be a programmer to use it.

**How to use it:** open Claude, attach `README.md` and `CLAUDE.md` from this folder (CLAUDE.md gives Claude the
background on how the project is built), then ask your question. If you use Claude Code on the cluster or on your
laptop inside this folder, it reads `CLAUDE.md` by itself.

**Things you can ask**
- "I'm new to the command line. Explain what each command in Step 1 does, one at a time."
- "My job failed. This is the end of the log file: *(paste the last 30–40 lines)*. What went wrong and what do I do?"
- "What does `squeue` show me, and how do I know if my job is stuck?"
- "I want to add a new compound called XYZ to the well-split training. What do I change?"
- "What does the confusion matrix from my training run tell me?"

**Running on a laptop instead of the cluster** – possible, with Claude's help. Tell it your operating system
(Windows / Mac / Linux) and whether the laptop has an NVIDIA GPU, then ask, for example:
- "Convert the Step 2 instructions so I can train on my laptop instead of the cluster."
- "Help me install the training environment on my Windows laptop."
- "Rewrite `preprocess_job.sh` as a plain script I can run on my own computer for a small number of .czi files."

Step 2 runs on a laptop with one command (`python train_moa.py --split well_split --config training_config.yaml --images-dir … --results-dir …`),
as long as the training environment is installed. Step 1 on a laptop is harder because the raw `.czi` files are very
large and slow to process, so expect to need help.

**Tips:** paste the exact error text rather than describing it; say which command you ran and in which folder;
**never paste passwords** into any chat.

---

## Troubleshooting

| What you see | What it probably means / what to do |
|---|---|
| `module: command not found` | You are not on the cluster's login node, or modules are not set up. Ask the helpdesk. |
| `ERROR: the conda environment is not installed yet` | Do "One-time setup", part E. |
| `NOT submitted: DMSO has not finished yet` | Run `./submit_compound.sh DMSO` and wait until it has finished (`squeue -u $USER` shows nothing for it, and its log ends with `Finished DMSO`). |
| `NOT submitted: no folder called '…'` | Wrong compound name. Use `./submit_compound.sh --list` and copy the name exactly. |
| `ERROR: RAW_DATA_DIR does not exist` | The path in `config.sh` is wrong (or the shared drive is not mounted). Check it with `ls` and correct `config.sh`. |
| Job disappears at once and the log says `ERROR: no .czi files found` | That compound's folder contains no `.czi` files. Check the folder on the shared drive. |
| `No space left on device` / `Disk quota exceeded` | Scratch is full. Do fewer compounds at a time and check `du -sh /scratch/$USER/malaria_moa/*`. Do **not** delete `metrics` or `images` of work you still need. |
| Log says `DUE TO TIME LIMIT` | The job needed longer than `TIME_PREPROCESS` / `TIME_TRAIN` in `config.sh`. Raise it (if the cluster allows) and run the same command again. |
| `ERROR: set SLURM_GPU_PARTITION …` | Fill in section 4 of `config.sh` (GPU settings). |
| Training log says `GPUs visible to TensorFlow: []` | The job did not get a GPU, or TensorFlow cannot see it. It will still run, but very slowly. Check `SLURM_GPU_PARTITION` and `SLURM_GPU_OPTION`, and ask Claude or the helpdesk. |
| `No images found for compound 'X'` (Step 2) | Step 1 has not been run for that compound / replicate, or the replicate number in `training_config.yaml` does not match. |
| Old files disappeared from scratch | Many clusters delete old scratch files automatically. Ask the helpdesk about the policy, and copy anything precious (results, `metrics`) to safe storage. |

---

## What is in this folder

```
Malaria_Image_Processing/
├── README.md                          this guide
├── CLAUDE.md                          background for Claude (give it to Claude when asking for help)
├── config.sh                          ★ cluster settings + which replicate Step 1 processes
├── environment_preprocessing.yaml     software list for Step 1
├── environment_training.yaml          software list for Step 2
├── step1_preprocessing/
│   ├── submit_compound.sh             ★ the command you run for each compound
│   ├── preprocess_job.sh              the job SLURM runs (you never run it yourself)
│   ├── preprocessing_dmso_metrics_images.py   measures DMSO brightness
│   ├── preprocessing_dmso_scaling.py          crops, scales and saves the cell images
│   └── czi_helpers.py                 cell-finding code shared by both scripts
└── step2_training/
    ├── submit_training.sh             ★ the command you run to train
    ├── training_job.sh                the job SLURM runs (you never run it yourself)
    ├── training_config.yaml           ★ choices for training
    └── train_moa.py                   the training program
```
★ = the files you actually use.

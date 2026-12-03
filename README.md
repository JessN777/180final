# labsplat

For the playable browser prototype, extracted Gaussian assets, and launch instructions, see [PropHunt](prophunt/).

`labsplat` turns recordings of a space into Gaussian splats that you can explore in a 3D viewer. One base walkthrough produces the base splat and defines the shared coordinate frame. Each short clip produces its own splat, placed into that frame using the scene it shares with the base. Load the base and aligned clip splats together to see them in their recorded positions. This tutorial uses RGB-D recordings with depth aligned to colour; additional input formats are described below.

## Command summary

```text
labsplat base   <walkthrough.zip>             # metric COLMAP map and training dataset
labsplat train  base                          # train and export the base splat
labsplat qc     <base_train_run>              # check base rendering and depth
labsplat clips  <clip1.zip> <clip2.zip> ...     # register clips with camera movement
labsplat place  --db-run <clips_run> <clip>    # place a low-parallax clip using depth
labsplat train  clip <clip> [<clip> ...]       # train a separate splat for each clip
labsplat qc     <base_train_run> <clip_run>    # check splats and prepare delivery
labsplat upload <qc_run>                      # copy delivery to a configured remote
labsplat status [run]                         # inspect a run's progress
```

## Table of contents

- [Requirements](#requirements)
- [Install](#install)
- [Input format](#input-format)
- [Recording tips](#recording-tips)
- [Quick start](#quick-start)
- [Monitoring and resuming](#monitoring-and-resuming)
- [Outputs and viewing](#outputs-and-viewing)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Other supported inputs](#other-supported-inputs)
- [Cameras with unknown intrinsics](#cameras-with-unknown-intrinsics)
- [Real-world scale](#real-world-scale)
- [Placing clips without depth](#placing-clips-without-depth)
- [What each stage does](#what-each-stage-does)
- [QC numbers](#qc-numbers)
- [Platforms](#platforms)
- [Operational notes](#operational-notes)
- [Layout](#layout)
- [Tests](#tests)
- [Glossary](#glossary)

## Requirements

| Component | What you need |
|---|---|
| OS | Linux, or WSL2 with a Linux distribution and NVIDIA GPU access. Run the commands below in a Linux Bash shell. |
| GPU | NVIDIA GPU with at least 10 GB VRAM and a driver compatible with the selected CUDA stack. The default training scheduler waits for more than 9 GiB of free VRAM. |
| RAM | 32 GB minimum for the complete pipeline. Plan for 64 GB or more for walkthroughs over 5,000 frames. The scheduler requires more than 20 GiB of available system RAM before starting training. |
| CPU | A 64-bit CPU. Eight or more cores are a practical starting point for SfM, with more cores useful for larger recordings. The installation examples target Linux x86-64. |
| Disk | Budget roughly 20 GB of working space per 5,000–6,000-frame walkthrough. The COLMAP `database.db` is usually the largest reconstruction file. Allow additional space for original archives, extracted frames, environments, training checkpoints, and each exported splat. An SSD helps. |
| Camera/data | RGB-D recordings with depth aligned to the colour image grid. Use matching intrinsics and colour resolution for the base and clips. |
| Python | Python 3.10 for the reference training environment below. |

Check GPU visibility, available memory, and free disk space before starting.

```bash
nvidia-smi
free -h
df -h .
```

The following times are planning estimates for a 5,000–6,000-frame base walkthrough. Resolution, overlap, scene texture, CPU/GPU, and storage can move them substantially. The `secs=` entries in `STATUS` give the actual times on your machine.

| Step | Rough planning time |
|---|---|
| Feature extraction | About 10–60 minutes with CUDA, or 1–3 hours on CPU. |
| Matching | About 20–120 minutes with CUDA. Budget 2–5 hours for CPU matching at approximately 1.6–2.7 seconds per image. |
| Global mapping and bundle adjustment | About 30 minutes to several hours. Large or weakly connected scenes can take longer. |
| Training | About 30–120 minutes per dataset for the default 30,000 iterations on a suitable GPU. |

A CUDA-enabled COLMAP build is much faster for feature extraction and matching. A CPU build can still prepare the reconstruction, while splat training and rendering use the NVIDIA GPU.

## Install

1. **Create the Python environment and install the project.** Install [Miniforge](https://github.com/conda-forge/miniforge#install) first if `conda` is unavailable. On Ubuntu/WSL2, install the basic system tools, then clone this repository.

   ```bash
   sudo apt-get update
   sudo apt-get install -y git curl build-essential libgl1 libglib2.0-0 ffmpeg
   ffmpeg -version
   ffprobe -version
   mkdir -p "$HOME/src"
   git clone https://github.com/JessN777/180final.git "$HOME/src/splat"
   cd "$HOME/src/splat"

   conda create -n labsplat python=3.10 pip -y
   conda activate labsplat
   python -m pip install --upgrade pip 'setuptools<70' wheel ninja
   conda install -y -c nvidia/label/cuda-11.8.0 cuda-toolkit
   python -m pip install torch==2.1.2 torchvision==0.16.2 \
     --index-url https://download.pytorch.org/whl/cu118
   python -m pip install --no-build-isolation \
     'numpy==1.26.4' 'opencv-python==4.10.0.84' \
     'nerfstudio==1.1.5' 'gsplat==1.4.0' plyfile open3d -e '.[test,portable]'

   python -m pip check
   python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
   labsplat --help
   ns-train --help
   ns-export --help
   ```

   This keeps the project's reference PyTorch/CUDA/nerfstudio versions together. The NumPy and OpenCV pins keep the older training stack on a compatible array ABI. Install the NVIDIA driver on the host, and verify `nvidia-smi` inside WSL2 if applicable. The CUDA toolkit supplies `nvcc` for building extensions. [PyTorch versions](https://pytorch.org/get-started/previous-versions/#v212), [nerfstudio installation](https://docs.nerf.studio/quickstart/installation.html).

2. **Install the two COLMAP versions into separate environments.** Version 3.8 handles features, matching, triangulation, and incremental clip mapping. Version 4.2 or newer supplies `global_mapper` for the base. The commands pin 4.2.0 and use separate prefixes so both binaries stay available.

   ```bash
   conda create -y -c conda-forge \
     -p "$HOME/.local/share/labsplat/colmap-3.8" 'colmap=3.8'
   conda create -y -c conda-forge \
     -p "$HOME/.local/share/labsplat/colmap-4.2" 'colmap=4.2.0'

   "$HOME/.local/share/labsplat/colmap-3.8/bin/colmap" -h
   "$HOME/.local/share/labsplat/colmap-3.8/bin/colmap" feature_extractor -h
   "$HOME/.local/share/labsplat/colmap-4.2/bin/colmap" -h
   "$HOME/.local/share/labsplat/colmap-4.2/bin/colmap" global_mapper -h
   ```

   Check each version banner and confirm that `global_mapper` lists its options. Conda selects a build compatible with the detected machine. Check the help banner for CUDA support. The package catalog includes `gpu*` builds for 3.8 and `cuda*` builds for 4.2.0, plus `cpu*` alternatives. Select a CUDA build compatible with the host driver, or follow the version-specific source-build instructions for GPU acceleration. [Conda package builds](https://anaconda.org/conda-forge/colmap/files), [COLMAP 3.8 build instructions](https://colmap.github.io/legacy/3.8/install.html), [COLMAP build instructions](https://colmap.github.io/install.html).

3. **Download the 32K vocabulary tree.** The filename is `vocab_tree_flickr100K_words32K.bin`. Use the same file path in `colmap.vocab_tree`.

   ```bash
   mkdir -p "$HOME/models"
   curl --fail --location \
     https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_flickr100K_words32K.bin \
     --output "$HOME/models/vocab_tree_flickr100K_words32K.bin"
   test -s "$HOME/models/vocab_tree_flickr100K_words32K.bin"
   ```

   This is the 32K tree linked by the COLMAP author. [Vocabulary trees](https://demuc.de/colmap/#vocabulary-trees).

4. **Configure optional uploads.** Install rclone and create a remote named `gdrive`, or use a remote name you already have. For Google Drive, configure your own OAuth client ID and secret following the rclone guide. Complete authentication, then check that you can list the destination.

   ```bash
   sudo apt-get install -y rclone
   rclone version
   rclone config
   rclone lsd gdrive:
   ```

   Set `upload.remote` to a destination such as `gdrive:scene_delivery`. The local splats and QC delivery folder are available before uploading. [Drive setup and client IDs](https://rclone.org/drive/#making-your-own-client-id).

5. **Copy and edit the configuration.** Work from the repository root. Replace the paths with absolute paths on your machine, using the [Configuration](#configuration) table below.

   ```bash
   cp config.example.yaml config.yaml
   nano config.yaml
   export LABSPLAT_CONFIG="$(pwd)/config.yaml"
   alias labsplat='labsplat -c "$LABSPLAT_CONFIG"'
   ```

   Set `colmap.bin` and `colmap.global_bin` to the full binary paths checked in step 2. Set `colmap.vocab_tree` to the file downloaded in step 3. YAML paths for these executables must contain the expanded absolute path, such as `/home/USER/.local/share/labsplat/colmap-3.8/bin/colmap`. The shell command `echo "$HOME"` shows your home directory. Add the export and alias to your Bash startup file if you want them in new terminals, and activate the `labsplat` environment in each new shell.

6. **Run the CPU test suite.** Run this inside Linux or WSL2 from the repository root. The tests use synthetic data and fake external executables.

   ```bash
   python -m pytest -q
   ```

   The suite covers the pipeline, input adapters, and platform fallbacks. Several end-to-end fixtures use POSIX shell scripts, so use Linux/WSL2 for the full suite. The video fixtures need `ffmpeg` and `ffprobe` on `PATH`, installed together in step 1. The suite runs without a GPU, COLMAP, nerfstudio, or camera SDK. See [Tests](#tests) for coverage.

## Input format

A recording contains numbered colour JPEGs, aligned 16-bit depth PNGs, and calibration metadata.

```text
walkthrough_YYYYMMDD_HHMMSS/
├── color/
│   ├── 000000.jpg
│   └── 000001.jpg
├── depth/
│   ├── 000000.png
│   └── 000001.png
└── intrinsics.json
```

Numbers identify corresponding frames. Depth must use the colour image's pixel grid and represent camera-axis depth. A depth value of zero means an invalid reading. Use the real calibration values and image dimensions for your recording. This minimal example illustrates the JSON structure.

```json
{
  "width": 640,
  "height": 480,
  "intrinsics_color": {
    "fx": 600.0,
    "fy": 600.0,
    "cx": 319.5,
    "cy": 239.5
  },
  "depth_units": "millimeters, uint16, 0 = no reading"
}
```

For this native format, the loader uses `intrinsics_color.fx`, `fy`, `cx`, and `cy`. Optional `width` and `height` set the image size. When either is absent, it probes the first colour JPEG, with 1280 × 720 as a fallback if none can be probed. Supply both dimensions explicitly to avoid relying on that fallback.

Optional `depth_units` sets the conversion to metres. The loader reads the leading unit word from descriptive text, so `millimeters, uint16, 0 = no reading` means 0.001 metres per depth unit. Recognized words include `mm`/millimetres, `cm`/centimetres, and `m`/metres. A positive number below 1 is metres per unit, while a number of 1 or more is interpreted as units per metre. Numeric strings work too. Missing units default to millimetres. Set `depth.units` in the config to `mm`, `cm`, `m`, or a numeric conversion to override the file. Unknown units produce an error.

Optional recorder fields such as `frames`, `seconds`, `timestamps`, and `sharpness` may be present in `intrinsics.json`. The native loader determines frame count from image files and does not use those extra fields to synchronize frames. Other files, including previews, are ignored for a native recording. By default, colour frame `i` is paired with depth frame `i + offset`, using the selected depth offset.

Adapter-written recordings may additionally use `cameras` and `frame_camera` for camera models and per-frame camera selection, `ordered` for matcher choice, `depth_paired` to distinguish index pairing from aligned or timestamp-paired depth, and a `source` record for conversion metadata. `poses.json` can provide device poses for scale recovery. Converted depth is stored in millimetres; `depth.units` overrides the original input conversion rather than rescaling this normalized cache. See [Other supported inputs](#other-supported-inputs) for these formats.

Archives can contain one recording or several nested recording folders. The folder names below are placeholders. Replace them with the names actually in your archive.

| Input | How it is resolved |
|---|---|
| `/path/to/walkthrough_YYYYMMDD_HHMMSS` | Use that recording folder. |
| `/path/to/day1.zip` | For `clips`, use every recording in the archive, excluding the configured base. For `base`, the archive must contain exactly one recording. |
| `/path/to/day1.zip::walkthrough_YYYYMMDD_HHMMSS` | Select the recording with that exact folder name. |
| `/path/to/day1.zip::HHMMSS` | Select the recording with that unique suffix. An ambiguous suffix produces an error listing the choices. |
| `walkthrough_YYYYMMDD_HHMMSS` | Find a recording already extracted into this workspace by its exact name. |

Each archive is extracted once into `<workspace>/recordings/<archive-stem>/`, marked by `.extracted`. Give different archives distinct filenames so their extraction directories are distinct. To process a replacement archive, give it a new name or use a new workspace. The original archive and recording folders remain unmodified.

## Recording tips

Film the base walkthrough slowly, with substantial overlap between consecutive views. Cover the scene from several positions, include floor and wall detail, and return to the starting area to close the loop. Pause or slow down during turns so feature points remain sharp.

For a short clip, walk a 1–2 metre arc for at least 10 seconds. Include surroundings that the base walkthrough also saw so the system can connect the clip to the shared frame. Translational movement gives SfM a stronger depth signal. A clip captured by turning in place has low parallax and may need the depth-placement stage.

Use the same camera settings, colour resolution, and compatible intrinsics for the base and clips. Avoid motion blur, moving people, reflections, and close-ups that fill the frame with a flat or featureless surface. Keep enough static background visible throughout each clip.

## Quick start

Finish installation and edit `config.yaml` first. The base recording comes from `base_recording`. This example uses a second archive containing clips named `clip_arc` and `clip_pan`. Change the following three values to your archive path and recording names. Keep using the same shell, configuration, workspace, and trained base throughout the tutorial.

```bash
CLIP_ARCHIVE="$HOME/recordings/day2.zip"
CLIP_ARC='clip_arc'
CLIP_PAN='clip_pan'
```

Define this small shell helper once. It asks the project's own run resolver for the newest run with the required completion marker. The commands below then keep the resolved paths in variables for later steps.

```bash
latest_run() {
  python - "$LABSPLAT_CONFIG" "$1" "$2" <<'PY'
import sys
from labsplat.config import load_config
from labsplat.runtime import resolve_run
cfg = load_config(sys.argv[1])
print(resolve_run(cfg.runs_dir, sys.argv[2], "latest", sys.argv[3]))
PY
}
```

The tutorial uses `--foreground` so each command finishes before the next step. Proceed after a successful exit and the checks below. Each run also prints its full path for use in later commands.

### 1. Build the base reconstruction

```bash
labsplat base --foreground
BASE_RUN="$(latest_run base finished)"
python -m json.tool "$BASE_RUN/base_stats.json"
python -m json.tool "$BASE_RUN/.done/select_largest"
```

Budget several hours for a 5,000–6,000-frame walkthrough. In `base_stats.json`, inspect `registered_after_clean`, `points_after_clean`, `clean.dropped_images`, `scale.rel_mad`, `scale.offset`, and `post_check.scale`. For this RGB-D tutorial, check that `metric` is `true` and `scale.method` is `depth`; aim for `scale.rel_mad < 0.03` and `post_check.scale` close to 1.00. Other scale methods may omit the depth-only fields. Compare registered images with the `colour_frames` count in `.done/select_largest`. A small registered fraction or many dropped images deserves inspection before training.

### 2. Train and export the base splat

```bash
labsplat train base --foreground "$BASE_RUN"
BASE_TRAIN="$(latest_run train_base exported)"
ls -lh "$BASE_TRAIN/splat.ply" "$BASE_TRAIN/dataparser_transforms.json"
python -m json.tool "$BASE_TRAIN/dataparser_transforms.json"
```

Budget about 30–120 minutes for 30,000 iterations. The `exported` marker means training and export finished. Check that `splat.ply` has content and that `dataparser_transforms.json` contains a finite transform and a positive `scale`. This file defines the shared splat frame. Keep this base training run available for all clip placement and training.

### 3. Check the base quality

```bash
labsplat qc --foreground "$BASE_TRAIN"
BASE_QC="$(latest_run qc readme)"
python -m json.tool "$BASE_QC/base_eval.json"
```

Allow minutes to over an hour depending on the frame count and GPU. Inspect `base_eval_contact.jpg` and the held-out numbers in `base_eval.json`. Useful initial targets are `psnr_mean > 25`, `depth_median_abs_m < 0.05`, and `depth_frac_within_5cm > 0.6`. Also inspect the base's `qc.json` under the QC run and look for `render_depth_scale` near 1.00. Blur, coverage gaps, and moving objects can lower visual quality even when a stage completes.

### 4. Register the short clips

```bash
labsplat clips --foreground \
  "${CLIP_ARCHIVE}::${CLIP_ARC}" "${CLIP_ARCHIVE}::${CLIP_PAN}"
CLIPS_RUN="$(latest_run clips finished)"
python -m json.tool "$CLIPS_RUN/clips_report.json"
python -m json.tool "$CLIPS_RUN/sim3.json"
```

Allow roughly 10–60 minutes for short clips and the sampled base keyframes, with matching slower on CPU. For each clip, inspect `registered`, `frames`, `status`, and `depth_check.scale` in `clips_report.json`. The default depth gate accepts 0.97–1.03 and labels accepted clips `aligned`. Inspect `sim3.json` for keyframe-centre residuals and rotation errors, with medians below roughly 5 cm and 1 degree as useful checks. The report lists reasons for failed clips and the status log prints a suggested `place` command.

### 5. Place clips that need the depth fallback

The example below assumes `clip_pan` needs depth placement. Skip this step if both clips are already aligned. Pass both names if both need this fallback. `place` takes the recording names from the earlier clips run.

```bash
labsplat place --foreground --db-run "$CLIPS_RUN" "$CLIP_PAN"
PLACE_RUN="$(latest_run place finished)"
python -m json.tool "$PLACE_RUN/place_report.json"
```

Budget roughly 5–30 minutes for short clips, with more time for large pose graphs. Under `clips.<clip-name>` in `place_report.json`, an accepted placement needs at least 5 anchored frames, median anchor error below 0.05 metres, and at least 50% of anchors within 0.05 metres. Inspect `render_check/<clip-name>.jpg` alongside those numbers. `roughly_aligned` and `standalone_not_aligned` results need the review described under [Outputs and viewing](#outputs-and-viewing).

### 6. Train one splat per clip

```bash
labsplat train clip --foreground "$CLIP_ARC"
ARC_TRAIN="$(latest_run "train_clip_$CLIP_ARC" exported)"
labsplat train clip --foreground "$CLIP_PAN"
PAN_TRAIN="$(latest_run "train_clip_$CLIP_PAN" exported)"
```

Allow about 30–120 minutes per clip at 30,000 iterations. Use a separate foreground command for each clip as shown. The CLI resolves each name through the newest registry entry with a dataset. Check `splat.ply` and `dataparser_transforms.json` in each training run. For clips, the dataparser transform must be identity and its scale must be 1.0, both within `1e-6`. The exporter checks these values. Review alignment status before treating a clip as part of the base scene.

### 7. Check and package the completed splats

```bash
labsplat qc --foreground "$BASE_TRAIN" "$ARC_TRAIN" "$PAN_TRAIN"
FINAL_QC="$(latest_run qc readme)"
python -m json.tool "$FINAL_QC/qc_summary.json"
```

Budget minutes to over an hour depending on total frames. Open `deliver/README.md` and each `contact.jpg`. In each `qc.json`, check `render_depth_scale` near 1.00, median depth error below 0.05 metres, and the alignment metadata. The base's held-out `base_eval.json` is useful for generalization, while a clip's reported PSNR covers its own frames. The `category` values in `qc_summary.json` determine the delivery subfolders.

### 8. Upload the delivery folder

```bash
labsplat upload --foreground "$FINAL_QC"
```

This optional step takes as long as the data size and upload connection require. The upload run records the source and destination in `upload.json`. A successful `.done/check` marker contains `verified: true` after `rclone check` completes. Inspect the uploaded delivery README and files at the configured remote.

## Monitoring and resuming

Stages launched without `--foreground` detach and print a run directory. Keep that path, then inspect progress from another shell using the same environment and config.

```bash
labsplat status
labsplat status "$BASE_RUN" -n 50
tail -f "$BASE_RUN/STATUS"
```

`STATUS` contains start, done, skip, fail, and GPU-waiting events. Command output is in the run's `logs/` directory. Detached launches also write `detached.log` and `PID`. Add `--foreground` to a stage to keep its output in the current terminal.

To continue an interrupted run, pass its directory with `--resume` and repeat the stage's input arguments and configuration. Completed steps with `.done/` markers are skipped. A training resume retries unfinished steps and reuses completed markers. The wrapper reruns an incomplete `ns-train` step, so marker-based resuming does not promise restoration of optimizer state from a training checkpoint.

```bash
labsplat base --foreground --resume "$BASE_RUN"
labsplat clips --foreground --resume "$CLIPS_RUN" \
  "${CLIP_ARCHIVE}::${CLIP_ARC}" "${CLIP_ARCHIVE}::${CLIP_PAN}"
```

Use a fresh run to change settings for steps that already completed. The input recordings and archives are never modified. Earlier runs are kept, while `--resume` explicitly continues work inside the selected run directory.

```bash
labsplat wait colmap mapper --poll 30
scripts/wait_for_argv.sh colmap mapper
```

These wait for an exact process-argument prefix. Match the executable's basename as it appears on your machine. Waiting for a process to exit tells you when it finished; inspect its run's status and outputs to determine whether it succeeded.

## Outputs and viewing

| Output | Where to find it |
|---|---|
| Base metric reconstruction | `<workspace>/runs/base_<stamp>/sparse/metric/` |
| Base training dataset | `<workspace>/runs/base_<stamp>/ns_data/` |
| Base splat | `<workspace>/runs/train_base_<stamp>/splat.ply` |
| Clip splat | `<workspace>/runs/train_clip_<clip>_<stamp>/splat.ply` |
| Raw exporter copy | `<training-run>/export/splat.ply` |
| Shared-frame definition | `<base-training-run>/dataparser_transforms.json` |
| Latest clip placement information | `<workspace>/registry/<clip>__<run>.json` |
| QC package | `<workspace>/runs/qc_<stamp>/deliver/` |

Open a viewer such as [SuperSplat](https://superspl.at/editor). Choose **File → Import**, select the base `splat.ply`, and import the aligned clip PLYs into the same scene. You can also drag in several files together. Keep their object transforms at the imported values and toggle the clip objects to inspect alignment. Preserve those shared coordinates when exporting a combined scene. [SuperSplat import guide](https://developer.playcanvas.com/user-manual/supersplat/editor/import-export/).

| Delivery category | What it means for viewing |
|---|---|
| `aligned` | Placement passed the alignment checks. Load the clip with the base and inspect their overlap. |
| `roughly_aligned` | There are connections to the base, but the placement missed one or more acceptance thresholds. Inspect the rendered comparison and visible seams before using it as an aligned asset. |
| `standalone_not_aligned` | The clip has its own reconstruction but no anchors tying it to the base. View it as a separate scene. Depth-based standalone results are metric; results without a scale source use arbitrary units. |

An `aligned` label describes geometry checks. Inspect image sharpness, coverage, lighting differences, and render quality as well. The QC delivery folder includes the PLY, metrics, contact sheet, and category for each exported splat.

## Configuration

All settings are documented in `config.example.yaml`. Set the following paths and destinations for your machine. Use absolute paths for executables and recordings. A relative `workspace` is resolved relative to the config file.

| Key | What to set |
|---|---|
| `workspace` | A writable workspace with enough free disk, such as `/home/USER/labsplat_ws`. |
| `base_recording` | The base folder, a single-recording zip, or a selected archive member such as `/home/USER/recordings/day1.zip::walkthrough_YYYYMMDD_HHMMSS`. |
| `colmap.bin` | The full COLMAP 3.8 executable path, for example `/home/USER/.local/share/labsplat/colmap-3.8/bin/colmap`. |
| `colmap.global_bin` | The full COLMAP 4.2-or-newer executable path, for example `/home/USER/.local/share/labsplat/colmap-4.2/bin/colmap`. |
| `colmap.vocab_tree` | The full path to `vocab_tree_flickr100K_words32K.bin`. |
| `upload.remote` | The rclone destination, such as `gdrive:scene_delivery`, if using uploads. |

Global options such as `--set` go before the stage name. Repeat `--set` to override multiple values for a run. Values are parsed as YAML and unknown keys produce an error.

```bash
labsplat --set 'depth.units=mm' base --foreground
labsplat --set 'colmap.num_threads=8' \
  --set 'depth.offset_margin=0.10' clips --foreground "$CLIP_ARCHIVE"
```

`depth.offset_margin` keeps depth offset zero unless another offset improves relative MAD by more than the configured fraction. `place.offset_margin` applies the corresponding preference to PnP inlier counts. Both default to `0.10`, so small noisy differences preserve offset zero.

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `depth_units` error, or depths are off by a large factor | Unrecognized metadata text or an incorrect unit conversion. | Check a known distance against the raw depth values. Use `depth.units: mm`, `cm`, `m`, or the correct numeric conversion. Re-run affected stages in fresh run directories. |
| Few images registered | Blur, insufficient overlap or translation, changing intrinsics, moving subjects, or weak texture. | Compare `registered_after_clean` with the input count, inspect source frames and matching logs, and record a slower overlapping walkthrough. Confirm the calibration and vocabulary-tree path. Try depth placement for a short low-parallax clip. |
| High `scale.rel_mad` | Depth/colour misregistration, wrong units, moving objects, or an unreliable temporal offset or reconstruction. | Inspect alignment and units first, then `scale.per_offset`, `scale.offset`, and the cleaned trajectory. Keep the default offset margin unless evidence supports a change. Use a fresh run after corrections. |
| A clip fails the depth gate | Its SfM scale drifted from the base, or depth units/offset are wrong. | Inspect that clip's `depth_check` and reason in `clips_report.json`. Verify units, then use `labsplat place --db-run "$CLIPS_RUN" "$CLIP_PAN"` with the appropriate clip name. |
| Clip is standalone or roughly aligned | Too few reliable anchors, weak overlap with known frames, or insufficient anchored frames. | Check `place_report.json` and `render_check/`. Add a clip with shared static surroundings and a 1–2 m arc of translation. Re-register it with the base. Keep standalone results in their own scene. |
| Training is killed with exit 137 | Host/WSL memory limit, or the operating system's out-of-memory killer. | Inspect host memory and the kernel OOM log. Increase the WSL memory limit if applicable, close other memory-heavy jobs, and run one training at a time. Keep `train.cache_images_type: uint8`. Reduce dataset size or resolution consistently and rebuild affected geometry/datasets if needed. |
| `clip dataparser is not identity` | Clip training changed the shared frame through its data-parser settings or dataset layout. | Use `labsplat train clip` with its orientation, centering, scaling, and seed-loading flags. Inspect `dataparser_transforms.json`, `train.extra_args`, and any `colmap/` folder inside the clip dataset. Rebuild the affected dataset and training run using the intended base frame. |
| Waiting indefinitely for a GPU | No visible GPU, insufficient free VRAM/RAM, or another training holds the advisory lock. | Read the `gpu waiting` reason in `STATUS`, check `nvidia-smi` and `free -h`, and let other jobs finish. Check `--gpu` if one was selected. Locks are released when their holder exits. The default thresholds are over 9 GiB free VRAM and over 20 GiB available RAM. |
| Matching is very slow | COLMAP is using CPU matching or the recording has many frames. | Check CUDA support in `colmap.bin -h` and keep `colmap.use_gpu: auto`. Use a compatible CUDA build, SSD storage, and sufficient CPU threads. CPU matching can take hours for several thousand frames. |
| rclone warns about `client_id` | The Drive remote uses the shared OAuth client, which is being retired and may encounter authentication or quota problems. | Create your own Google OAuth client following the rclone Drive guide, update the remote with `rclone config`, authenticate, and verify access using `rclone lsd gdrive:` before uploading. |

## Other supported inputs

Every input is converted once into one internal recording format (`color/`, optional `depth/` on the colour pixel
grid in millimetres, `intrinsics.json` with camera models, optional `poses.json` with device poses), cached in
`<workspace>/recordings/_normalised/<name>/` and rebuilt only when the source changes. The pipeline's own format is
read in place. The format is detected automatically; `--format <name>` (or `input.format`) forces one.

| format | what it reads | depth | intrinsics | device poses |
|---|---|---|---|---|
| `native` | `color/` + `depth/` + `intrinsics.json` | yes (frame offset searched) | known | – |
| `images` | a folder of JPG/PNG/HEIC/TIFF photos (phone, DSLR) | – | EXIF 35 mm focal as a prior, else a 65° FOV prior; COLMAP refines | – |
| `video` | mp4/mov/m4v/avi/mkv/webm via ffmpeg | – | FOV prior; COLMAP refines | – |
| `realsense` | SDK-backed `.bag` (pyrealsense2) | aligned by the SDK | factory | – |
| `kinect` | SDK-backed `.mkv` (pyk4a) | `transformed_depth` | factory, with distortion | – |
| `zed` | SDK-backed `.svo`/`.svo2` (pyzed) | yes | rectified left camera | – |
| `record3d` | Record3D export (`metadata` + `rgbd/`) | LiDAR, upsampled, confidence-masked | from the app | ARKit |
| `polycam` | Polycam raw data (`keyframes/`) | LiDAR, upsampled, confidence-masked | per frame | ARKit |
| `stray` | Stray Scanner (`rgb.mp4`, `depth/`, `confidence/`, `odometry.csv`) | LiDAR, upsampled, confidence-masked | `camera_matrix.csv` | ARKit |
| `generic_rgbd` | `rgb/` (or `color/`, `image/`) + `depth/`, optional TUM `rgb.txt`/`depth.txt`/`groundtruth.txt`, intrinsics YAML/JSON | yes | file, else a prior | `groundtruth.txt` |

### Optional input dependencies

The native RGB-D tutorial needs no camera SDK. Install extras only for the formats you use:

```bash
python -m pip install -e '.[heic]'       # HEIC photos
python -m pip install -e '.[record3d]'   # compressed mobile depth files
python -m pip install -e '.[realsense]'  # .bag SDK binding
python -m pip install -e '.[kinect]'     # .mkv SDK binding; also needs its device SDK
```

The `.svo`/`.svo2` adapter needs its device SDK and the `pyzed` binding. Video inputs need `ffmpeg` and `ffprobe`, installed in the setup above.

### Conversion details

* **Photos**: EXIF rotation is applied. Frames are grouped into one camera per (body, lens, resolution, focal length),
  so a phone's zoom levels and a second camera each get their own model.
* **Video**: frames are extracted at `video.fps × video.sharpest_of`. The sharpest frame of each window is kept
  (variance of the Laplacian), and frames almost identical to the previous one (camera standing still) are skipped.
* **Depth**: depth from a separate depth camera is reprojected onto the colour grid with z-buffering, using the depth
  intrinsics and `T_color_depth`. Low-resolution depth (LiDAR, 256×192) is upsampled; `edge` mode drops pixels on
  depth discontinuities. Confidence maps keep only pixels with confidence ≥ `input.min_confidence`. When both streams
  have timestamps, colour and depth are paired by the nearest timestamp (`input.max_pair_dt_s`); otherwise by index
  with a searched frame offset.
* **Depth units** are read leniently: `"millimeters, uint16, 0 = no reading"` means 0.001 m per unit, numbers ≥ 1
  mean units per metre (TUM's 5000). `depth.units` overrides with a word (`mm`) or a number (`0.001`).
* **Frame offset**: stays at 0 unless another offset is clearly better: more than 10% lower relative MAD (stages 1
  and 3) or more than 10% more PnP inliers (stage 4). On real clips all offsets can score within about 1% of each
  other, and picking the minimum would choose a wrong offset from noise.

Folders and zips can hold many recordings:

* `labsplat clips day1.zip` (or a folder) takes every recording inside; the base walkthrough is skipped if present.
* `labsplat clips day1.zip::walkthrough_YYYYMMDD_HHMMSS` (or `day1.zip::HHMMSS`, an unambiguous suffix) takes one.
* `labsplat base` needs exactly one recording, so a multi-recording zip or folder must use `::name`.
* After extraction, a bare recording name also resolves.

### Adding an input adapter

One class, about 50 lines, in `labsplat/adapters/`:

```python
from .base import Adapter, InputOptions, RecordingWriter
from ..camera import CameraModel

class MyScannerAdapter(Adapter):
    name = "myscanner"

    @classmethod
    def detect(cls, path):                       # 0 = not mine; higher = more confident
        return 90 if (path / "scan.myfmt").exists() else 0

    @classmethod
    def materialise(cls, path, w: RecordingWriter, opts: InputOptions):
        w.set_camera("0", CameraModel.from_opencv(K, dist, width, height))   # or opts.prior_camera(w, h)
        for frame in read_my_format(path):
            w.add_frame(rgb=frame.rgb, camera="0", timestamp=frame.t,
                        depth_m=frame.depth_on_colour_grid,    # depthtools: reproject / upsample / confidence
                        pose_c2w=frame.pose_opencv_metres)     # optional device pose
        w.depth_paired = "aligned"                             # or "timestamp" / "index"
```

Add the class to `ADAPTERS` in `labsplat/adapters/__init__.py` and a synthetic test in `tests/test_adapters.py`.

## Cameras with unknown intrinsics

If a source gives intrinsics (SDK, sidecar file, app export) they are used and held fixed, as before. If not, the
camera gets a prior (EXIF focal length or a default field of view) and COLMAP estimates it: feature extraction runs
once per camera group with `sfm.unknown_camera_model` (`SIMPLE_RADIAL` by default; `OPENCV` for stronger
distortion; priors wider than `sfm.fisheye_fov_deg` use `OPENCV_FISHEYE`), and the mapper refines focal length,
principal point and distortion. The estimates are then frozen: keyframes in the clips stage use the base map's
estimated camera.

Clips keep their own cameras, so a clip can come from a different device than the base.

Splatfacto trains pinhole cameras, so before training any camera with distortion is undistorted with
`colmap image_undistorter` (`sfm.undistort: auto`). The dataset then points at the undistorted images, records
per-frame pinhole intrinsics in `transforms.json`, and keeps the raw cameras in `labsplat_meta.json` so QC can warp
sensor depth onto the undistorted grid.

The matcher follows the input: sequential for video and RGB-D streams, exhaustive for up to 200 unordered photos,
vocabulary tree beyond that (`sfm.matcher`).

## Real-world scale

The base map is scaled by the first source in `scale.order` that works, and the choice is logged in
`base_stats.json` (`scale.method`):

1. **depth**: median sensor depth / COLMAP depth over all registered keypoints (the original method).
2. **device_poses**: robust Sim3 fit of the COLMAP camera centres to the ARKit/ARCore/SDK trajectory.
3. **marker**: an ArUco or AprilTag of known size (`scale.marker_size_m`, `scale.marker_dict`). Its corners are
   triangulated in every image where it is seen, and scale = printed size / median edge length.
4. **user_distance**: two points, each clicked in at least two images, and the measured distance between them
   (`scale.user_distance`).
5. **none**: the map stays unscaled. `base_stats.json` says `"metric": false`, the run's STATUS logs a WARNING,
   every dataset and QC report is marked "NO REAL-WORLD SCALE", and the delivery README lists its units as arbitrary.

Without a real scale, every threshold written in metres still works: it is converted with an assumed metres-per-unit
of `scale.assumed_median_depth_m` divided by the map's median observation depth. This covers the 0.5 m outlier
clean, the 5 cm Sim3 floor and the acceptance tolerances.

## Placing clips without depth

Stage 3 never needed depth and is unchanged. Stage 4 picks a method per clip:

* **Clip has depth and the base is metric**: depth-lifted PnP and the sparse pose graph, as before.
* **Otherwise**: 2D–3D registration against the clips run's triangulated base points. In rounds, each clip frame
  collects 2D–3D correspondences through its matches to registered frames and is registered by PnP when it has at
  least `place.reg_min_inliers` inliers. Then matches between registered frames are triangulated to grow the map
  for the next round. The default `python` backend does this in labsplat; `place.no_depth_backend: colmap` runs
  `colmap image_registrator` + `point_triangulator` instead.

Statuses stay the same. A registered clip is `aligned` if at least `place.reg_min_frac` of its frames (and at least
5) registered with a median reprojection error ≤ `place.reg_max_reproj_px`, otherwise `roughly_aligned`. A clip
that shares nothing with the map is built standalone by SfM if it has enough parallax (`standalone_not_aligned`,
unscaled), else reported as "cannot place".

**Limit to expect**: with an ordinary camera and no depth, close-up clips where the camera only turns in place can
still be placed only if they overlap the map. They cannot be built standalone (no parallax, no depth). Filming a
short arc around each object avoids this.

## What each stage does

**Stage 1 – base map (`labsplat base`).** SIFT (8192 features, one camera per camera group, intrinsics fixed when
known). Matching as above (sequential: overlap 25, quadratic, vocab-tree loop detection). Then
`colmap global_mapper`, with intrinsics fixed when known and refined when not. The option names are discovered from
`-h`, so 3.8 and 4.x both work. The largest model is kept. Then the outlier clean and the scale:

* The clean threshold is metric (0.5 m), but the clean runs before the final scale is known. So a rough scale is
  measured first, the clean uses `0.5 m / rough_scale`, and the final scale is measured on the cleaned model.
* Depth scale = median(sensor depth / COLMAP depth) over all registered keypoints with sensor depth in 0.15–10 m.
  The spread is reported as the relative MAD.

Output: `sparse/metric/` is the base model (in metres when a scale source exists).

**Stage 2 – base splat.** `ns_data/transforms.json` is written like `ns-process-data` (OpenCV camera,
`applied_transform`, `sparse_pc.ply` seed), after undistortion if needed. `labsplat train base` runs splatfacto for
30k iterations with default settings, `cache-images-type uint8` and `--vis tensorboard`. The base also gets
`--load-3D-points True`: without that flag nerfstudio-data ignores the seed PLY. Then `ns-export gaussian-splat`.
The run keeps `dataparser_transforms.json`, which defines the **SPLAT FRAME**:

    x_splat = s * (R @ x_metric + t)      # R, t = transform[:, :3], transform[:, 3]; s = scale

**Stage 3 – clips (`labsplat clips`).** The run builds one image folder: `cl_<clip>_NNNNNN.jpg` plus every 12th
registered base frame as `kf_NNNNNN.jpg`. All clips in the run share one database. Matching is the sequential matcher
(20, quadratic) followed by the vocab tree matcher (40). **GLOMAP is not used**, because it cannot hold the base fixed
and short clips drifted in scale (0.2–83×). Instead:

1. The kf_ images are written at their base poses, using the database's ids.
2. `point_triangulator` runs, and the stage checks the fixed poses did not move.
3. `mapper --Mapper.fix_existing_images 1` runs (intrinsics refinement only for clips with unknown cameras).
4. The mapper renormalises its output, so a Umeyama Sim3 is fitted from the kf_ centres back to the base: 5 robust
   rounds, dropping kf with residual > max(3×median, 5 cm).
5. The model is split per clip, cleaned, and passed through the **gate**: with depth, the depth check must read
   **1.00 ± 0.03**; without depth, the scale is inherited from the fixed keyframes and the keyframe Sim3 residual
   must be within the 5 cm floor.
6. Each passing clip gets a `transforms.json` written directly in the splat frame
   (`c2w = [R R_cam^T | s(R C + t)]`, columns 1–2 flipped) and seed points transformed the same way.

Clips that fail the gate, or barely register, are listed for stage 4.

**Stage 4 – low-parallax clips (`labsplat place`).** This stage reuses the clips run's database. Known poses are the
base keyframes plus clips already registered as `aligned`. For depth clips, for every verified pair with at least 20
inliers that touches a target clip:

1. The source keypoints are lifted with sensor depth (0.15–6 m), undistorting through the camera model.
2. `solvePnPRansac` (EPnP, 3 px, 500 iterations) and then `solvePnPRefineLM` run in normalised coordinates,
   requiring at least 15 inliers.
3. The result is used two ways:
   * clip→known pairs become absolute anchors;
   * clip→clip pairs become relative edges (same clip within 6 frames, or cross-clip with at least 30 inliers).

The per-clip depth offset prefers 0 unless another offset improves PnP inliers by more than `place.offset_margin`
(fixed at 0 when the adapter already paired depth); force it with `--offset clip=k` if needed.

Clips linked by cross-clip edges are solved jointly. Each frame starts from its anchor closest to the median of its
anchors, and the start is propagated over the edges. Then the pose graph is solved with `least_squares` (Cauchy loss,
**jac_sparsity**).

A clip is accepted when the median anchor error is under 5 cm, at least 50% of anchors are within 5 cm, and at least
5 frames are anchored. Clips that fall short go to `roughly_aligned`. Clips with no anchors become
`standalone_not_aligned`: metric, with the first frame at the origin.

Seed points come from depth back-projection (every 3rd frame, 8 px stride, 1 cm voxels), or for clips without depth
from the points triangulated during registration. `--validate-against <stage-3 clip>` also places a clip that SfM
already placed and reports the agreement in `validation.json`. In testing it agreed to about 1.4 cm and 0.3°.

The visual check renders the base splat from the placed cameras next to the photos. It is saved in `render_check/`, or
produced later with `labsplat qc place <run>`.

**Train.** A GPU is claimed with an exclusive lock on `locks/gpuN.lock`, and only if it has more than 9 GB free and
the machine has more than 20 GB RAM available. That gives one training per GPU, and the lock disappears if the
process dies. Clip datasets train with
`nerfstudio-data --orientation-method none --center-method none --auto-scale-poses False --load-3D-points True`.
After export, the stage asserts that the clip's dataparser transform is the identity. If it is not, the splat could
not line up, so the run fails loudly.

**Stage 5 – QC + upload.** `labsplat qc` renders every splat with gsplat
`rasterization(packed=False, render_mode="RGB+ED")` using each frame's trained intrinsics, and writes `qc.json` +
`contact.jpg` (photo | render | sensor depth | rendered depth). Undistorted datasets are compared against the
undistorted photos, with sensor depth warped onto the same grid; unscaled splats skip the depth comparison. It then
builds `deliver/{aligned,roughly_aligned,standalone_not_aligned}/<name>/` with a README table that lists each
splat's units. QC runs as a side job (`oom_score_adj 1000`, `choom` for children on Linux). `labsplat upload` runs
`rclone copy` and then `rclone check`.

## QC numbers

| number | where | meaning | good |
|---|---|---|---|
| `scale.method` | base_stats.json | which source set the real-world scale (`none` = unscaled) | not `none` |
| `metric` | base_stats.json, qc.json | false = sizes are arbitrary units | true |
| `scale.scale` | base_stats.json | metres per GLOMAP unit | – |
| `scale.rel_mad` | base_stats.json | spread of the scale measurement (depth: rel. MAD; poses: residual/extent; marker: edge MAD) | < 0.03 |
| `scale.offset` | base_stats.json | depth frame paired with colour frame i is i+offset | usually 0 |
| `post_check.scale` | base_stats.json | the depth check re-run on the scaled model | 1.000 |
| `clean.dropped_images` | base_stats.json | images more than 0.5 m from their ±15-neighbour median centre | few |
| `psnr_mean`, `ssim_mean` | base_eval.json | render vs photo on nerfstudio's held-out frames (every ~10th) | PSNR > 25 |
| `depth_median_abs_m` | base_eval / qc.json | median \|rendered depth / s − sensor depth\| where alpha > 0.5 | < 0.05 m |
| `depth_frac_within_5cm` | base_eval / qc.json | share of those pixels within 5 cm | > 0.6 |
| `render_depth_scale` | qc.json | median(sensor / rendered depth). Is the splat metric? | 1.00 ± 0.03 |
| `residual_cm_median/max` | clips sim3.json | kf centre residual after the Sim3 (inliers; model units if unscaled) | < 5 cm |
| `rot_err_deg_median/max` | clips sim3.json | kf rotation error after the Sim3 | < 1° |
| `depth_check.scale` | clips_report.json | **gate**: sensor/COLMAP depth on the placed clip | 1.00 ± 0.03 |
| `anchor_err_median_m`, `anchor_frac_within` | place_report.json | depth placement: placed centre vs each anchor's implied centre | < 5 cm, ≥ 50 % |
| `n_anchored_frames` | place_report.json | clip frames with at least one anchor | ≥ 5 |
| `reproj_px_median`, `n_placed` | place_report.json | no-depth registration: median reprojection error, frames registered | ≤ 2 px, ≥ 50 % |
| `centre_cm_median`, `rot_deg_median` | place validation.json | depth placement vs SfM placement of the same clip | ~1–2 cm, < 0.5° |

`psnr_mean` in `qc.json` covers all of the splat's own (training) frames, so it is optimistic. Use the base eval
number for generalisation.

## Platforms

Linux is the main target. Elsewhere the Linux-only tools have fallbacks (`labsplat/platform_compat.py`):

| tool | Linux | macOS | Windows |
|---|---|---|---|
| detach | `setsid nohup` | `nohup` + new session | `DETACHED_PROCESS` |
| GPU lock | `flock` | `flock` | `msvcrt.locking` (PID lock file as a last resort) |
| OOM priority | `choom` / `oom_score_adj` | not available (skipped) | not available (skipped) |
| process list for waits | `/proc/<pid>/cmdline` | psutil or `ps` | psutil |
| free RAM | `/proc/meminfo` | psutil or `vm_stat` | psutil |

On Windows, WSL gives the Linux behaviour. `scripts/wait_for_argv.sh` needs bash.

## Operational notes

* Waiting on a process: `labsplat wait colmap mapper` or `scripts/wait_for_argv.sh colmap mapper` match the
  **exact argv**. Never use `pgrep -f "<text>"`: it also matches the launching shell's own command line, and that
  hung waiters for hours.
* Matching is the slow stage on CPU, at about 1.6–2.7 s per image. A CUDA COLMAP build is detected from `colmap -h`
  and used automatically (`colmap.use_gpu: auto`).
* Several clips can share one `labsplat clips` run (one database). Later `place` runs read that database read-only.
* `registry/<clip>__<run>.json` records each placement (status, model, dataset). The newest entry wins.
  `labsplat train clip <name>` looks the dataset up there.
* A clip dataset dir must never contain `colmap/sparse/0`. If it did, nerfstudio would apply a legacy
  `applied_transform` silently. The writer refuses.

## Layout

```
labsplat/
  cli.py             labsplat base|clips|place|train|qc|upload|status|wait
  config.py          typed YAML schema (unknown keys are errors)
  adapters/          input formats -> normalised recordings (files, mobile, sdk)
  camera.py          camera models with distortion (COLMAP params, OpenCV maths)
  depthtools.py      depth reprojection, upsampling, confidence, timestamp pairing
  recording.py       normalised recordings, zips/folders, depth with frame offset
  scale.py           scale from device poses, markers, a measured distance; unscaled fallback
  register2d3d.py    no-depth clip placement (2D-3D registration rounds)
  platform_compat.py locks, detaching, process listing on Linux/macOS/Windows
  runtime.py         run dirs, STATUS, markers, detach, exact-argv waits
  gpu.py             GPU claim + RAM gate
  colmap_io.py       COLMAP text+binary models, database.db
  colmap_run.py      COLMAP wrappers, CUDA detection, option discovery
  geometry.py        quaternions, Umeyama Sim3, robust refit
  clean.py           trajectory outlier clean
  depth_scale.py     depth scale, rel. MAD, offset search
  splat_frame.py     SPLAT FRAME maths, transforms.json, train/eval split
  depth_place.py     stage 4 with depth: PnP measurements, init, sparse pose graph, seeds
  plyio.py           seed PLY + nerfstudio splat PLY (no plyfile needed)
  render.py          gsplat renderer (lazy torch import)
  metrics.py         PSNR, SSIM, depth errors
  stages/            base, clips, place, train, qc, upload
scripts/wait_for_argv.sh
tests/               98 tests incl. fake colmap / ns-train / SDKs, synthetic scenes
```

## Tests

`pytest -q` runs without a GPU, COLMAP, nerfstudio or any camera SDK. Run the complete suite on Linux/WSL2 with `ffmpeg` and `ffprobe` on `PATH`. For a CPU-only test environment, install the project with `python -m pip install -e '.[test,portable]'`.

* **Adapters**: one synthetic fixture per format (photos with EXIF rotation and focal length, video with blurry and
  duplicate frames, TUM-style RGB-D with timestamps and poses, mobile scanning exports and depth-camera recordings through fake SDK modules), plus discovery in mixed folders and caching.
* **Undistortion**: OPENCV, OPENCV_FISHEYE and SIMPLE_RADIAL round trips to < 1e-7, and the undistortion maps.
* **Depth reprojection** with a known depth-to-colour transform: within 0.5 px.
* **Scale sources**: depth, device poses, a rendered ArUco marker and a user distance each recover a known scale
  within 1%; with no source the map stays unscaled and is flagged.
* **No-depth placement**: a pure-pan clip with a distorted camera is registered to < 1 cm and < 0.2°, both directly
  and through the database-backed `place` stage.
* **Sim3 recovery**: Umeyama on synthetic correspondences recovers s, R and t to about 1e-15.
* **Pose convention**: the direct splat-frame writer equals nerfstudio's `T @ inv(applied_transform) @ M`
  (translation × s) to ≤ 1e-12 over 500 random poses and dataparser transforms.
* **Depth PnP placement**: a synthetic pure-pan clip is placed to < 1 cm and < 0.2°; linked clips are solved as a
  group; the DB-backed stage finds the right depth offset per clip and validates against a stage-3 clip.
* **Export round-trip**: the nerfstudio 1.1.5 splat PLY layout survives write→read, including SH order.
* **Stages end to end** with a fake `colmap` and fake `ns-train`/`ns-export`: base scale, offset and clean; unknown
  intrinsics refined; device-pose scale; unscaled fallback; undistortion before training; exhaustive matching for
  photos; clips Sim3 with a dropped keyframe; a wrong-scale clip rejected by the gate; resumability, detached launch
  and the GPU lock.
* **Platforms**: PID-file lock fallback, detaching without `setsid`, no `choom` off Linux, process listing without
  `/proc`.
* **Input regressions** cover descriptive depth units, neutral multi-recording archives, archive member selection, and noise-resistant depth-offset selection.

## Glossary

| Term | Meaning |
|---|---|
| Splat frame | The shared coordinate frame defined by the trained base's `dataparser_transforms.json`. Aligned clip poses and Gaussian positions are expressed in this frame. |
| Metric model | A reconstruction whose distances are in metres. Aligned depth, device poses, a marker, or a measured distance can recover scale. |
| Keyframe | A sampled, registered base image whose known pose helps connect clip images to the base reconstruction. |
| Sim3 | A 3D similarity transform with a rotation, translation, and uniform scale. It brings an SfM reconstruction back into the base's metric frame. |
| Gate / depth check | The comparison between sensor depth and reconstructed depth. The default clip gate accepts a scale ratio from 0.97 to 1.03. |
| Anchor | A depth-and-image correspondence that gives a clip frame a pose tied to a known base or aligned clip frame. |
| Low-parallax clip | A recording with little camera translation, such as turning in place. It provides a weak triangulation baseline and can use the depth-placement fallback. |

# HumanStereo Benchmark

Evaluation code for the **HumanStereo** dataset - a large-scale synthetic stereo dataset of human faces
(417,280 calibrated stereo sessions, 128 RenderPeople avatars, 109 stereo configurations, 4 indoor environments).

> **HumanStereo: A Benchmark for Metric Facial Depth Estimation and Its Evaluation.**
> Alexandru I. Marinescu, Diana L. Borza, Adrian S. Dărăbant. *NeurIPS 2026, Evaluations & Datasets Track.*

- 🤗 Dataset: https://huggingface.co/datasets/asergiu/HumanStereo (≈1.2 TB, CC BY-NC 4.0, Croissant metadata included)
- 🤗 Preview (< 4 GB): https://huggingface.co/datasets/asergiu/HumanStereoPreview
- 📄 Paper: NeurIPS 2026 proceedings (link to be added)

This repository provides the dataset loader (`humanstereo/`), the metric implementations including the proposed
**absolute Inlier Ratio IR(ε)** and **Landmark 3D Distance Error (L3DE)** (`benchmark/metrics.py`), wrappers for the
benchmarked stereo models, the metric sensitivity (perturbation) study (`metric_eval/`), and the landmark detection
script required by L3DE (`tools/detect_landmarks.py`).

---

## Setup

### 1. Clone with submodules

```bash
git clone --recurse-submodules https://github.com/asergiu-ubb/HumanStereoNeurIPS2026Public.git
cd HumanStereoNeurIPS2026Public
```

If you already cloned without submodules:

```bash
git submodule update --init --recursive
```

### 2. Install dependencies

```bash
pip install -e .
pip install torch torchvision          # PyTorch 
pip install scipy pandas matplotlib    # evaluation utilities
```

Each third-party model may have additional requirements; see the respective `README` under `third_party/`.

### 3. Get the data

Download the shards you need from Hugging Face (start with `shards/test/`, 10,900 sessions) and extract them into a
dataset root, e.g. with `huggingface_hub`:

```python
from huggingface_hub import snapshot_download
snapshot_download("asergiu/HumanStereo", repo_type="dataset",
                  allow_patterns=["metadata.json", "manifest/*", "shards/test/*"],
                  local_dir="/path/to/humanstereo_dataset")
```

then `for f in shards/test/*.tar; do tar -xf "$f" -C /path/to/humanstereo_dataset; done`.

### 4. Detect facial landmarks (needed for L3DE)

Landmarks are **not** shipped with the dataset; they are detected from the rendered images with MediaPipe Face Mesh
(478-point topology) and stored next to each image as `landmarks_<camera>_*.txt`:

```bash
python tools/detect_landmarks.py /path/to/humanstereo_dataset --manifest-split test
```

The script uses the legacy `mediapipe.solutions` API when available and the MediaPipe Tasks `FaceLandmarker`
otherwise (`--download-model` fetches `face_landmarker.task`). Existing landmark files are skipped unless `--overwrite` is given.

---

## Pretrained weights

Download the weights below and place them at the listed paths (relative to this repo root).

| Model | Weight file | Download |
|---|---|---|
| RAFT-Stereo | `pretrained_models/raft_stereo/raftstereo-middlebury.pth` | https://drive.google.com/drive/folders/1DAuwDHSwbjsXJYqdo7Ok9ZLYus1VbFfH?usp=sharing |
| IGEV++ | `pretrained_models/igev_plusplus/sceneflow.pth` | https://drive.google.com/drive/folders/1DAuwDHSwbjsXJYqdo7Ok9ZLYus1VbFfH?usp=sharing |
| MASt3R | `pretrained_models/mast3r/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth` | https://drive.google.com/drive/folders/1DAuwDHSwbjsXJYqdo7Ok9ZLYus1VbFfH?usp=sharing |
| FoundationStereo | `pretrained_models/foundation_stereo/23-51-11/model_best_bp2.pth` | https://drive.google.com/drive/folders/1DAuwDHSwbjsXJYqdo7Ok9ZLYus1VbFfH?usp=sharing |
| ContextStereo | `pretrained_models/context_stereo/mobilenetv2_100_ra-b33bc2c4.pth` | https://drive.google.com/drive/folders/1DAuwDHSwbjsXJYqdo7Ok9ZLYus1VbFfH?usp=sharing |

---


## Loading via the Croissant manifest

The public release includes a Croissant `metadata.json` file and a unified
`manifest/sessions.csv`.  The manifest is now the recommended source of truth
for split membership and resource paths.  The loader remains backwards-compatible
with the original directory-scanning mode, but evaluation will automatically use
`<dataset_root>/manifest/sessions.csv` when it exists.

```python
from humanstereo import Dataset

# Load all sessions declared by Croissant.
ds = Dataset.from_croissant("/path/to/humanstereo_dataset")

# Load only one split.
test = Dataset.from_croissant("/path/to/humanstereo_dataset", split="test")

# Validate that every referenced file exists.  This is slower on the full dataset.
test_checked = Dataset.from_croissant(
    "/path/to/humanstereo_dataset",
    split="test",
    validate_files=True,
)
```

You can also load the manifest directly:

```python
ds = Dataset.from_manifest(
    root="/path/to/humanstereo_dataset",
    manifest_path="manifest/sessions.csv",
    split=["validation", "test"],
)
```

For Hugging Face metadata discovery only:

```python
ds = Dataset.from_huggingface("asergiu/HumanStereo", split="test")
```

By default, `from_huggingface` downloads only `metadata.json` and
`manifest/sessions.csv`. Set `download_data=True` only if you want to download
the actual dataset files as well.

The included example script prints a manifest-backed summary:

```bash
python examples/load_from_croissant_manifest.py /path/to/humanstereo_dataset --split test
```

## Evaluation

The main entry point is `benchmark/evaluate.py`. It takes the dataset root as its first argument and writes one CSV plus a stats `.txt` per `(model × region)` to `--output-dir` (default: `<root>/results`).

### Run all models

```bash
python benchmark/evaluate.py /path/to/humanstereo_dataset
```

### Run a single model

```bash
# RAFT-Stereo
python benchmark/evaluate.py /path/to/humanstereo_dataset --models RAFT-Stereo

# IGEV++
python benchmark/evaluate.py /path/to/humanstereo_dataset --models IGEV++

# MASt3R
python benchmark/evaluate.py /path/to/humanstereo_dataset --models MASt3R

# FoundationStereo
python benchmark/evaluate.py /path/to/humanstereo_dataset --models FoundationStereo

# ContextStereo
python benchmark/evaluate.py /path/to/humanstereo_dataset --models ContextStereo

```

### Select evaluation regions

```bash
python benchmark/evaluate.py /path/to/humanstereo_dataset \
    --models RAFT-Stereo \
    --regions full humanoid face left_eye right_eye mouth
```

Available regions: `full`, `humanoid`, `face`, `face_bbox`, `left_eye`, `left_eye_bbox`, `right_eye`, `right_eye_bbox`, `mouth`, `mouth_bbox`.

### Use a custom checkpoint path

```bash
python benchmark/evaluate.py /path/to/humanstereo_dataset \
    --models MASt3R \
    --model-path MASt3R:/custom/path/to/weights.pth
```

### Evaluate on a split

```bash
python benchmark/evaluate.py /path/to/humanstereo_dataset \
    --models IGEV++ \
    --manifest-split test
```

### Other useful flags

| Flag | Default | Description |
|---|---|---|
| `--output-dir DIR` | `<root>/results` | Where to write CSVs and stats |
| `--median-filter N` | `5` | Median filter kernel size for outlier removal (0 = off) |
| `--workers N` | `1` | Parallel session workers |
| `--max-sessions N` | — | Stop after N sessions (debugging) |
| `--save` | off | Save visualisations for a random sample of sessions |
| `--top_n N` | `10` | Number of sessions to visualise with `--save` |

---

## Output format

Each run produces:

- `result_<model>_<region>.csv` — one row per session with all metrics
- `results_<model>_<region>_stats.txt` — mean / min / max summary

Key metric columns (all in SI units after conversion):

| Column | Unit | Description |
|---|---|---|
| `rmse` | cm | Root Mean Squared Error |
| `mae` | cm | Mean Absolute Error |
| `inlier_0.1` … `inlier_2.0` | [0, 1] | Fraction of pixels within 1/2/5/10/20 mm |
| `delta_1.250` … | [0, 1] | Threshold accuracy (δ < τ) |
| `l3de_mean` | cm | Mean Landmark 3-D Distance Error |
| `ldra` | [0, 1] | Landmark Depth Rank Accuracy |

---

## Repository layout

```
.
├── benchmark/              # Evaluation code
│   ├── evaluate.py         # Main evaluation script
│   ├── metrics.py          # Metric implementations
│   ├── model.py            # StereoModel base class
│   ├── raft_stereo/        # RAFT-Stereo wrapper
│   ├── igev/               # IGEV++ wrapper
│   ├── mast3r/             # MASt3R wrapper
│   ├── foundation_stereo/  # FoundationStereo wrapper
│   └── context_stereo/     # ContextStereo wrapper
├── humanstereo/            # Dataset loader
│   ├── dataset.py
│   └── session.py
├── metric_eval/            # Robustness / perturbation evaluation
├── tools/
│   └── detect_landmarks.py # MediaPipe landmark detection (required by L3DE)
├── pretrained_models/      # Place downloaded weights here (see table above)
└── third_party/            # Third-party model code (git submodules)
```

---

## Fine-tuning

The paper reports RAFT-Stereo and IGEV++ fine-tuned on the HumanStereo training split (AdamW, batch size 4, gradient
clipping 1.0, up to 100k steps, BatchNorm statistics frozen, starting from the Middlebury checkpoints). The fine-tuning
scripts are the official training scripts of the respective repositories under `third_party/`, pointed at the
HumanStereo loader.

---

## License

The **code** in this repository is released under the MIT license (see `LICENSE`).
Third-party models under `third_party/` keep their own licenses. The **dataset** is released under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Citation

```bibtex
@inproceedings{marinescu2026humanstereo,
  title     = {HumanStereo: A Benchmark for Metric Facial Depth Estimation and Its Evaluation},
  author    = {Marinescu, Alexandru I. and Borza, Diana L. and D{\u{a}}r{\u{a}}bant, Adrian S.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS), Evaluations \& Datasets Track},
  year      = {2026}
}
```

## Acknowledgements

Supported by the project *Romanian Hub for Artificial Intelligence – HRIA*, 2021–2027, MySMIS no. 351416, and by
project PN-IV-P7-7.1-PTE-2024-0105, contract no. 43PTE (05/05/2025).
# HumanStereo Benchmark

Evaluation code for the **HumanStereo** dataset - a large-scale synthetic stereo dataset of human avatars.

---

## Setup

### 1. Clone with submodules

```bash
git clone --recurse-submodules <repo-url>
cd HumanStereo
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
    --split splits/test.csv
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
├── pretrained_models/      # Place downloaded weights here (see table above)
└── third_party/            # Third-party model code (git submodules)
```
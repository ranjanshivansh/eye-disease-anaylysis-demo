# EDDA: Eye Disease Detection and Analysis

EDDA is a research project on multi-disease retinal fundus image classification. It trains and compares CNNs, the RETFound foundation model, and two CNN-Transformer fusion strategies (concatenation and cross-attention) across three public datasets, and ships a web demo for running and comparing the models.

**Authors:** Shivansh Ranjan, Bisu Siddharth

> **Research prototype. Not a medical device.** Do not use it for diagnosis or any clinical decision.

---

## Contents

- [Overview](#overview)
- [Datasets](#datasets)
- [Pipeline](#pipeline)
- [Models](#models)
- [Results](#results)
- [Web demo](#web-demo)
- [Repository structure](#repository-structure)
- [Setup and run](#setup-and-run)
- [Checkpoints](#checkpoints)
- [Settings](#settings)
- [Rebuilding the frontend](#rebuilding-the-frontend)
- [Notebooks](#notebooks)
- [Reproducibility notes](#reproducibility-notes)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

---

## Overview

Most retinal disease classifiers are evaluated on one dataset, so reported accuracy often drops on images from a different clinic or camera. EDDA tackles this with two ideas:

1. **Cross-dataset evaluation.** Three datasets are cleaned and harmonised, then split into seven training manifests so a model can be tested on sources it never saw during training.
2. **CNN and Transformer fusion.** ResNet50 captures local lesion features and RETFound captures global retinal context. We test whether fusing them helps, and whether concatenation or attention fusion works better.

So far, concatenation fusion gives the best AUC-ROC, and attention fusion comes very close.

## Datasets

| Dataset | Description |
|---|---|
| **ODIR-5K** | Ocular Disease Intelligent Recognition. Left and right eye fundus images with multi-label annotations. |
| **RFMiD** | Retinal Fundus Multi-disease Image Dataset. Fundus images with multiple retinal condition labels. |
| **MuReD** | Multi-Label Retinal Disease dataset. Fundus images with multi-label annotations. |

The raw datasets are not included. Download them from their original sources and follow each licence.

## Pipeline

```
ODIR-5K ─┐
RFMiD   ─┼─► Cleaning (15 tests each) ─► Cleaned datasets ─► Train/val/test split ─► 7 manifests ─► Models
MuReD   ─┘                                      │
                                                └─► Harmonisation ─► Backbone comparison
```

1. **Cleaning.** Each dataset is cleaned in its own notebook and must pass 15 validation tests before the cleaned version is saved.
2. **Splitting.** `edda-train-val-test-split` divides the data 70% train, 15% validation and 15% test.
3. **Manifests.** Seven manifests support cross-dataset validation. D1, D2 and D3 are single datasets, D12, D13 and D23 are pairs, and D123 uses all three.
4. **Harmonisation.** In parallel, the datasets are merged into one label space and format.
5. **Backbone selection.** The CNN baselines were compared on the harmonised data, and ResNet50 was chosen for the fusion models.
6. **Transformer.** RETFound was chosen because it is pretrained on retinal images.

## Models

The demo can run any combination of these:

| Model | Description |
|---|---|
| **VGG16** | CNN baseline |
| **ResNet50** | CNN baseline and the CNN branch of the fusion models |
| **EfficientNet-B3** | CNN baseline |
| **RETFound** | Retinal foundation model (Vision Transformer) |
| **Concat fusion** | ResNet50 and RETFound features concatenated, then classified |
| **Cross-attention fusion** | ResNet50 and RETFound features combined with cross-attention |
| **2c (hybrid cross-attention with query)** | Hybrid cross-attention variant with per-class thresholds. The only model that produces Grad-CAM heatmaps in the demo. |

## Results

Fill in your final numbers before publishing.

| Model | Macro AUC-ROC | F1 | AP | Notes |
|---|---|---|---|---|
| ResNet50 | _TBD_ | _TBD_ | _TBD_ | |
| RETFound | _TBD_ | _TBD_ | _TBD_ | |
| Concat fusion | _TBD_ | _TBD_ | _TBD_ | Best AUC-ROC |
| Cross-attention fusion | _TBD_ | _TBD_ | _TBD_ | Very close to concat |

The full numbers, including per data source, per disease and paired-bootstrap differences, live in `backend/results.json` and are plotted in the demo's **Compare models** tab.

## Web demo

The demo has four tabs:

| Tab | What it does |
|---|---|
| **Analyze** | Tick the models to run, upload a fundus image, and see a side-by-side table and per-model probabilities. Grad-CAM heatmaps are available for 2c only. |
| **Compare models** | Graphs of the paper's numbers: ranking bars (AUROC, F1, AP, accuracy, latency, size), results by data source, results by disease, accuracy versus cost, and paired-bootstrap differences. Chips choose which models are drawn. Values come from `backend/results.json`. |
| **History** | Saved analyses, with every model's result. |
| **Model & results** | Summary tables. |

## Repository structure

```
eye-disease-anaylysis-demo/
├── backend/
│   ├── app.py                  FastAPI application (served with uvicorn)
│   ├── db.py                   Database layer (Postgres or SQLite)
│   ├── engine.py               Model loading and inference
│   ├── fake_engine.py          Random-output engine for UI testing
│   ├── models.py               Model definitions
│   ├── report.py               Report generation
│   ├── results.json            Paper numbers used by the Compare tab
│   ├── hybrid_xattn_query_thresholds.npy
│   ├── checkpoints/            Put the .pth files here
│   ├── static/                 Prebuilt frontend
│   ├── requirements.txt
│   └── .env.example
├── frontend/                   Vite source for the web interface
│   ├── src/
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── notebooks/                  Data preparation, training and analysis
└── README.md
```

## Setup and run

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Then open <http://localhost:8000>. The frontend is already built into `backend/static`, so Node.js is not needed just to run the demo.

To try the interface without any model files, start it in test mode:

```bash
# macOS / Linux
FAKE_MODEL=1 uvicorn app:app --port 8000

# Windows (PowerShell)
$env:FAKE_MODEL=1; uvicorn app:app --port 8000
```

## Checkpoints

Place the `.pth` files in `backend/checkpoints/`. A model whose file is missing appears as unavailable in the demo.

| File | Model |
|---|---|
| `vgg16_full_best.pth` | VGG16 |
| `resnet50_full_best.pth` | ResNet50 |
| `efficientnet_b3_full_best.pth` | EfficientNet-B3 |
| `retfound_D123_best.pth` | RETFound |
| `fusion_D123_best.pth` | Concat fusion |
| `attn_fusion_D123_best.pth` | Cross-attention fusion |
| `hybrid_xattn_query_best.pth` | 2c |

The 2c model also needs `hybrid_xattn_query_thresholds.npy`. Any other model can have an optional `<name>_thresholds.npy` with per-class thresholds. Without one, a threshold of 0.5 is used.

## Settings

Set these as environment variables, or in `backend/.env`.

| Variable | Default | Meaning |
|---|---|---|
| `MAX_LOADED` | `2` | Number of models kept in memory at once |
| `CNN_SIZE` | `300` | CNN input size. Use the size the models were trained at. |
| `DATABASE_URL` | empty | Neon/Postgres connection string. Keep it private. SQLite is used when empty. |
| `FAKE_MODEL` | off | Set to `1` for UI test mode with random numbers |

Never commit a real `DATABASE_URL`. Keep it in `.env`, which is git-ignored.

## Rebuilding the frontend

Only needed if you change the interface:

```bash
cd frontend
npm install
npm run build
```

The build output goes to `backend/static`.

## Notebooks

| Notebook | Purpose |
|---|---|
| `harmonization-and-integration` | Merges and harmonises the three datasets |
| `baseline-model-comparision`, `baseline-resnet-efficient-vgg`, `comparing-models` | CNN backbone comparison |
| `edda-resnet50-notebook` | ResNet50 training |
| `transform-cnn-attention (2c)` | RETFound and the 2c hybrid model |
| `edda-fusion-concat-notebook` | Concatenation fusion training |
| `edda-attention-fusion-notebook` | Cross-attention fusion training |
| `graphsforattentionfusion-2c` | Plots for the attention and 2c models |
| `results-comparision` | Final comparison of all models |

Cleaning and splitting run first. Update the dataset paths at the top of each notebook for your machine.

## Reproducibility notes

- All models use the same splits, augmentation and training settings.
- Backbone selection used validation data only. The test set was used for final reporting.
- Splits should be patient-level so that left and right eye images from one patient never land in different splits.
- Report results as mean ± standard deviation over several seeds, with confidence intervals and paired tests for close comparisons such as concat versus attention.

## Limitations

- RETFound was pretrained on large retinal collections that may overlap with public datasets.
- Label taxonomies differ across datasets, so harmonisation involves mapping choices.
- All results come from public research datasets and have not been validated clinically.

## Acknowledgements

- The creators of ODIR-5K, RFMiD and MuReD
- The [RETFound](https://github.com/rmaphoh/RETFound_MAE) authors
- PyTorch, FastAPI and the open-source community

## Citation

```bibtex
@misc{edda2026,
  title  = {EDDA: Eye Disease Detection and Analysis},
  author = {Ranjan, Shivansh and Siddharth, Bisu},
  year   = {2026}
}
```
<div align="center">
  <h1>GCIM-MSD</h1>
  <p><strong>Global Context-Guided Incongruity Modeling for Multimodal Sarcasm Detection</strong></p>
  <p>
    <a href="#setup">⚙️ Setup</a> ·
    <a href="#data">📁 Data</a> ·
    <a href="#training-and-evaluation">🚀 Training and Evaluation</a>
  </p>
</div>

GCIM-MSD compares modality responses with a shared contextual reference and models disagreement across modalities. This repository provides the model, training, and evaluation code for MUStARD and Memotion. Sentiment analysis is used as an auxiliary task.

<p align="center">
  <img src="assets/architecture.png" width="900" alt="GCIM-MSD architecture showing feature representation, global contextual reference construction, and incongruity modeling">
  <br>
  <em>Overview of the GCIM-MSD framework.</em>
</p>

## Setup

Use Python 3.10 with compatible builds of PyTorch and DGL. The recorded versions are PyTorch 1.12.1 and DGL 0.9.1.post1. Install those packages first, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

## Data

The fixed training, validation, and test splits are included for [MUStARD](data/mustard/splits) and [Memotion](data/memotion/splits). Place the prepared feature caches under the corresponding `features/` directories.

```text
data/
├── mustard/
│   ├── splits/      train.csv, dev.csv, test.csv
│   └── features/    text/, image/, audio/
└── memotion/
    ├── splits/      train.csv, dev.csv, test.csv
    └── features/    text/, image/
```

## Training and Evaluation

Run the commands from the repository root. Each training script reads its dataset configuration from [`configs/`](configs) and creates a run directory under `runs/`.

**▶️ Train**

```bash
bash scripts/train_mustard.sh data
bash scripts/train_memotion.sh data
```

**📊 Evaluate**

Each run saves its validation-selected checkpoint as `full/artifacts/best_model.pth` inside the run directory. Replace each placeholder below with the path to the corresponding run directory.

```bash
bash scripts/evaluate.sh mustard data "/path/to/mustard-run/full/artifacts/best_model.pth" mustard_test.json
bash scripts/evaluate.sh memotion data "/path/to/memotion-run/full/artifacts/best_model.pth" memotion_test.json
```

The evaluation script writes test metrics for sarcasm detection and sentiment analysis to the specified JSON file.

## Contact and License

Repository maintenance · [teganjay0715@gmail.com](mailto:teganjay0715@gmail.com)

Code license · [Apache 2.0](LICENSE)

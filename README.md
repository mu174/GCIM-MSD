# GCIM-MSD

Global Context-Guided Incongruity Modeling for Multimodal Sarcasm Detection.

## Setup

Use Python 3.10 with compatible PyTorch and DGL builds. The recorded core versions
are PyTorch 1.12.1 and DGL 0.9.1.post1.

```bash
pip install -r requirements.txt
```

## Data layout

Place prepared feature caches next to the fixed split CSVs under `data/`.

```text
data/
├── mustard/
│   ├── splits/{train,dev,test}.csv
│   └── features/{text,image,audio}/
└── memotion/
    ├── splits/{train,dev,test}.csv
    └── features/{text,image}/
```

```bash
python scripts/preflight.py data
```

## Training

```bash
bash scripts/train_mustard.sh data
bash scripts/train_memotion.sh data
```

## Evaluation

```bash
bash scripts/evaluate.sh mustard data /path/to/best_model.pth /path/to/mustard_test.json
bash scripts/evaluate.sh memotion data /path/to/best_model.pth /path/to/memotion_test.json
```

## License

[Apache 2.0](LICENSE) applies to the code. Dataset terms apply separately.

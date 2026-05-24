# TabNet Stability Code

Code-only reproduction scripts for TabNet stability and interpretability experiments.

This repository intentionally includes only source code and lightweight metadata. It excludes manuscript files, review documents, generated figures, cached models, datasets, virtual environments, logs, and local machine paths.

## Contents

- `scripts/run_additional_experiments.py` - main experiment runner for baseline and TabNet comparisons.
- `scripts/run_breast_wine_entmax_stability.py` - stability experiments on breast cancer and wine datasets.
- `scripts/run_adult_five_seed.py` - Adult dataset multi-seed experiment.
- `scripts/remake_figure4_adult_masks.py` - figure regeneration script.
- `scripts/build_*.py` - table-building utilities.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Notes

No dataset files are bundled. Scripts use public scikit-learn/OpenML loaders where applicable.

No license is provided yet.

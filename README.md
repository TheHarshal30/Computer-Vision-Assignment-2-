# Memory-Constrained Image Classification

Repository for a compact vehicle image classification assignment focused on staying within a strict model-size budget while keeping inference CPU-friendly.

## Repository Layout

```text
.
|-- src/                    # Model code and inference helpers
|-- scripts/                # Training, evaluation, dataset, and utility scripts
|-- datasets/               # Local datasets (ignored by git)
|-- artifacts/              # Logs, packages, and generated files
|-- model_weights/          # Tracked .pth checkpoints to push to GitHub
|-- docs/                   # Assignment brief and project notes
|-- reports/                # Full report versions
|-- submission/             # Final handoff package
|-- assets/                 # Small static assets such as sample test images
|-- requirements.txt
`-- .gitignore
```

## Useful Commands

```bash
python scripts/training/train.py
python scripts/evaluation/test_model.py
python scripts/training/train_backbone_experiment.py
python scripts/evaluation/test_backbone_experiment.py
python scripts/data/import_external_data.py
python scripts/data/rebalance_dataset.py
```

Use `BACKBONE=mobilenet_v3_small` when running the backbone experiment scripts.

## Notes

- `submission/` contains the final deliverable files you would package for the assignment.
- `datasets/` and most of `artifacts/` are intentionally gitignored so you can push the codebase cleanly.
- The main trained checkpoint used by the repo lives at `model_weights/student_model.pth`.

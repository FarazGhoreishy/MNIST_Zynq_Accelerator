# Machine Learning

PyTorch model development on the Windows laptop. Run commands from the repository root with the project virtual environment active.

## M0 — environment verification

```powershell
python -m pip check
python ML/verify_environment.py
```

Use `--download` if MNIST is missing. The exact reported Windows dependency snapshot is in `../requirements-lock.txt`; direct dependencies are pinned in `../requirements.txt`. See [M0 documentation](../Documentation/M0_ML_Environment.md).

## M1 — train and evaluate

```powershell
python -m unittest discover -s ML -p "test_*.py" -v
python ML/train.py
python ML/evaluate.py
python ML/predict.py --index 100
```

The default device is CUDA. Each of the last three commands supports `--device cpu` or `--device auto`, and `--download` if needed. The training script supports `--epochs`, `--batch-size`, `--lr` and `--seed`. Use `--help` for the full options. The evaluation and prediction scripts accept `--checkpoint PATH`.

| File | Responsibility |
| --- | --- |
| config.py | Paths, training defaults, FP32/device and seed configuration |
| model.py | Compact two-convolution CNN and checkpoint loading |
| dataset.py | MNIST loading and reproducible train/validation split |
| train.py | GPU training, validation, best checkpoint, curves |
| evaluate.py | Held-out test metrics, confusion matrix, per-image logits |
| predict.py | Single indexed test image, label, prediction, logits, PNG |
| test_model.py | CPU unit tests for dimensions, training, checkpoint, split |
| verify_environment.py | M0 GPU and data smoke tests |

## Local generated outputs

- `data/`: downloaded official MNIST files.
- `checkpoints/best_model.pth`: FP32 model state dict plus metadata.
- `outputs/`: learning curves, history, evaluation metrics and predictions.

These outputs are excluded from Git. Training replaces the default checkpoint and training history; evaluation replaces its default output files. Preserve any baseline checkpoint and outputs locally before starting another experiment. Do not use the held-out test set to choose hyperparameters.

See [M1 specification](../Documentation/M1_FP32_CNN.md) for tensor dimensions, training parameters, output definitions and acceptance criteria.

M2 (not yet implemented) will add integer reference inference, quantization and hardware parameter export.

# Machine Learning

PyTorch model development on the Windows laptop.

Planned contents:

- `model.py` — compact MNIST CNN definition.
- `train.py` — training entry point.
- `evaluate.py` — test-set evaluation and confusion matrix.
- `quantize.py` — INT8 quantization and numerical validation.
- `export_weights.py` — export weights, biases and quantization parameters for HLS.
- `reference/` — floating-point and integer reference implementations.

Place downloaded MNIST data under `ML/data/`. Dataset files, checkpoints and generated training outputs are excluded from Git. Exported source parameter files intended for the FPGA implementation should be committed in `HLS/weights/`.

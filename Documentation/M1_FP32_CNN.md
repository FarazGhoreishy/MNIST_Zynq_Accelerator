# M1 — FP32 CNN specification

## Objective

Train a compact MNIST classifier on the Windows development laptop using PyTorch and the RTX 3060. Establish the FP32 software baseline before M2 quantization and HLS deployment. No FPGA inference or quantized arithmetic is implemented in M1.

## Model contract

Architecture ID: `mnist_cnn_v1`. NCHW tensors; dimensions below exclude the batch dimension.

| Layer | Configuration | Output | Weights + biases | Dense MACs |
| --- | --- | --- | ---: | ---: |
| Input | grayscale, raw pixel / 255 | 1 x 28 x 28 | 0 | 0 |
| Conv1 | 8 filters, 3 x 3, stride 1, zero padding 1 | 8 x 28 x 28 | 80 | 56,448 |
| ReLU | max(0,x) | 8 x 28 x 28 | 0 | 0 |
| Pool1 | max, 2 x 2, stride 2 | 8 x 14 x 14 | 0 | 0 |
| Conv2 | 16 filters, 3 x 3, stride 1, zero padding 1 | 16 x 14 x 14 | 1,168 | 225,792 |
| ReLU | max(0,x) | 16 x 14 x 14 | 0 | 0 |
| Pool2 | max, 2 x 2, stride 2 | 16 x 7 x 7 | 0 | 0 |
| Flatten | channel, row, column order | 784 | 0 | 0 |
| FC | 784 inputs, 10 outputs | 10 | 7,850 | 7,840 |
| Total | | | 9,098 | 290,080 |

MAC count includes kernel positions in zero-padding, excludes separate bias additions, comparisons and activations. The convolution layers implement cross-correlation (no kernel reversal), as in PyTorch Conv2d.

Convolution weight order is [output channel, input channel, kernel row, kernel column]. In pseudocode, with a one-pixel zero-padded input:

```text
out[oc, y, x] = bias[oc]
for ic, ky, kx:
    out[oc, y, x] += weight[oc, ic, ky, kx] * padded_input[ic, y+ky, x+kx]
```

Flatten index is `c*49 + y*7 + x`. FC weight shape is [10,784]. The model returns ten raw logits; argmax produces the predicted digit. Softmax is not part of the accelerator graph. CrossEntropyLoss applies the necessary log-softmax internally during training.

There are 9,064 weights and 34 biases: 36,392 bytes FP32. A future INT8-weight/INT32-bias representation needs 9,200 bytes (excluding quantization metadata and BRAM overhead). Input pixels and ReLU outputs are planned to use unsigned 8-bit storage in M2; exact scales and rounding rules will be specified there.

## Training defaults

| Setting | Value |
| --- | --- |
| Device | CUDA (explicit CPU/auto override available) |
| Precision | FP32, no AMP or TF32 |
| Training subset | 55,000 |
| Validation subset | 5,000 |
| Held-out official test set | 10,000 |
| Batch size | 128 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Model/shuffle seed | 42 |
| Fixed split seed | 42 |
| Data loader workers | 0 (Windows-friendly) |
| Data augmentation / mean-std normalization | None |
| Batch normalization / dropout | None |

The split is generated from the official 60,000 training images, is disjoint and deterministic, and does not use official test images. The train loader shuffles each epoch; validation and test loaders do not shuffle. The model and optimizer are seeded. cuDNN benchmarking is disabled and deterministic convolution is requested. Bit-identical results across different GPUs, versions or environments are not guaranteed.

Best checkpoint is chosen by highest validation accuracy, breaking ties with lower validation loss. Test accuracy is measured only after checkpoint selection. Training/validation losses are averaged by sample count, not by batch count.

## Commands

```powershell
python -m unittest discover -s ML -p "test_*.py" -v
python ML/train.py
python ML/evaluate.py
python ML/predict.py --index 100
```

All three execution scripts support `--device cpu` as a fallback and `--help`. The model is trained from scratch on each training invocation. Do not run simultaneous training jobs in the same checkout; the default output paths are shared.

## Outputs (local, ignored by Git)

| File | Content |
| --- | --- |
| ML/checkpoints/best_model.pth | Architecture ID, epoch, state dict, validation metrics, training configuration |
| ML/outputs/training_history.csv and .json | Per-epoch train/validation loss, fractional accuracy, elapsed seconds |
| ML/outputs/training_loss.png | Learning curves |
| ML/outputs/training_accuracy.png | Accuracy curves |
| ML/outputs/test_metrics.json | Test loss/accuracy, per-class metrics, confusion matrix and target status |
| ML/outputs/test_predictions.csv | Official test index, expected/predicted digit, ten FP32 logits |
| ML/outputs/confusion_matrix.png | Counts, rows true digits and columns predicted digits |
| ML/outputs/prediction_examples.png | Example correct and incorrect classifications |
| ML/outputs/predictions/mnist_test_00100.png | Original raw grayscale test image from the example command |

A state dict is stored rather than a pickled model object; it can be loaded on CPU for future export. Keep the successful checkpoint locally and back it up before retraining. M2 will export hardware-ready parameters and selected golden vectors for version control.

## Acceptance criteria

- Offline CPU unit tests pass.
- Default GPU training completes all 10 epochs without numerical errors.
- Best checkpoint is readable and has the expected 9,098 parameters.
- Official held-out test evaluation reports at least 98% accuracy (target, not a measured result yet).
- Single-image inference reports a label, prediction and ten finite logits, and saves the raw MNIST image.

If the accuracy target is missed, investigate training/validation behavior before adjusting hyperparameters. Do not optimize repeatedly against the held-out test set.

## Status

Implementation added to the repository. Actual full training, test metrics and hardware verification remain pending on the target laptop. Quantization is deferred to M2.

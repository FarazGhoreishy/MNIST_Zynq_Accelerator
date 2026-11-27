# M1 — FP32 baseline results

Reported by the user from the Windows RTX 3060 development laptop on 2026-11-27, using implementation commit `fffad06be681e18587f4839ebcdc64e8bad930f1` and the verified M0 environment.

## Acceptance

- All four model unit tests passed (0.254 s).
- All ten default GPU training epochs completed.
- Best checkpoint: epoch 7, validation accuracy 98.46%, validation loss 0.0625 (rounded console values).
- Official test set: 9,842 correct / 10,000, accuracy 98.42%, loss 0.0502 (rounded); target >=98% passed.
- Single image #100: label 6, predicted 6, ten finite FP32 logits; original image saved.
- Sum of reported epoch durations: 93.4 seconds (rounded durations, not total wall-clock runtime).

## Training history

| Epoch | Train loss | Train accuracy (%) | Val loss | Val accuracy (%) | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4694 | 87.41 | 0.1940 | 94.24 | 8.4 |
| 2 | 0.1373 | 95.89 | 0.1170 | 96.40 | 8.9 |
| 3 | 0.0961 | 97.16 | 0.0985 | 96.90 | 9.7 |
| 4 | 0.0777 | 97.62 | 0.0800 | 97.68 | 9.6 |
| 5 | 0.0664 | 98.00 | 0.0760 | 97.82 | 9.4 |
| 6 | 0.0598 | 98.11 | 0.0670 | 98.16 | 10.1 |
| 7 | 0.0549 | 98.35 | 0.0625 | 98.46 | 9.1 |
| 8 | 0.0500 | 98.51 | 0.0601 | 98.22 | 9.7 |
| 9 | 0.0456 | 98.60 | 0.0565 | 98.40 | 9.7 |
| 10 | 0.0422 | 98.70 | 0.0608 | 98.14 | 8.8 |

Epoch 7 was selected by validation accuracy, not by test performance or minimum validation loss (epoch 9).

## Held-out test classification report

| Digit | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.9799 | 0.9949 | 0.9873 | 980 |
| 1 | 0.9956 | 0.9938 | 0.9947 | 1135 |
| 2 | 0.9722 | 0.9816 | 0.9769 | 1032 |
| 3 | 0.9683 | 0.9970 | 0.9824 | 1010 |
| 4 | 0.9908 | 0.9868 | 0.9888 | 982 |
| 5 | 0.9910 | 0.9821 | 0.9865 | 892 |
| 6 | 0.9937 | 0.9843 | 0.9890 | 958 |
| 7 | 0.9815 | 0.9825 | 0.9820 | 1028 |
| 8 | 0.9904 | 0.9548 | 0.9723 | 974 |
| 9 | 0.9802 | 0.9822 | 0.9812 | 1009 |
| Macro avg | 0.9844 | 0.9840 | 0.9841 | 10000 |
| Weighted avg | 0.9843 | 0.9842 | 0.9842 | 10000 |

The lowest recall is digit 8 (930/974 correct; 44 errors). Confusion matrix rows are true classes and columns predicted classes. The total is 158 errors. Do not use these held-out results for hyperparameter or quantization calibration selection.

## Example inference (test index 100)

Label and prediction: 6. Reported FP32 logits, rounded to six decimals:

```text
0: +0.661352
1: -8.970441
2: -4.626700
3: -8.158661
4: -4.197474
5: -2.879729
6: +9.278320
7: -7.695099
8: +0.061935
9: -6.861984
```

## Baseline preservation

M1 is accepted based on the user's actual execution results. Keep the epoch-7 checkpoint at `ML/checkpoints/best_model.pth`, make a separate backup, and record its SHA-256 before starting M2. The checkpoint and full-precision prediction CSV are local ignored artifacts; their bytes and hash have not been supplied to the assistant or independently verified. The numerical values above are copied from the reported console output, not an independent rerun.

M2 will use a frozen FP32 checkpoint, calibration data from the training partition, and a separate integer reference. Quantization choices must be specified and validated before HLS implementation.

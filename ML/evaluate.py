"""Evaluate a selected FP32 checkpoint on the official held-out MNIST test set."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch import nn
from tqdm import tqdm

import config
from dataset import load_test_dataset, make_loader
from model import load_checkpoint


def plot_confusion(matrix, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    for y in range(10):
        for x in range(10):
            ax.text(x, y, str(matrix[y, x]), ha="center", va="center",
                    color="white" if matrix[y, x] > matrix.max() / 2 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit",
           ylabel="True digit", title="MNIST test confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(dataset, labels, predictions, path):
    correct = np.flatnonzero(labels == predictions)
    incorrect = np.flatnonzero(labels != predictions)
    selected = list(correct[:6]) + list(incorrect[:6])
    if len(selected) < 12:
        selected += list(correct[6:6 + (12 - len(selected))])
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, selected):
        ax.imshow(dataset.data[int(index)].numpy(), cmap="gray", vmin=0, vmax=255)
        ok = labels[index] == predictions[index]
        ax.set_title(f"#{index}: {labels[index]} -> {predictions[index]}",
                     color="green" if ok else "red", fontsize=9)
    fig.suptitle("MNIST test predictions (true -> predicted)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=config.BEST_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default=config.DEVICE)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")

    device = config.resolve_device(args.device)
    config.configure_fp32()
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    dataset = load_test_dataset(args.download)
    loader = make_loader(dataset, args.batch_size, device)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    all_labels, all_logits = [], []
    with torch.inference_mode():
        for images, labels in tqdm(loader, desc="Evaluating test set"):
            images = images.to(device, non_blocking=True)
            labels_device = labels.to(device, non_blocking=True)
            logits = model(images)
            loss_sum += criterion(logits, labels_device).item()
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.numpy())
    labels = np.concatenate(all_labels)
    logits = np.concatenate(all_logits)
    if not np.isfinite(logits).all():
        raise RuntimeError("Nonfinite test logits.")
    predictions = logits.argmax(axis=1)
    accuracy = float((predictions == labels).mean())
    matrix = confusion_matrix(labels, predictions, labels=list(range(10)))
    report = classification_report(labels, predictions, labels=list(range(10)),
                                   output_dict=True, zero_division=0)
    metrics = {
        "architecture": checkpoint["architecture"], "checkpoint": str(args.checkpoint),
        "selected_epoch": checkpoint["epoch"], "test_samples": len(labels),
        "test_loss": loss_sum / len(labels), "test_accuracy": accuracy,
        "correct": int((predictions == labels).sum()),
        "target_accuracy": config.TARGET_ACCURACY,
        "target_met": accuracy >= config.TARGET_ACCURACY,
        "classification_report": report, "confusion_matrix": matrix.tolist(),
    }
    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                          encoding="utf-8")
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label", "prediction"] + [f"logit_{i}" for i in range(10)])
        for i, (label, prediction, scores) in enumerate(zip(labels, predictions, logits)):
            writer.writerow([i, int(label), int(prediction), *map(float, scores)])
    plot_confusion(matrix, out / "confusion_matrix.png")
    plot_examples(dataset, labels, predictions, out / "prediction_examples.png")
    print(f"Selected checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test loss: {metrics['test_loss']:.4f}")
    print(f"Test accuracy: {accuracy:.2%} ({metrics['correct']}/{len(labels)})")
    print(f"Target >= {config.TARGET_ACCURACY:.0%}: "
          + ("PASS" if metrics["target_met"] else "NOT MET"))
    print(classification_report(labels, predictions, labels=list(range(10)),
                                digits=4, zero_division=0))
    print("Evaluation outputs:", out)


if __name__ == "__main__":
    main()

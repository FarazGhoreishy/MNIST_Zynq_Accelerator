"""Train the FP32 CNN and select the best validation checkpoint."""
import argparse
import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm import tqdm

import config
from dataset import load_training_datasets, make_loader
from model import ARCHITECTURE, MNISTCNN, PARAMETER_COUNT, DENSE_MAC_COUNT


def run_epoch(model, loader, criterion, device, optimizer=None, description=""):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, desc=description, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            size = labels.size(0)
            loss_sum += loss.detach().item() * size
            correct += (logits.detach().argmax(dim=1) == labels).sum().item()
            total += size
    if not total:
        raise ValueError("Empty data loader.")
    return loss_sum / total, correct / total


def save_history(history):
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (config.OUTPUT_DIR / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, allow_nan=False)
    with (config.OUTPUT_DIR / "training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def plot_history(history):
    epochs = [row["epoch"] for row in history]
    for metric, ylabel in (("loss", "Cross-entropy loss"), ("accuracy", "Accuracy (%)")):
        scale = 100 if metric == "accuracy" else 1
        fig, ax = plt.subplots(figsize=(7, 4))
        for split in ("train", "val"):
            ax.plot(epochs, [row[f"{split}_{metric}"] * scale for row in history],
                    marker="o", label=split.capitalize())
        ax.set(xlabel="Epoch", ylabel=ylabel, title=f"MNIST {metric}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(config.OUTPUT_DIR / f"training_{metric}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default=config.DEVICE)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.lr < float("inf")):
        parser.error("epochs, batch size and learning rate must be positive and finite")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")

    device = config.resolve_device(args.device)
    config.configure_fp32()
    config.seed_everything(args.seed)
    train_set, val_set = load_training_datasets(args.download)
    train_loader = make_loader(train_set, args.batch_size, device, shuffle=True, seed=args.seed)
    val_loader = make_loader(val_set, args.batch_size, device)
    model = MNISTCNN().to(device)
    count = sum(p.numel() for p in model.parameters())
    if count != PARAMETER_COUNT:
        raise RuntimeError(f"Unexpected parameter count: {count}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    settings = {
        "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "seed": args.seed, "split_seed": config.SPLIT_SEED,
        "train_size": len(train_set), "val_size": len(val_set),
        "optimizer": "Adam", "loss": "CrossEntropyLoss",
        "precision": "FP32", "input": "NCHW float32 pixels / 255",
        "device": str(device), "torch_version": str(torch.__version__),
    }
    print(model)
    print(f"Device: {device} | Parameters: {count:,} | Dense MACs/image: {DENSE_MAC_COUNT:,}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    print(f"Train/validation: {len(train_set):,}/{len(val_set):,}")
    print("Output checkpoint:", config.BEST_CHECKPOINT)
    history = []
    best_key = (-1.0, float("-inf"))
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer,
                                          f"Epoch {epoch}/{args.epochs} train")
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device,
                                      description=f"Epoch {epoch}/{args.epochs} val")
        elapsed = time.perf_counter() - start
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
               "val_loss": val_loss, "val_accuracy": val_acc, "seconds": elapsed}
        history.append(row)
        save_history(history)
        # Prefer higher accuracy; break equal-accuracy ties with lower loss.
        key = (val_acc, -val_loss)
        improved = key > best_key
        if improved:
            best_key, best_epoch = key, epoch
            checkpoint = {
                "architecture": ARCHITECTURE, "epoch": epoch,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "val_accuracy": val_acc, "val_loss": val_loss, "training_config": settings,
            }
            temporary = config.BEST_CHECKPOINT.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(config.BEST_CHECKPOINT)
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | "
              f"train loss {train_loss:.4f}, acc {train_acc:.2%} | "
              f"val loss {val_loss:.4f}, acc {val_acc:.2%} | {elapsed:.1f}s"
              + (" | best saved" if improved else ""), flush=True)

    plot_history(history)
    print(f"Best epoch: {best_epoch}; validation accuracy: {best_key[0]:.2%}")
    print("Training finished. Run python ML/evaluate.py for the held-out test set.")


if __name__ == "__main__":
    main()

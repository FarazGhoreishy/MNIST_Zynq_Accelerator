"""Classify one official MNIST test image by its zero-based dataset index."""
import argparse
from pathlib import Path

from PIL import Image
import torch

import config
from dataset import load_test_dataset
from model import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, default=config.BEST_CHECKPOINT)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default=config.DEVICE)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    device = config.resolve_device(args.device)
    config.configure_fp32()
    dataset = load_test_dataset(args.download)
    if not 0 <= args.index < len(dataset):
        parser.error(f"index must be between 0 and {len(dataset) - 1}")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    image, label = dataset[args.index]
    with torch.inference_mode():
        logits = model(image.unsqueeze(0).to(device))[0].cpu()
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Nonfinite logits.")
    prediction = int(logits.argmax().item())
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Image index:      {args.index}")
    print(f"Expected digit:   {label}")
    print(f"Predicted digit:  {prediction}")
    print("Raw FP32 logits:")
    for digit, value in enumerate(logits.tolist()):
        print(f"  {digit}: {value:+.6f}")
    print("Classification:", "CORRECT" if prediction == label else "INCORRECT")
    out = config.OUTPUT_DIR / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"mnist_test_{args.index:05d}.png"
    Image.fromarray(dataset.data[args.index].numpy()).save(path)
    print("Original 28x28 grayscale image:", path)


if __name__ == "__main__":
    main()

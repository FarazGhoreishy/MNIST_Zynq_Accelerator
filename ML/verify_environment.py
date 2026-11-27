"""M0 smoke test: run from any working directory using the project Python."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import torch
import torch.nn as nn
from torchvision import datasets, transforms


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true",
                        help="Download MNIST if it is not already available.")
    args = parser.parse_args()

    print("Python:", sys.version.split()[0])
    print("Interpreter:", sys.executable)
    for package in ("torch", "torchvision", "numpy", "Pillow",
                    "matplotlib", "scikit-learn", "tqdm"):
        print(f"{package}: {version(package)}")
    print("CUDA build:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    require(torch.cuda.is_available(), "CUDA unavailable; check NVIDIA GPU access.")
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(device))
    print("Compute capability:", torch.cuda.get_device_capability(device))
    print("cuDNN:", torch.backends.cudnn.version())

    torch.manual_seed(42)
    a = torch.randn(2048, 2048, device=device)
    c = a @ a
    torch.cuda.synchronize()
    require(c.is_cuda and torch.isfinite(c).all().item(), "GPU matmul failed.")
    print("GPU matrix multiplication: PASS")

    model = nn.Conv2d(1, 8, kernel_size=3, padding=1).to(device)
    x = torch.randn(64, 1, 28, 28, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    previous_weight = model.weight.detach().clone()
    optimizer.zero_grad()
    y = model(x)
    loss = y.square().mean()
    loss.backward()
    require(model.weight.grad is not None and
            torch.isfinite(model.weight.grad).all().item(), "Invalid gradient.")
    optimizer.step()
    torch.cuda.synchronize()
    require(y.shape == (64, 8, 28, 28) and y.is_cuda, "Invalid CNN output.")
    require(torch.isfinite(loss).item(), "Nonfinite loss.")
    require(not torch.equal(previous_weight, model.weight.detach()),
            "Optimizer did not update the weights.")
    print("GPU CNN forward/backward/optimizer: PASS")

    root = Path(__file__).resolve().parent / "data"
    transform = transforms.ToTensor()
    train = datasets.MNIST(root=str(root), train=True,
                           download=args.download, transform=transform)
    test = datasets.MNIST(root=str(root), train=False,
                          download=args.download, transform=transform)
    require(len(train) == 60000 and len(test) == 10000,
            "Unexpected dataset sizes.")
    for split in (train, test):
        image, label = split[0]
        require(image.shape == (1, 28, 28) and image.dtype == torch.float32,
                "Unexpected image format.")
        require(0 <= image.min().item() <= image.max().item() <= 1,
                "Unexpected image range.")
        require(0 <= label <= 9, "Invalid label.")
    print(f"MNIST dataset: PASS ({len(train)} train / {len(test)} test)")
    print("M0 ML environment: PASS")


if __name__ == "__main__":
    main()

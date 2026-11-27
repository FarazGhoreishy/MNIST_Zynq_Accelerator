"""Offline CPU unit tests; run: python -m unittest discover -s ML -p "test_*.py"."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import TensorDataset

from dataset import split_training_dataset
from model import ARCHITECTURE, MNISTCNN, PARAMETER_COUNT, load_checkpoint


class ModelTests(unittest.TestCase):
    def test_dimensions_and_parameters(self):
        model = MNISTCNN()
        x = torch.zeros(2, 1, 28, 28)
        x = model.relu1(model.conv1(x))
        self.assertEqual(tuple(x.shape), (2, 8, 28, 28))
        x = model.pool1(x)
        self.assertEqual(tuple(x.shape), (2, 8, 14, 14))
        x = model.relu2(model.conv2(x))
        self.assertEqual(tuple(x.shape), (2, 16, 14, 14))
        x = model.pool2(x)
        self.assertEqual(tuple(x.shape), (2, 16, 7, 7))
        self.assertEqual(tuple(model.flatten(x).shape), (2, 784))
        self.assertEqual(tuple(model(torch.zeros(2, 1, 28, 28)).shape), (2, 10))
        self.assertEqual(sum(p.numel() for p in model.parameters()), PARAMETER_COUNT)
        self.assertEqual(PARAMETER_COUNT, 9098)

    def test_training_step(self):
        torch.manual_seed(42)
        model = MNISTCNN()
        before = model.conv1.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.zero_grad()
        loss = nn.CrossEntropyLoss()(model(torch.rand(4, 1, 28, 28)), torch.arange(4))
        loss.backward()
        self.assertTrue(torch.isfinite(model.conv1.weight.grad).all().item())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.conv1.weight))

    def test_checkpoint_round_trip(self):
        model = MNISTCNN().eval()
        x = torch.rand(2, 1, 28, 28)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"
            torch.save({"architecture": ARCHITECTURE, "epoch": 1,
                        "model_state_dict": model.state_dict()}, path)
            restored, checkpoint = load_checkpoint(path, torch.device("cpu"))
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertFalse(restored.training)
            with torch.inference_mode():
                torch.testing.assert_close(restored(x), model(x), rtol=0, atol=0)

    def test_fixed_disjoint_split(self):
        dataset = TensorDataset(torch.arange(60000))
        train, val = split_training_dataset(dataset)
        train2, val2 = split_training_dataset(dataset)
        self.assertEqual((len(train), len(val)), (55000, 5000))
        self.assertEqual(train.indices, train2.indices)
        self.assertEqual(val.indices, val2.indices)
        self.assertFalse(set(train.indices).intersection(val.indices))
        self.assertEqual(len(set(train.indices).union(val.indices)), 60000)


if __name__ == "__main__":
    unittest.main()

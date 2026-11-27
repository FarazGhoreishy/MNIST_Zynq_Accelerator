# M0 — Machine-learning environment

## Verified baseline

Reported from the development laptop on 2026-11-27:

| Component | Version / result |
| --- | --- |
| OS | Windows 11 |
| Python | 3.12.10, 64-bit |
| PyTorch | 2.15.0+cu132 |
| TorchVision | 0.29.2+cu132 |
| CUDA build | 13.2 |
| NVIDIA driver | 621.40 (initial driver report) |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GiB |
| Compute capability | 8.6 |
| cuDNN | 92600 (reported integer version) |
| pip check | No broken requirements found |
| CNN training smoke test | PASS; GPU convolution, backward pass and Adam step |
| Reusable environment script | PASS; GPU matrix multiplication, CNN gradient and weight update, MNIST train/test checks |
| MNIST | 60,000 train / 10,000 test; FP32 1 x 28 x 28 tensors in [0, 1] |
| Git exclusions | PASS for .venv and downloaded MNIST |

CUDA was initially unavailable and the discrete GPU was not operational in Windows.
The user resolved that issue; the exact recovery procedure was not reported.
No PyTorch reinstall is known to have been needed.

## Setup (PowerShell, repository root)

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip check
python ML/verify_environment.py --download
```

Use the process-scoped policy only if activation is blocked. Alternatively, run
` .\.venv\Scripts\python.exe ` directly without activation.
A compatible NVIDIA driver is required. A standalone CUDA Toolkit is not needed
for these prebuilt PyTorch wheels.

The requirements file pins all direct dependencies. The complete reported
`pip freeze` snapshot is stored in `requirements-lock.txt`; install with
`python -m pip install -r requirements-lock.txt` to recreate the package
versions on the same Windows/Python/CUDA platform. A clean reinstall from
the lock has not yet been independently tested.

## Repeatable checks

```powershell
python ML/verify_environment.py
git status --short
git check-ignore .venv/pyvenv.cfg
git check-ignore ML/data/MNIST/raw/train-images-idx3-ubyte
```

The user subsequently ran `python ML/verify_environment.py` successfully on
the Windows development laptop. Both GPU matrix multiplication and the CNN
forward/backward/optimizer checks passed, including actual weight updates.
The full M0 ML verification is complete.

## Scope

The ML environment is operational based on the reported successful tests.
Vivado/Vitis 2024.1, JTAG/UART and physical board bring-up will be verified
before hardware development. Full CNN training belongs to M1.

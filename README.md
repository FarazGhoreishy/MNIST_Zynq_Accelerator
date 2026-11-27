# MNIST Zynq Accelerator

An educational CNN inference accelerator project for the **ALINX AX7Z020B (Xilinx Zynq-7020 / XC7Z020)**.

The model is trained and evaluated on a Windows laptop using PyTorch and an NVIDIA RTX 3060. The inference accelerator is developed in Vitis HLS and integrated with the Zynq Processing System in Vivado/Vitis 2024.1.

## Initial system

- Dataset: MNIST (28 × 28 grayscale images, 10 classes)
- Initial network: compact two-convolution CNN
- Initial inference arithmetic (M2 target): signed INT8 weights, unsigned 8-bit inputs/ReLU activations, INT32 accumulation
- Weight storage: compile-time parameters embedded in PL-local memory (BRAM where inferred)
- PS-PL control: AXI4-Lite
- Accelerator DDR access: HLS AXI master connected through a Zynq HP port
- First software target: bare-metal ARM application
- Initial host link: UART; Ethernet/lwIP is a possible subsequent bare-metal interface
- Later software target: Linux application and accelerator driver

## Development flow

1. Train and evaluate the floating-point CNN.
2. Quantize the model and validate an integer software reference.
3. Export parameters for the HLS implementation.
4. Implement and verify the CNN accelerator in Vitis HLS.
5. Integrate the accelerator with the Zynq PS in Vivado.
6. Run inference from a bare-metal PS application.
7. Add Linux-based image loading and inference.
8. Measure and optimize accuracy, latency, throughput and FPGA resource usage.

## Repository layout

- `ML/` — PyTorch model, training, evaluation, quantization and export.
- `HLS/` — synthesizable accelerator source, testbench, weights and scripts.
- `Vivado/` — block-design Tcl, constraints and build scripts.
- `Software/Baremetal/` — standalone ARM application and host communication.
- `Software/Linux/` — future Linux driver and user-space application.
- `Verification/` — test vectors, golden results and reports.
- `Documentation/` — architecture and bring-up notes.

## Build artifacts and datasets

Downloaded MNIST data, training checkpoints, generated Vivado/Vitis projects, bitstreams, hardware exports and compiled binaries are intentionally excluded from Git. Keep reproducible source files, scripts, small test vectors and relevant documentation under version control.

## Current status

M0 (ML environment): **passed**, including the reusable GPU verification script. See [M0 verification and setup](Documentation/M0_ML_Environment.md). M1 (FP32 CNN): **passed**, epoch-7 checkpoint, 98.46% validation accuracy and 98.42% held-out test accuracy. See [M1 results](Documentation/M1_Results.md). See [M1 CNN specification](Documentation/M1_FP32_CNN.md). Hardware environment verification is deferred until the hardware development phase.

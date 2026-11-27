# Vitis HLS Accelerator

This directory contains the synthesizable CNN accelerator IP and its verification environment.

- `src/` — top-level HLS function and CNN compute modules.
- `testbench/` — C/C++ testbench and test vectors.
- `weights/` — exported model parameters. Commit generated source headers used by the hardware build.
- `scripts/` — HLS Tcl scripts for C simulation, synthesis and RTL co-simulation.

Use `HLS/build/` for generated HLS projects and solutions; generated build products are ignored by Git.

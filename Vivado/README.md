# Vivado Hardware Integration

This directory contains the reproducible Zynq PS-PL integration.

- `block_design/` — Tcl scripts to create and configure the Zynq processing system, AXI interconnects and CNN accelerator.
- `constraints/` — board-level XDC constraints when required.
- `scripts/` — project creation, implementation and export scripts.

Generated Vivado projects, runs, bitstreams and hardware handoff files belong under `Vivado/build/` and are excluded from Git. Keep source Tcl and XDC files under version control.

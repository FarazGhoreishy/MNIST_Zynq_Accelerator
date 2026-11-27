# Linux PS Software

Future Linux-based interface to the same CNN accelerator hardware.

Planned components:

- `driver/` — Linux platform driver and DMA-safe buffer management.
- `application/` — user-space MNIST inference command-line application.

The application will load MNIST images from the SD-card filesystem, submit buffers to the accelerator and display the predicted digit and ten output logits. Linux integration follows successful bare-metal inference.

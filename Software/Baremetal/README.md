# Bare-metal PS Application

Standalone ARM Cortex-A9 application developed with Vitis 2024.1.

Initial milestones:

1. Configure the HLS accelerator through AXI4-Lite.
2. Place an input image and output buffer in DDR.
3. Handle cache maintenance and accelerator completion.
4. Validate inference using a compiled-in MNIST image.
5. Add UART host-to-board image transfer and return the prediction/logits.
6. Consider Ethernet using lwIP after the UART path is stable.

Keep application source and build scripts here. Put generated Vitis workspace/build products in ignored build directories.

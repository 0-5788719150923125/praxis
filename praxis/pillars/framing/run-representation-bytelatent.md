---
# Run clause for the input-representation bullet: a ByteLatent encoder
# without the Abstractinator's quantizer.
tags: [run-representation]
requires:
  codec_mode: [byte_latent]
  uses_abstractinator: [false]
---

This run reads bytes through ByteLatent patching, a bottleneck that selects
which correlations survive aggressive dimensionality reduction.

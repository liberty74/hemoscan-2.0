# HemoAtlas backbone: DinoBloom-S

HemoAtlas (HemoScan's atlas of confirmed reference cells) computes cell features
with **DinoBloom-S**, used unchanged:

- Koch V., Wagner S. J., Kazeminia S., et al. *DinoBloom: A Foundation Model for
  Generalizable Cell Embeddings in Hematology.* MICCAI 2024. arXiv:2404.05022.
- Weights: https://huggingface.co/MarrLab/DinoBloom, revision
  `e025b6824330fc57b3b9dfe1f66ec5141c1bc4ff`, file `pytorch_model_s.bin`,
  SHA-256 `76d40c40ef74867e507783f3d5d341b5d0d65a7efc40b03d526795f07882367d`.
- License: Apache License 2.0 (`LICENSE` in this folder).

Changes made by HemoScan: none to the weights. The network is re-implemented in
`src/hemoscan/atlas/backbone.py` so that the published checkpoint loads with
`strict=True` and no code is downloaded at run time. The reference atlas, the
unknown-object threshold, the test sets and the product integration are
HemoScan's own work (plan section 15.1).

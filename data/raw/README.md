# Source datasets

This directory is for the original, immutable datasets. Do not edit labels or
images in place; derived copies belong in `data/interim/` or `data/processed/`.

Expected folders:

```text
data/raw/
├── bccd/
├── rbc_morphology/
├── c_nmc_leukemia/
└── sickle_cell/
```

The current Step-1 validator still recognizes the supplied folders while they
remain in the repository root. Move them here only when you are ready; moving,
rather than copying, avoids keeping duplicate multi-gigabyte datasets.

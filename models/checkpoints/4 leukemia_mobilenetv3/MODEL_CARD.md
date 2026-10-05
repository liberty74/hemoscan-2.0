# C-NMC ALL versus HEM MobileNetV3 Small

Status: research-only cell-image classifier. It is not a clinical diagnostic device and must not be used as the sole basis for diagnosing acute leukaemia.

## Training data

- Raw C-NMC images hashed: 10,661.
- Exact SHA-256 duplicate groups: 104; 104 redundant files filtered while keeping one deterministic representative per group.
- Of these groups, 94 crossed the supplied folds and 10 were within a single fold.
- Clean data: 10,557 images (`all`: 7,180; `hem`: 3,377).
- New image-level stratified split: train 8,445, validation 1,055, test 1,057.

The training sampler balances ALL and HEM draws. Validation and test data retain their natural class ratio and report macro-F1.

## Model and internal result

- Architecture: MobileNetV3 Small, ImageNet initialization, 128×128 RGB input.
- Classes: `all` (C-NMC ALL-labelled cells) and `hem` (C-NMC HEM-labelled cells).
- Best validation macro-F1: 0.8751 at epoch 4.
- Test accuracy: 0.9007; test macro-F1: 0.8835.
- Test confusion matrix (true rows / predicted columns, `all`, `hem`): `[[679, 39], [66, 273]]`.

For a triage workflow, 39 of 718 ALL-labelled test cells were predicted as HEM (ALL recall 0.9457). This error profile is unacceptable for autonomous diagnosis. Before any clinical use, evaluate patient/slide-disjoint external data, establish a pathologist-reviewed operating threshold, uncertainty handling, and a mandatory human review pathway.

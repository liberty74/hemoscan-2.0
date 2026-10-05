# RBC deep-learning classifiers

## Model 2: shape classifier

`prepare_rbc_classification_dataset.py` creates individual-cell crops with a
source-field-aware split. It uses BCCD RBC rectangles plus Hough-circle crops
from `Negative/Clear` fields as weak `normal` labels; the latter keep part of
the normal class in the same microscope domain as sickle images.
For sickle cells it compares each `Positive/Labelled` image with its paired
`Positive/Unlabelled` version, recovers only the drawn annotation rectangles,
and crops the clean image at those locations. This avoids assigning the sickle
label to every cell in a positive smear. The default `annotation` crop mode
uses these expert rectangles directly: the BCCD-trained YOLO detector currently
has strong domain shift on this microscope. `--sickle-crop-mode yolo` remains
available after detector adaptation.

`train_rbc_classifier_nn.py` fine-tunes pretrained MobileNetV3-small and saves
a portable PyTorch checkpoint (`best.pt`) with class names, normalization, image
size, and model state.

## Label limitations

No ovalocyte-labelled images are in the supplied datasets. The preparation
script therefore creates a valid binary `normal`/`sickle` dataset by default;
it deliberately does **not** fabricate an `oval` class. Supply an independently
labelled, pre-cropped ovalocyte dataset using `--oval-source` and rebuild before
training a three-class model.

Similarly, the supplied data contain no cell-level ground truth for
`hypochromic`, `microcytic`, iron-deficiency anemia, or thalassemia. A Model 3
classifier must use a separately labelled dataset with those target classes.
OpenCV-derived pseudo-labels are not acceptable clinical ground truth.

## Commands

```powershell
python scripts\prepare_rbc_classification_dataset.py
python scripts\train_rbc_classifier_nn.py
```

When a validated ovalocyte dataset is available:

```powershell
python scripts\prepare_rbc_classification_dataset.py `
  --oval-source data\raw\rbc_oval `
  --overwrite

python scripts\train_rbc_classifier_nn.py --overwrite
```

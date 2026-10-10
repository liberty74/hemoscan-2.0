# RBC shape MobileNetV3 Small — normal vs oval baseline

Status: research-only baseline. It must not be used to diagnose hereditary elliptocytosis, spherocytosis, anaemia, or any other condition.

The checkpoint `best.pt` is a MobileNetV3 Small classifier with `normal` and `oval` classes, 128×128 input and ImageNet normalization. It was trained on the generated 70/15/15 source-image-disjoint dataset.

Internal test result: macro-F1 1.0000 and accuracy 1.0000 (332 crops; confusion matrix `[[166, 0], [0, 166]]`). This is an internal benchmark only.

Critical limitation: every normal crop originates from BCCD colour microscopy images, while every oval crop originates from the separate Roboflow Elliptocytes export. Visual inspection shows a strong source-domain difference. The score can therefore include shortcut learning of background, colour, rendering or resolution instead of cell shape.

Before any morphology claim, collect normal and elliptocyte cells from the same microscope/preprocessing pipeline, split by patient/slide (not crop), and evaluate an unseen external laboratory dataset with sensitivity, specificity, confidence intervals and pathologist review.

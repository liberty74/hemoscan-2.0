# Platelet one-class anomaly CNN

Status: research-only appearance model. It is not a supervised normal-versus-aggregate classifier and cannot diagnose thrombocytopenia, thrombosis, or bleeding risk.

## Why this is a one-class model

BCCD contains 361 bounding boxes labelled only `Platelets`. It has no ground-truth labels for normal morphology, aggregation, activation, platelet count per microlitre, or a clinical outcome. The checkpoint is therefore a compact convolutional autoencoder trained to reconstruct BCCD reference crops. A reconstruction error above the stored threshold means only that a crop differs from that reference distribution.

## Data and training

- Crop size: 64×64 RGB with 25% box padding.
- Source-image-disjoint split: train 288, validation 38, test 35.
- GPU: NVIDIA GeForce GTX 1650; batch size 32; workers 0.
- Best epoch: 29; validation reconstruction MSE: 0.00130954.
- Threshold: validation reconstruction-error percentile 99 = 0.00390946.
- On the held-out BCCD reference test split, 3 of 35 crops exceeded the threshold (8.57%). With no abnormal labels, sensitivity, specificity, precision, recall, F1, and aggregate-detection accuracy cannot be calculated.

The companion inference script uses YOLO to count detections and reports `count / image area` as detections per megapixel. If microscope scale is supplied, it can also report detections per mm². Neither value is interchangeable with a calibrated CBC platelet count (`PLT/µL`).

Before clinical use, obtain pathologist-labelled normal/aggregate platelet crops, slide/patient-disjoint external data, microscope calibration, and paired laboratory platelet counts.

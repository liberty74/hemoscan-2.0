# AneRBC-II Anemic versus Healthy MobileNetV3 Small

Status: research-only multi-cell image-patch classifier. It is not a validated single-RBC classifier and must not be used as the sole basis for diagnosing anaemia.

## Data preparation

- Source: AneRBC-II `RGB_segmented` folders.
- Source images: 6,000 Anemic and 6,000 Healthy PNG files; all decode successfully at 306×320 RGB.
- Exact raw SHA-256 duplicates: 0; normalized 128×128 pixel duplicates: 0.
- Every AneRBC-I image was divided into twelve AneRBC-II tiles (`xxxx_01` through `xxxx_12`). Splitting was performed by class-specific four-digit parent ID, so all twelve related tiles remain in one partition.
- Balanced split: train 4,800+4,800, validation 600+600, test 600+600.
- Preprocessing: aspect-ratio-preserving white letterbox padding and Lanczos resize to 128×128 RGB PNG.

## Model and internal evaluation

- Architecture: MobileNetV3 Small with ImageNet initialization.
- Best validation macro-F1: 0.8757 at epoch 5.
- Early stopping: epoch 9 with patience 4.
- Test accuracy: 0.8467; test macro-F1: 0.8446.
- Test confusion matrix (true rows / predicted columns, `Anemic`, `Healthy`): `[[438, 162], [22, 578]]`.
- Anemic precision 0.9522, recall 0.7300, F1 0.8264.
- Healthy precision 0.7811, recall 0.9633, F1 0.8627.

The 162/600 Anemic patches predicted as Healthy are clinically important false negatives. The model must not produce an autonomous green/normal verdict.

## Scope limitation

`RGB_segmented` files are 306×320 patches containing many red blood cells. Their labels are inherited from the parent image/report; they are not expert labels for every individual cell. Applying this checkpoint directly to single-cell YOLO crops would be a distribution and sample-unit mismatch. Such integration requires a separately prepared and externally validated single-cell dataset.

Clinical anaemia assessment still requires CBC indices (including haemoglobin, MCV/MCH/MCHC where appropriate), specimen quality control, patient context, and professional review.

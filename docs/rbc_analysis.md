# RBC geometry and colour analysis

This module is an image-analysis prototype, not a diagnostic device. Its pixel
measurements depend on microscope magnification, staining, camera white balance,
focus, and the detector's crop quality. It must be calibrated and clinically
validated for each intended use.

## Geometric features

For an RBC contour with area `A` and perimeter `P`:

```text
circularity = 4πA / P²
equivalent diameter (px) = 2√(A / π)
aspect ratio = fitted ellipse major axis / minor axis
solidity = contour area / convex-hull area
```

Circularity is close to 1 for a clean circle; elongation raises aspect ratio.
These are image features only: a round, low-pallor signal is not proof of
spherocytosis, and oval-form signals are not proof of an inherited disorder.

## Central pallor and hypochromia signal

OpenCV forms an RBC mask inside a YOLO-derived crop. A distance transform splits
the mask into a central zone and a rim. In CIE Lab space, the module calculates:

```text
pallor contrast = median(L* center) − median(L* rim)
pallor fraction = share of centre pixels with L* ≥ rim L* + 8
```

Higher values can be compatible with a larger/brighter central pallor. They are
compared to a robust image-space normal baseline using
`z = (x − median) / (1.4826 × MAD)`.

## Research flags

- `oval_form_signal`: aspect ratio ≥ 1.25 *and* at least 2.5 robust standard
  deviations above the calibrated reference. This dual threshold avoids
  labelling normal pixel-level variation as an oval-cell signal.
- `round_low_pallor_signal`: high circularity plus unusually low central pallor.
- `microcytosis_signal`: equivalent diameter is at least 2.5 robust standard
  deviations below the calibrated reference median.
- `hypochromia_signal`: central-pallor measurements are at least 2.5 robust
  standard deviations above the reference.

The script emits the smear-level `microcytic_hypochromic_pattern` only when at
least 30 quality-usable RBC regions are available and 20% meet both signals.
This pattern cannot distinguish iron deficiency from thalassemia; it requires
CBC indices, iron studies, haemoglobin electrophoresis, and qualified review.

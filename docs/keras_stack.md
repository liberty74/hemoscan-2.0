# HemoScan AI: TensorFlow/Keras stack (#8–#14)

## GPU environment on a Windows workstation

The existing `.venv-1` is a **native Windows Python 3.12** environment. Modern
TensorFlow does not provide native-Windows CUDA support: TensorFlow 2.10 was the
last native-Windows GPU release, and it requires Python 3.7–3.10, CUDA 11.2 and
cuDNN 8.1. Do not install current TensorFlow into `.venv-1` expecting GPU use.

The supported route is WSL2. From an elevated PowerShell, install/update WSL if
needed:

```powershell
wsl --install -d Ubuntu
wsl --update
```

Then, in the Ubuntu/WSL shell:

```bash
cd /mnt/c/Users/admin/Desktop/HemoScan_AI
python3 -m venv ~/.venvs/hemoscan-keras
source ~/.venvs/hemoscan-keras/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-keras-wsl.txt
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

The last command must show at least one GPU. `tensorflow[and-cuda]==2.19.0` is
pinned because the project's Ultralytics 8.4.95 TensorFlow exporter requires
TensorFlow <=2.19 on Python 3.12.

Official references:

- https://www.tensorflow.org/install/pip
- https://docs.ultralytics.com/modes/export/

## Output layout

- Models: `models/checkpoints_keras/<model_name>/`
- Evaluation: `reports/evaluation_keras/<model_name>/`
- Reusable decoded-image cache: `.cache/keras/<model_name>/`

Classifiers save `best.keras`, `metadata.json`, training history, per-class test
metrics, a confusion matrix and individual test predictions. YOLO is exported
as `8_yolo_detector/saved_model/`, because TensorFlow SavedModel is a directory
format and is not a native Keras `.keras` archive.

## Run order (inside WSL)

```bash
source ~/.venvs/hemoscan-keras/bin/activate
cd /mnt/c/Users/admin/Desktop/HemoScan_AI

python scripts/export_yolo_keras.py
python scripts/train_sickle_keras.py
python scripts/train_oval_keras.py
python scripts/train_anemia_keras.py
python scripts/train_leukemia_keras.py
python scripts/train_wbc_formula_keras.py
python scripts/train_platelet_ae_keras.py
```

Use `--overwrite` only when intentionally replacing an existing run. The
DenseNet121 leukemia model defaults to batch 16; other classifiers default to
batch 32 for a 4 GB GTX 1650. If memory is exhausted, halve `--batch-size`.

The same commands can be started from PowerShell without entering an
interactive WSL shell, for example:

```powershell
wsl bash -lc "source ~/.venvs/hemoscan-keras/bin/activate && cd /mnt/c/Users/admin/Desktop/HemoScan_AI && python scripts/train_sickle_keras.py"
```

## Model #11 on native Windows CPU

Model #11 is the binary Keras mirror of PyTorch model #3. It expects the
existing `train/val/test/{Anemic,Healthy}` directories, uses MobileNetV3Small,
two softmax outputs and BinaryCrossentropy, and defaults to CPU execution.

Install the native-Windows CPU TensorFlow package into `.venv-1` and run:

```powershell
.\.venv-1\Scripts\python.exe -m pip install "tensorflow==2.19.0" "numpy>=1.26,<2.0"
.\.venv-1\Scripts\python.exe scripts\train_anemia_keras.py
```

The best checkpoint is written to
`models/checkpoints_keras/11_anemia_keras/best.keras`. Use `--overwrite` only
when intentionally replacing a previous run.

## Object-oriented Keras Supervisor

The seven-model inference stack is exposed only through
`KerasSupervisorPipeline` in `scripts/keras_supervisor_pipeline.py`. The CLI
uses that same class:

```powershell
.\.venv-1\Scripts\python.exe scripts\keras_supervisor_pipeline.py `
  "C:\path\to\smear.jpg" --device cpu
```

Reports are written to `reports/pipeline_keras/` as timestamped JSON files,
with a text summary and an annotated image. The JSON schema always has the
three top-level blocks `metadata`, `cells_analysis`, and `summary`.

The Supervisor validates checkpoint hashes, fixed class order, SavedModel
signature and the full YOLO file inventory before inference. It follows the
actual checkpoint-native preprocessing contracts: models #9-#13 currently use
128x128 RGB float32 in `[0,255]` with preprocessing embedded in the archives;
YOLO #8 uses 640x640 letterbox RGB `[0,1]`; model #14 uses 64x64 RGB `[0,1]`.
Using a generic 224x224/[0,1] transform for #9-#13 would be incompatible with
the trained models.

### Self-contained detailed HTML

Create an interactive detailed report from the newest Keras Supervisor JSON:

```powershell
.\.venv-1\Scripts\python.exe scripts\generate_keras_detail_report.py
```

Or select a particular report and original image explicitly:

```powershell
.\.venv-1\Scripts\python.exe scripts\generate_keras_detail_report.py `
  reports\pipeline_keras\my_run.json `
  --image "C:\path\to\original_smear.jpg"
```

The generated `*_detail.html` is fully self-contained: the annotated overview
and every bbox crop are embedded as base64 data URIs. It has no Tailwind CDN or
other network dependency; a precompiled Tailwind-style utility subset, CSP,
filters, search and the image modal are embedded directly in the document.
The source image SHA-256 must match `metadata.input.sha256` unless the explicit
`--allow-image-mismatch` escape hatch is supplied.

## Platelet limitation

The actual prepared path is `data/processed/platelets_anomaly/`, not
`data/processed/platelets/`. BCCD provides only a `Platelets` object label and
does not label healthy versus aggregated platelets. Model #14 is therefore a
one-class **reference-distribution outlier detector**. Its validation-MSE
threshold is not an aggregation probability or a clinical bleeding-risk test.

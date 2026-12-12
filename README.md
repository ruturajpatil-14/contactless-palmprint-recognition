# Contactless Palmprint Recognition

This repository reconstructs a contactless palmprint recognition academic project as a local, consent-based Python prototype. It will compare VGG16, ResNet18 and MobileNetV2 on the Tongji benchmark and demonstrate claimed-identity verification locally.

- [Project status](docs/PROJECT_STATUS.md)
- [Project plan and analysis](docs/PROJECT_PLAN.md)
- [Pipeline diagrams](docs/ARCHITECTURE.md)
- [Research and dataset access](docs/RESEARCH_REFERENCES.md)

Keep the original report, biometric data and all generated models private.

## Native setup

From this repository with native Python 3.11:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.config
python -m src.config --device cpu
```

The first check selects CUDA, MPS or CPU in that order. The CPU flag is available for machines or operations that need it.

## Dataset and experiment commands

Use the official **ROI Images** link and extract its two session directories to
`data/roi`. Use **Original Images** for the optional full-hand evaluation.
Extract its session directories to `data/raw/original`. The original archive
is about 4.95 GB before extraction. Keep both releases on the local machine,
cite the authors, and follow any applicable access and use conditions.
[Tongji dataset](https://cslinzhang.github.io/ContactlessPalm/)

```sh
python -m src.dataset
python -m src.train --model resnet18 --epochs 1 --batch-size 32
python -m src.evaluate --model resnet18 --batch-size 32
python -m pytest
```

Run the same training and evaluation commands with `vgg16` and `mobilenet_v2`
for the one-epoch comparison. Default training batches are smaller. Use
`--device cpu` if acceleration is unavailable. `--fine-tune` updates the full
backbone and usually needs more time and memory.

```sh
python -m src.train --model mobilenet_v2 --epochs 4 --batch-size 16 --fine-tune --lr 0.0003 \
  --output artifacts/models/mobilenet_v2_finetuned.pt
python -m src.evaluate --model mobilenet_v2 --checkpoint artifacts/models/mobilenet_v2_finetuned.pt \
  --output artifacts/finetuned_metrics
```

Checkpoints, manifests, evaluation JSON, plots, SQLite and uploaded material stay
outside version control. Model weight initialization comes from torchvision.
Open the three notebooks using the same Python environment. Keep notebook
outputs containing palm images private.

## Measured Tongji baseline

ImageNet-initialized convolutional layers were frozen for this matched, one-epoch
comparison. Identification uses 4,800 Session 2 crops from the 480 trained palm
classes. Verification uses distinct 60-palm calibration and test groups. For each
group, a single Session 1 crop enrolls each palm, and Session 2 contributes 600
genuine and 35,400 impostor scores. The pair counts include repeated uses of probes
and templates.

| Model | Train acc. | Val acc. | Test acc. | Macro precision | Macro recall | Macro F1 | FAR | FRR | EER | Model MiB | Params | MPS ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vgg16 | 0.23% | 1.56% | 0.75% | 0.61% | 0.75% | 0.23% | 20.77% | 12.50% | 16.62% | 57.1 | 14,960,928 | 16.78 |
| resnet18 | 0.47% | 2.60% | 1.46% | 0.58% | 1.46% | 0.46% | 16.10% | 13.50% | 14.64% | 43.7 | 11,422,752 | 7.20 |
| mobilenet_v2 | 8.54% | 51.15% | 19.50% | 22.25% | 19.50% | 15.28% | 21.45% | 18.00% | 19.89% | 11.1 | 2,838,752 | 16.34 |

MobileNetV2 led this frozen-head identification comparison. ResNet18 had the
lowest verification EER here. Test EER summarizes a ROC crossing. FAR and FRR
come from a fixed threshold selected on calibration palms. The reported latency
is a warm single-image embedding median measured on this Mac.

The original report lists 78.38% VGG16, 99.25% ResNet18 and 99.27% MobileNetV2
from results that match Jia et al.'s separate-session table. It also lists
FAR 0.030, FRR 0.037 and threshold 286.0596 at β = 50, which match Ali et
al.'s 2DLPP Euclidean experiment. These reference values concern different
training settings, feature representations and evaluation protocols. They
do not set the reconstructed acceptance rules. [CNN benchmark](https://link.springer.com/content/pdf/10.1007/s11633-020-1257-9.pdf) · [Threshold experiment](https://online.bamu.ac.in/naac_ssr/file_upload/28_27553_2588.pdf#page=9)

### Fine-tuned MobileNetV2

The separate four-epoch run achieved **67.85%** identification
accuracy on Session 2, with **99.58%** on the Session 1 validation
set. The later-session drop measures a real generalization gap under this
protocol. At the cosine threshold of 0.49987, held-out verification
gave **14.88% FAR**, **3.83% FRR**, and **8.00% EER**.
This is the default model recommendation for aligned ROI experiments in this
repository. ResNet18 remains a faster baseline on this Mac. The app lists the
fine-tuned checkpoint as `mobilenet_v2_finetuned`.

## Run the local app

```sh
python -m streamlit run app/streamlit_app.py
```

The server listens on `127.0.0.1:8501`. Use a consenting participant's image,
a study alias, and the same model and capture route for enrollment and verification.
The app displays the calibrated threshold and accepts only a measurement that
meets it. Choose **Palm enrollment → Delete local templates** to delete one
alias and side or remove every enrollment. An aligned crop should show the palm
texture in a square at least 96 pixels on each side.

![Local application home](docs/app-preview.png)

For full-hand upload and camera capture, install the pinned model bundle, then
calibrate the selected CNN using the original Tongji captures. Camera framing
preview is available while calibration is pending.

```sh
mkdir -p artifacts/models
curl -fL https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
  -o artifacts/models/hand_landmarker.task
python -m src.capture_eval --model resnet18
```

Both local releases were verified. The original archive contains 12,000
readable 800 × 600 TIFF captures. The ROI release contains the corresponding
12,000 128 × 128 BMP crops. Each release has two sessions and 600 palms, with
zero corrupt or duplicate images in its scan.

### Measured full-hand capture

MediaPipe aligned enough test images to enroll **45 of 60** palms and score
**390 of 600** planned genuine probe attempts for each model. The remaining
attempts failed acquisition or lacked an acquired enrollment. The matching
metrics below use the scored trials only.

| Model | FAR | FRR | EER |
| --- | ---: | ---: | ---: |
| Frozen ResNet18 | 18.12% | 13.33% | 15.46% |
| Fine-tuned MobileNetV2 | 19.03% | 16.41% | 17.69% |

ResNet18 had the lower capture EER among these two runs. Uploaded TIFF capture
was exercised in the browser. The physical webcam remains untested. Both
capture calibrations apply to the controlled Tongji dataset, and the camera
path uses the same crop and score logic.

The separate ROI-LAnet landmark model and TPS warp are available as study
code. A trained ROI-LAnet checkpoint and compatible landmark annotations
are still needed to validate that detector.

## Optional local experiment tracking

```sh
python -m pip install mlflow==3.18.1
python -m src.track --model resnet18
mlflow ui --backend-store-uri sqlite:///artifacts/experiments/mlflow.db --host 127.0.0.1
```

The optional importer records experiment parameters, epoch curves, test metrics,
plots and a checkpoint under `artifacts/experiments`. It uses a local SQLite
store. [MLflow](https://mlflow.org/docs/latest/)

## Limitations and attribution

The data release gives palm IDs and acquisition sessions. Subject pairing and
hand-side metadata are unavailable from its filenames, so verification splits
are palm-disjoint. Scores and camera acquisition can change under different
lighting, poses, sensors and populations. The project has no liveness detection.
Templates are sensitive and stored in a local, owner-only file on macOS.
Deletion removes active records. Backups and copies require separate deletion.

This is an independently written reconstruction. Research protocols, published
results, TorchVision weight sources and the Apache-licensed MediaPipe model
are credited in [Research references](docs/RESEARCH_REFERENCES.md). Dataset
and model licenses remain with their respective publishers.

A redistribution license for the reconstructed project source has not been selected.

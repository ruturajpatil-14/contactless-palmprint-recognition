# Project status

The local research prototype is built and validated on Tongji. The physical
webcam and trained ROI-LAnet experiments remain open.

- [x] Analyze the 62-page report and trace the historical result tables.
- [x] Validate native ARM64 Python 3.11, CPU and MPS training operations.
- [x] Scan both Tongji archives. Each release contains 12,000 valid images.
- [x] Implement and test preprocessing, EDA, splits and ROI alignment geometry.
- [x] Train and evaluate three frozen-backbone baselines, then fine-tune and evaluate MobileNetV2.
- [x] Calibrate verification on separate palms and export independent test metrics.
- [x] Evaluate MediaPipe-aligned full-hand uploads using ResNet18 and fine-tuned MobileNetV2.
- [x] Verify local Streamlit enrollment, matching, unknown claim rejection, full-hand TIFF preview and SQLite deletion in Chrome.
- [x] Track four local MLflow runs and validate the local tracking UI.
- [x] Complete the walkthrough, interview notes, notebooks, tests and Git audit.
- [ ] Pending physical webcam validation with consent and supported lighting.
- [ ] Blocked trained ROI-LAnet benchmark. Approved compatible weights or annotated data are required.
- [ ] Skipped optional FastAPI, Docker and GAN augmentation. Streamlit provides the local app directly and the GAN would require a separate training and evaluation protocol.

## Current measured results

- Fine-tuned MobileNetV2 on official ROIs: 99.58% validation accuracy and 67.85% later-session test accuracy. Cosine FAR 14.88%, FRR 3.83%, EER 8.00%.
- Full-hand capture: 45/60 gallery captures enrolled successfully, and 390/600 scheduled test probes were scored. ResNet18 had the lower full-hand EER at 15.46%, followed by fine-tuned MobileNetV2 at 17.69%.
- Frozen one-epoch comparison, per-metric calibration, plots and protocol details are in the [README](../README.md). Runtime output lives under artifacts and logs.

Known limits include palm-level rather than participant-level holdout, capture
failure, acquisition shift and lack of liveness detection. Development issues and
reruns are recorded in Troubleshooting.
[Troubleshooting](TROUBLESHOOTING.md)

The next study session can start with the walkthrough and compare the official
and full-hand score distributions. For further experimental work, record
a consent-based physical webcam test or obtain approved ROI-LAnet weights
and landmark conventions before evaluating that route.

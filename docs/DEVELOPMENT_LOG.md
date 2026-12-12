# Development log

## Step 00 — Project initialization and report analysis

**Time** 2026-12-12 10:35:09 IST
**Status** COMPLETED

Inspected the two directories and selected the active Git repository. Created AGENTS.md,
README.md, .gitignore, the project documentation and the development log stream.
Read the report, visually checked the code and result pages, and cross-checked the ROI
shape, classification values and threshold provenance with the relevant papers.

**Commands and validation** See [Command history](COMMAND_HISTORY.md). The report
has 62 pages, with the source excerpts at pages 41–42. The request initially
lacked the report file. It was supplied before analysis.

**Learning point** A historical identification score and a verification
threshold concern different evaluation protocols and feature spaces.

**Remaining work** Verify device operations, then prepare the dataset workflow.

## Step 01 — Native environment and shape checks

**Time** 2026-12-12 10:36:14 IST
**Status** COMPLETED

Added pinned Python dependencies and src/config.py in an isolated virtual environment.
A convolution, backward pass and optimizer update succeeded on MPS and CPU. The
layer inspection corrected the draft shape analysis. Index 17 is a convolution
and replacing it leaves a 256 × 7 × 7 activation. See the walkthrough and command
history for details. Next, prepare the Tongji dataset validator.

## Steps 02–06 — Tongji data, preprocessing and split

**Time** 2026-12-12 10:44:31 IST
**Status** ROI baseline data COMPLETED. ROI-LAnet benchmark PENDING.

Downloaded the published ROI archive, checked the archive paths before extraction,
and scanned all 12,000 decoded 128 × 128 images. There were no missing files,
corrupt images, invalid labels or pixel duplicates. The split has 3,840 training,
960 identification validation, 4,800 identification test, 1,200 verification
calibration and 1,200 verification test images. Added the logger, manifest, transforms,
EDA and preprocessing notebooks, ROI-LAnet tensor model, and alignment geometry.

The release supplies palm classes and collection sessions. Subject links and palm
side were unavailable in the verified naming model. Verification is palm-disjoint.
The notebook source leaves image outputs blank for private local execution.
See the command history for validation commands. Continue with classifier training
and evaluate full-hand capture independently.

## Steps 07–15 — CNN baselines, verification and tracking

**Time** 2026-12-12 10:51:18 IST
**Status** Three comparable one-epoch baselines COMPLETED. Longer MobileNetV2 run IN PROGRESS.

Implemented the three torchvision backbones, single-run training and atomic
checkpoint saving, unit embeddings, matching, independent ROIs evaluation and
the comparison notebook. Logged the three evaluated baselines to local MLflow.
The models train on the same 480 classes and run on MPS. Each verification group
uses a single Session 1 enrollment image per palm and 600 later probes.
First-trial results showed different rankings for identification and verification.
A longer MobileNetV2 fine-tuning run is ongoing under a separate checkpoint path.

See the command history for real training, evaluation and tracking commands.
The first ResNet18 evaluation averaged gallery captures. It was rerun with
one capture to match the application and the other baselines. Earlier values
remain in the ignored runtime log as preliminary measurements.

## Steps 16–17 and 20 — Local app, database and tests

**Time** 2026-12-12 10:51:52 IST
**Status** Aligned ROI application and unit tests COMPLETED. Full-hand evaluation IN PROGRESS.

Implemented the SQLite template store, all five Streamlit sections and a
localhost-only configuration. Enrollment and verification use separate widgets
and require the exact checkpoint plus calibration. The application supports
single and bulk deletion. The headless Chrome browser exercised a synthetic
ROI through enrollment, same-image acceptance, unknown claim rejection and
deletion in a temporary store. This tests the workflow. Experimental biometric
quality is measured separately on the permitted Tongji release.

All thirteen unit tests passed and notebook cells ran without committing any
image output. See Troubleshooting for the browser interaction and numerical
test corrections. Finish dataset capture calibration, then repeat the suite
and inspect staged files.

## Steps 18–22 — Final experiments and repository audit

**Time** 2026-12-12 10:57:03 IST
**Status** Local prototype, measured experiments and audit COMPLETED.
Physical webcam PENDING. Trained ROI-LAnet validation BLOCKED.
Optional FastAPI, Docker and GAN augmentation SKIPPED.

Ran four epochs of MobileNetV2 fine-tuning and evaluated the best checkpoint
on independent test data. The model reached 67.85% later-session identification
accuracy and 8.00% verification EER on official ROIs. Tracked the run in local
MLflow alongside the baselines. Validated all 12,000 original TIFF captures
and evaluated full-hand MediaPipe capture on the held-out palm groups. The
test scored 390 of 600 planned genuine probe attempts. Checked the capture
path in Chrome with a permitted Tongji TIFF without writing an enrollment.
See README and the runtime logs for aggregate candidate and baseline results.

The tracked files contain source, notebooks without outputs, documentation
and an application home screenshot. All 14 tests passed. Test fixtures use
synthetic arrays and temporary databases.
The remaining work is described in Project Status, including cross-device
capture and trained ROI-LAnet evaluation.

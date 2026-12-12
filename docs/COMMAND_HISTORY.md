# Command history

## Step 00 · 2026-12-12 10:35:09 IST

Working directory was the active Contactless Palmprint Recognition repository.

| Command | Purpose and observed result |
| --- | --- |
| `git status --short --branch`, `git log -3 --oneline`, `git remote -v` | Unborn master branch, no commits, no remote. The explicit Desktop directory was empty and had no Git metadata. |
| `sw_vers`, `uname -m`, `sysctl -n hw.memsize hw.model`, `df -h .`, `git --version` | macOS 27.2.1 on arm64 Mac14,2, 8 GiB RAM, 44 GiB available, Git 2.55.0. |
| `/opt/homebrew/bin/python3.11 --version` and interpreter probe | Native ARM64 Python 3.11.17. The original shell default belonged to another project's environment. |
| Bundled `pdfinfo`, `pdftotext -layout`, and `pdftoppm` | Extracted text and rendered key pages of the 62-page original report outside Git. |

## Step 01 · 2026-12-12 10:36:14 IST

Working directory was the project repository. Created .venv using
`/opt/homebrew/bin/python3.11 -m venv .venv` and installed Torch,
torchvision, Pillow and pytest with `.venv/bin/python -m pip install`.
The project interpreter passed `-m pip check`, `-m src.config` on
MPS, and `-m src.config --device cpu`. An inline torchvision forward
pass verified the layer replacement discussed in the project plan.

## Steps 02–06 · 2026-12-12 10:44:31 IST

From the repo, opened the publisher's Drive link, downloaded the official 98,291,177-byte
ROI archive, and listed and checked its entries with `bsdtar -tf`. Used
`bsdtar -xf data/raw/ROI.rar -C data/roi` and `.venv/bin/python -m src.dataset`.
The scan recovered 600 palms and two equal-size sessions. An inline split check
verified counts and exact duplicate protection. `python -m pytest -q` verified
preprocessing, manifest, split and ROI alignment cases, plus later components.

## Steps 07–15 · 2026-12-12 10:51:18 IST

Ran `python -m src.train --model NAME --epochs 1 --batch-size 32` and
`python -m src.evaluate --model NAME --batch-size 32` for resnet18, vgg16
and mobilenet_v2. All trained with ImageNet weights and saved checkpoints.
Evaluation generated both distance policies, independent FAR/FRR and EER,
multiclass metrics, warm single-image timings, and plots.
Used `python -m src.track --model NAME` after the evaluated runs and confirmed
three local run IDs. The fine-tuning command appears in the README.

## Steps 16–17 and 20 · 2026-12-12 10:51:52 IST

From the repository, ran `python -m streamlit run app/streamlit_app.py`
and verified the loopback health URL. Tested the UI in Chrome using the
locally bundled Playwright, a temporary SQLite database and a synthetic image.
Ran `python -m pytest -q` and executed code cells from all three notebooks
with the Matplotlib Agg backend. No notebook cell outputs were saved.

## Steps 18–22 · 2026-12-12 10:57:03 IST

From the project repository, listed and extracted the 4,949,788,107-byte
original archive after validating its entries. Ran `python -m src.dataset
--root data/raw/original --manifest data/splits/original_manifest.csv` and
both candidate and baseline `src.capture_eval` invocations. The original
scan decoded 12,000 TIFF images. Validated the separate
MobileNetV2 checkpoint and imported its run with `python -m src.track` using
the explicit checkpoint and metrics root. Confirmed the local MLflow health
endpoint and four run records in SQLite. Revalidated tests, notebook schema
and source compilation. Reviewed Git history, ignore rules and staged paths.

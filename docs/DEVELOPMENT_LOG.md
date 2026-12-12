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

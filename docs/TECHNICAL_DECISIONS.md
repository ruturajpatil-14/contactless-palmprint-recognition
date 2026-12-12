# Technical decisions

| Problem | Options | Selection and trade-off |
| --- | --- | --- |
| Build a verifiable starting point | Train a localizer first or start with official ROIs | Start with official ROIs to isolate the recognition experiments. The ROI classifier alone leaves live full-hand capture unvalidated. |
| Select the MobileNet variant | V1, V2, V3 | Use V2, identified in the source benchmark's row. It fits the laptop baseline and resolves the report's ambiguous label. |
| Choose a threshold | Reuse a historical value or calibrate per model and metric | Calibrate each model/metric on validation comparisons. The historical threshold uses a different feature space. |
| Choose a machine | Native ARM64, Windows or remote GPU | Use local Python 3.11, MPS with CPU fallback. Free GPU compute remains an option subject to dataset terms. |
| Manage the source tree | Empty Desktop folder or active Codex Git workspace | Use the active Git workspace, which had no commits or remote. Keep private source materials outside Git. |
| Define a leakage-controlled comparison | Random image split, session split, subject-disjoint split | Split Session 1 by palm for closed-set train and validation. Keep Session 2 for identification test. Reserve 60 palms each for independent verification calibration and test. Official release metadata does not map palms back to participants, which limits the disjointness claim to palms. |
| Make webcam capture practical | Untrained ROI-LAnet, manual crop only, licensed hand-landmark model | Implement ROI-LAnet geometry for study and evaluate a labeled MediaPipe alternative separately. The capture route needs its own calibration rather than inheriting the official-ROI threshold. |

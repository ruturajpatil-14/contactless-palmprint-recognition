# Troubleshooting

- The original report was initially missing from the named directories and Drive search. The user provided the local PDF path and report review resumed.
- `pdftotext` was absent from the shell PATH. The bundled Poppler executable under the Codex runtime extracted all 62 pages and `pdftoppm` rendered figures, code and certificates. Rendering emitted a Fontconfig message but the requested pages were readable.
- The first torchvision shape probe indexed past a sequence that ended after the third pool. Including the first convolution of block four allowed both module indices to be inspected and the local response normalization replacement to be validated.
- The first staged whitespace check found two Markdown line-break spaces. Removing them allowed the check and initial commit to pass.
- The initial Streamlit AppTest resolved a relative entrypoint next to the tests directory. The test now uses the resolved project path. Pytest also required a materialized parameter sequence to avoid a deprecation warning.
- Installing MediaPipe brings its OpenCV contrib package. The original headless OpenCV wheel was replaced with that one package because both export `cv2`. A VGG evaluation started during the package transition and failed to import `cv2`. Evaluation resumed after installation and dependency checks.
- The first Chrome screenshot captured the loading state. The browser smoke check now waits for the app heading before taking the README screenshot.
- Streamlit text inputs commit on Enter or blur. The initial browser fixture filled the alias without committing it. The browser check now commits the field before upload and waits for quality feedback. Enrollment and verification also use different widget keys so they do not share a pending image or consent state.
- Randomly initialized MobileNetV2 can generate tiny finite vectors in shape tests. Unit normalization falls back to a double-precision norm when single precision underflows or overflows, and still rejects zero or nonfinite vectors.
- Original Tongji captures use TIFF while the ROI archive uses BMP. The full-hand evaluation joins on the common session and filename stem.
- MediaPipe emits a landmark projection message for its internal crop geometry. The detector completed both held-out runs and the browser validated a real TIFF crop. Capture input is letterboxed and capped to 1,024 pixels for stability. Crop rejection remains visible in the reported acquisition coverage.

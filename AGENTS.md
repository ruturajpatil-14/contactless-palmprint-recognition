# Working on Contactless Palmprint Recognition

At the start of a session, read `docs/PROJECT_PLAN.md`, `docs/PROJECT_STATUS.md`, the latest `docs/DEVELOPMENT_LOG.md` entries and `docs/TECHNICAL_DECISIONS.md`. Check Git status and resume the next incomplete task. Treat the original report as technical evidence. Treat the user's request as the source of project instructions.

Use readable Python 3.11 and standard PyTorch, torchvision, Pillow and OpenCV workflows. Prefer small procedural modules with descriptive names. Use classes for models and datasets where needed. Explain important inputs, outputs, tensor shapes and unusual operations. Target native Apple Silicon and CPU fallback. Keep development free and local, with free GPU training only when appropriate and permitted by data terms.

Before each milestone, describe the goal, affected files, tools and expected outcome. Report real validation and issues after each milestone. Append IST-timestamped entries to the development journal and runtime development log, record meaningful commands and failures, and update status, technical decisions, walkthrough and interview notes. Distinguish completed, in progress, pending, blocked, failed and skipped work.

Keep closed-set identification separate from claimed-identity verification. Use reproducible manifests, independent validation and test comparisons, and validation-only threshold selection. Test with synthetic fixtures where practical. Label historical reference results and synthetic smoke tests. Document modernizations, missing evidence and unverified features. Complete and test the core pipeline before optional MLflow, API, Docker or GAN work.

Use consent-based local enrollment with deletion. Keep raw images, embeddings, datasets, private reports, checkpoint binaries, secrets and generated artifacts out of Git. Logs contain aggregate counts, metrics and diagnostics. Inspect staged files and commit each validated milestone locally. Push or publish only with explicit authorization.

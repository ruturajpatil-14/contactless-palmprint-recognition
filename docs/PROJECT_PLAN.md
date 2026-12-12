# Project plan

Rebuild a local, consent-based academic prototype. Start with provided Tongji ROI images, then evaluate full-hand alignment separately. Keep training and application code small enough to explain in an interview.

## Original report analysis

| Evidence | What it supports |
| --- | --- |
| Ch. 3, pp. 19–20 | Dataset-based comparison of learning approaches and a feature matching objective. |
| Ch. 4, pp. 21–28 | Tongji data, resizing and enhancement, VGG-based ROI keypoint regression, and three CNN families. Augmentation, quality filtering and GANs are described without reproducible experiment settings. |
| Ch. 5, pp. 29–31 | Quality, robustness, accuracy and efficiency are design goals. The described applications do not supply validation for those settings. |
| Ch. 6, pp. 32–38 | Architecture, data flow and behavior diagrams. These describe the intended system. |
| Ch. 7, pp. 39–42 | Figures show a sample image-to-ROI-to-classification flow. Two PyTorch fragments give partial implementation details. |
| Ch. 8, pp. 43–46 | Comparison table, unlabeled-by-model training curves and a threshold table. Published sources reproduce the reported table values. |
| Ch. 9 and appendices, pp. 47–62 | Conclusions and publication records. The report supplies no generator checkpoint, loss traces, or independent privacy evaluation. |

### Source fragments

- Page 41 uses the first 18 VGG16 feature modules and replaces module 17 with local response normalization. An actual torchvision probe showed module 16 is the third max pool and module 17 is the fourth block's first convolution. Replacement therefore preserves the pool and yields `[B, 256, 7, 7]` from `[B, 3, 56, 56]`, matching the paper. The flattened regression input has 12,544 values.
- Correct the constructor to `__init__`, use the torchvision `weights=` API, and freeze actual parameter tensors with `requires_grad_(False)`. The ROI-LAnet paper documents nine ordered landmarks with two coordinates each, so `L=18`. Its landmark coordinate convention and TPS sampling grid both matter.
- Page 42 defines a center crop to 224 × 224, grayscale conversion, three repeated channels and ImageNet per-channel normalization. It also sets evaluation mode for the localizer and initializes best-checkpoint bookkeeping. The remainder of the training loop, the split, the actual epoch count and optimizer settings are absent. The 50-epoch function default and graphs extending to about 500 epochs cannot be reconciled with the available run metadata.
- Our baseline will resize the pre-extracted square ROI before common three-channel ImageNet normalization. Resizing retains the whole official crop, including when the crop is smaller than 224 pixels. Use training-only mild affine or brightness augmentation and retain palm laterality.

### Result provenance

- The Tongji results and the remaining columns of report Table 1 match rows in Jia et al., Table 10 (separate-session mode), with selected VGG entries. The Tongji VGG16 entry shown in the report is the first of Jia et al.'s two VGG16 runs (learning rates 5 × 10⁻⁵ and 10⁻⁵). The reported MobileNet value is traceable to MobileNetV2. The report's prose reverses the HFUT ranking, rounds the PolyU M_B MobileNet result to 100%, and switches VGG and ResNet for PolyU M_N.
- The four rows of report Table 2 match Ali et al., Table 3, which uses 2D locality preserving projection and Euclidean distance. Its caption says five beta settings despite four rows. The conclusion cites beta 50, while beta 100 has the same FAR and a lower FRR. Neither the threshold nor the resulting error rates can be attributed to a reconstructed CNN without new measurements.
- GAN synthesis, cross-domain robustness and production-style use cases remain unverified. Keep the GAN experiment optional. Record independently measured results with weights, split, protocol, and run identity.

## Execution order

1. Initialize Git and the project records, then validate native PyTorch on CPU and MPS.
2. Confirm Tongji access and terms. Validate session layout and files, create an ignored manifest, and explore counts and quality.
3. Implement preprocessing and the official-ROI path, then investigate authorized localization weights and test full-hand alignment independently.
4. Train and compare VGG16, ResNet18 and MobileNetV2 with a seeded Session 1 training/validation split and untouched Session 2 identification test.
5. Extract embeddings and run a separate claimed-identity verification protocol. Use held-out identities where documented metadata permits it. Preserve separate calibration and test data and report the grouping unit.
6. Run local enrollment and verification through Streamlit and SQLite. Bind to localhost and keep images transient. Validate with actual calibrated checkpoints.
7. Complete the tests, walkthrough, interview guide and repository audit. Consider experiment tracking and optional infrastructure only once the core has been validated.

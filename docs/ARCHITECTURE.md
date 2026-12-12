# Architecture

The two pipelines below describe the dataset and local application workflows.

```mermaid
flowchart TD
    A[Tongji releases] --> B[Validate images and build manifest]
    B --> C[Explore image quality and session coverage]
    C --> D[Create seeded train validation and test splits]
    D --> E[Resize and normalize ROI]
    E --> F[Train VGG16 ResNet18 and MobileNetV2]
    F --> G[Save best validation checkpoints]
    G --> H[Evaluate identification and verification separately]
    H --> I[Compare metrics and export calibration]
```

```mermaid
flowchart TD
    A[Consenting user's image] --> B[Use provided ROI or align full hand]
    B --> C[Check palm ROI quality]
    C --> D[Apply checkpoint preprocessing]
    D --> E[Extract an embedding]
    E --> F[Score against claimed enrollment]
    F --> G[Apply validated threshold]
    G --> H[Display verification decision]
```

Identification predicts a palm class from the trained class vocabulary. Verification uses a claimed enrollment, a matching checkpoint, and a calibrated score rule.

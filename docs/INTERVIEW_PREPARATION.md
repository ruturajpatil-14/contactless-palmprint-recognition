# Interview preparation

**What was reconstructed?** The report preserves partial PyTorch excerpts, diagrams and historical comparisons, which guide an independently implemented local prototype. I traced the comparison and verification tables to different studies and designed the evaluation to measure the new code directly.

**Why start with pre-extracted ROIs?** A region of interest is the area of the image used for recognition. Official crops let us measure the recognition stage independently of how a new detector handles hand alignment.

**What is the difference between identification and verification?** Closed-set identification asks which trained palm class best fits the image. Verification tests a specific claim against an enrolled template. A classifier probability alone gives no calibrated accept/reject rule for a new enrollment.

## 30-second answer

I reconstructed my final-year contactless palmprint application from its report.
The pipeline extracts or accepts an aligned palm crop, runs a CNN to produce an
embedding, and compares it against a claimed enrollment using a calibrated
threshold. I compared VGG16, ResNet18 and MobileNetV2 on Tongji with session-held
out identification and palm-held-out verification, then built a local Streamlit
and SQLite demo.

## Two-minute answer

Palm images taken without contact can vary in scale, location, rotation and
lighting. I first used the official Tongji crops to isolate the recognition
stage from landmark detection. Each ROI is resized, converted to grayscale in
three channels and normalized for an ImageNet-initialized CNN. The CNN's pooled
features go into a linear layer for classification. For verification, I use the
features before that layer as a vector and compare it to one claimed template.

I trained using Session 1 and evaluated closed-set identification on Session 2.
For verification, I held out two separate sets of palms. One sets the threshold
and the second measures FAR, FRR and EER. That separation matters because changing
a threshold after seeing test errors would bias the measured operating point.
I built the local enrollment UI, template deletion and checkpoint validation,
and reconstructed the shape of ROI-LAnet from the report and published paper.
Full-hand capture uses a separate hand-landmark pipeline and its own calibration.
I traced the report's historical tables back to their published sources and
recorded actual reconstructed runs separately.

## Computer vision

### Why contactless palmprints, and how do they differ from fingerprints?

- **Simple explanation.** A palm photo contains creases and texture over a larger area than a fingerprint.
- **Interview answer.** Contactless capture keeps the hand off the sensor and makes camera capture convenient. Pose, scale, lighting and perspective create extra variation.
- **Technical detail.** Fingerprints often emphasize ridge minutiae. Our CNN sees a grayscale palm texture crop and learns discriminative feature maps. The project measures the lower-resolution camera ROI, rather than extracting fingerprint minutiae.
- **Follow-up. Can a snapshot prove the user is present?** No. Liveness and presentation attack detection require separate sensors or algorithms and dedicated testing.

### What is an ROI, and why align it?

- **Simple explanation.** The ROI is a crop of the part of the hand that carries the palm texture.
- **Interview answer.** The crop reduces background and puts useful creases in more consistent positions across exposures.
- **Technical detail.** Official Tongji ROIs are 128 × 128. The live path estimates palm geometry from MediaPipe wrist and knuckle landmarks, builds a four-corner square, and maps it to the output with OpenCV.
- **Follow-up. Why do camera and official ROIs need separate thresholds?** Their geometry and texture content can differ, which changes both genuine and impostor score distributions.

### How does ROI-LAnet work?

- **Simple explanation.** It predicts points on the hand and uses them to warp the palm into a consistent crop.
- **Interview answer.** A truncated VGG16 produces 256 × 7 × 7 features from a 56 × 56 image. A regression head outputs coordinates for nine landmarks. A thin-plate spline warps a normalized output grid back to the input image.
- **Technical detail.** The flattened vector has 12,544 inputs. Two hidden linear layers have 512 and 128 outputs. They use LeakyReLU and dropout. The final 18 values represent nine XY pairs. The constructed geometry has an identity-warp test.
- **Follow-up. How did you validate trained landmark accuracy?** The project still needs approved localization weights or labeled landmark data. The executable capture path uses the separate MediaPipe model and its own Tongji experiment.

### What do resizing, normalization, augmentation and quality checks do?

- **Simple explanation.** Resizing gives a fixed shape. Normalization puts values on a useful scale. Augmentation changes training examples within realistic bounds.
- **Interview answer.** I preserve the full square crop, represent it as three grayscale channels and apply ImageNet statistics. Training flips are disabled because different sides represent different palm classes.
- **Technical detail.** The model receives `[B, 3, 224, 224]` floats. Small rotations, translations, scale changes and brightness variation apply to training only. Brightness measures the mean luminance, contrast its variation, and Laplacian variance measures local edge response for rough blur detection.
- **Follow-up. Would you always use CLAHE?** I provide it for comparison. It can amplify noise, so I would compare fixed pipelines on validation data before adopting it.

## Deep learning

### How do CNNs learn from images?

- **Simple explanation.** Small filters slide over the image and respond to local patterns.
- **Interview answer.** A convolution shares filter weights across locations. Its feature map records where a pattern responds. Subsequent layers combine local responses into larger patterns.
- **Technical detail.** Pooling shrinks feature maps or aggregates them. Global average pooling returns one number per channel and feeds a light classification or embedding head.
- **Follow-up. What can pooling lose?** Precise spatial detail. An aligned input and convolutional context can help, and an ablation can test whether a richer head is worthwhile.

### Why compare VGG16, ResNet18 and MobileNetV2?

- **Simple explanation.** They represent three designs with different compute and feature extraction characteristics.
- **Interview answer.** VGG16 is a plain stack of small convolutions, ResNet18 uses residual connections, and MobileNetV2 uses inverted residual blocks and depthwise separable convolutions.
- **Technical detail.** A residual block learns a transformation to add to a skip path. A depthwise convolution applies a spatial filter per channel, then a 1 × 1 pointwise layer mixes channels. The pooled feature lengths are 512, 512 and 1,280.
- **Follow-up. Why V2?** The report labels the model broadly. The source of its matching historic result lists that row as MobileNetV2.

### What does transfer learning change?

- **Simple explanation.** It starts from useful learned filters and adapts them to palm images.
- **Interview answer.** I start from ImageNet weights and compare training only a new classification head with fine-tuning the backbone. Freezing is cheaper and reduces the amount learned from limited samples.
- **Technical detail.** I freeze the parameter tensors and set frozen feature modules to evaluation mode. That also keeps BatchNorm statistics stable. Fine-tuning uses a lower learning rate to update features gradually.
- **Follow-up. What might explain lower accuracy than the report?** We use a different class split, fewer training epochs, common grayscale transforms and a compact VGG16 head. The report's numbers match a separate published experiment.

### How do loss, backpropagation and the optimizer work?

- **Simple explanation.** Loss measures prediction error. Backpropagation computes gradients that tell the optimizer how to update weights.
- **Interview answer.** I use cross-entropy on the original logits and AdamW. PyTorch computes gradients automatically. I select the best checkpoint by validation accuracy.
- **Technical detail.** Cross-entropy combines stable log-softmax with negative log likelihood of the true class. AdamW adapts updates using moving gradient moments and applies decoupled weight decay.
- **Follow-up. How do you reduce overfitting?** I use training-only augmentation, frozen backbones for the baseline, independent later-session testing and monitored validation. More epochs are useful only if validation continues to improve.

## Biometrics and metrics

### How do embeddings and matching work?

- **Simple explanation.** An embedding is a fixed-length list of feature values for an image.
- **Interview answer.** The layer before classification retains visual information that can be compared across images. L2 normalization converts each vector to unit length.
- **Technical detail.** Cosine similarity is the dot product of unit vectors. Euclidean distance between those vectors is √(2 − 2 cosine). Higher cosine or lower distance supports a match.
- **Follow-up. How do you reject an unknown user?** A missing template rejects the claim immediately. An existing claim rejects when its score misses the model-specific threshold. A low FAR still permits some false matches.

### What are FAR, FRR, TAR and EER?

- **Simple explanation.** FAR counts wrongful accepts among impostor attempts. FRR counts wrongful rejects among genuine attempts. TAR is 1 − FRR.
- **Interview answer.** I select a threshold on calibration palms and keep it fixed for test. EER estimates where the test FAR and FRR curves meet, which is distinct from the deployed threshold's errors.
- **Technical detail.** Genuine trials compare a probe to its own Session 1 template. Impostor trials compare it to other palms' templates. Reusing probes in many pairs creates statistical dependence.
- **Follow-up. What happens when you raise a cosine threshold?** Fewer comparisons pass, so FAR tends to fall and FRR tends to rise. Lowering a distance threshold has the same tightening effect.

### How do you prevent leakage?

- **Simple explanation.** Keep the images and palms designated for testing out of fitting and calibration.
- **Interview answer.** Session 2 provides identification test photos for known classes. Verification calibration and verification test hold out different palms from classifier training and from each other.
- **Technical detail.** The code checks image hashes, derives the splits from a seeded manifest and logs protocol counts. Subject-to-palm mapping is unavailable, so the holdout guarantee is by palm.
- **Follow-up. Does testing a later session test generalization to new people?** Closed-set identification measures new captures of the same classes. The verification protocol adds unseen palms and exposes a different generalization problem.

## Software engineering and responsible use

### Why PyTorch, OpenCV, SQLite and Streamlit?

- **Simple explanation.** They provide training, image geometry, persistent local records and a local interface.
- **Interview answer.** TorchVision gives standard backbones, OpenCV handles image quality and alignment, SQLite keeps setup small, and Streamlit makes research flows accessible with one process.
- **Technical detail.** The database primary key combines alias, side and checkpoint/capture profile. Parameterized SQL and owner-only file permissions protect the local system. Templates and input images stay out of logs and Git.
- **Follow-up. Where would FastAPI fit?** A separate API would help if another local client needed inference through HTTP. Streamlit calls the same Python functions directly in this project.

### How do you reproduce and monitor runs?

- **Simple explanation.** Save data split identity, training choices, weights and measured outcomes together.
- **Interview answer.** I record the exact manifest digest, split seed, model name, preprocessing version, checkpoint hash and runtime version. MLflow keeps local run comparisons alongside plots and scalar metrics.
- **Technical detail.** The trained checkpoint is written atomically and reloaded in eval mode. Runtime logs distinguish training, preprocessing, evaluation and application events. The same project supports CPU and MPS.
- **Follow-up. Where would you start optimizing memory?** Keep workers at zero on the laptop to avoid child-process copies, use small batches, freeze backbones when appropriate and avoid allocating VGG16's original dense head.

### What are the scaling and privacy limits?

- **Simple explanation.** The app is a local research tool. Biometric templates are sensitive even without a stored raw image.
- **Interview answer.** I measured on one released dataset under controlled acquisition. Camera differences, cohort composition, pose, spoofing and false decisions limit deployment. The app supports withdrawal by deleting templates.
- **Technical detail.** Score and acquisition distributions can drift across cameras and populations. File permissions are local OS controls. A deployment would require separate consent handling, template protection, access controls, external validation and liveness.
- **Follow-up. Would synthetic palmprints solve privacy?** They require data governance and evaluation. A generator can memorize training information or introduce distribution bias. GAN augmentation is a future experiment.

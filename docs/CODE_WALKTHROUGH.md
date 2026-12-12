# Code walkthrough

Start with the two diagrams in [Architecture](ARCHITECTURE.md). The walkthrough will follow the executable modules as they are validated.

## src/config.py

`select_device(requested)` uses Torch's hardware checks and returns a `torch.device`. Auto mode tries CUDA, then Apple MPS, then CPU. `check_device(device)` uses a batch of two 16×16 RGB tensors, computes a convolution loss, backpropagates and performs one SGD update. This verifies execution before the dataset is involved. A backward pass calculates the gradient of the loss with respect to each trainable parameter.

## src/logger.py

`get_logger(name)` uses Python's standard logging library to write to one component log and to the terminal. The formatter converts wall time to India Standard Time. Runtime error messages describe the operation and aggregate counts. Templates and images never belong in a log.

## src/dataset.py

`parse_label(relative)` validates the two-level Tongji layout and creates a palm class. The zero-based arithmetic `(number - 1) // 10` puts 00001 through 00010 in the first group. `scan(root)` decodes each image, records image size and quality, and hashes decoded pixels so metadata differences do not hide exact duplicates. It returns CSV rows and aggregate counts. `read_manifest(path)` validates the generated schema and relative path before training.

`split_manifest(rows, seed, held_out, max_train_palms)` shuffles sorted palm classes with a dedicated seeded RNG. Two groups are reserved for verification. For the remaining classes it takes Session 1 samples for training and validation, and Session 2 samples for test. It checks that no identical decoded image appears twice. `PalmDataset` adapts the manifest into the PyTorch `Dataset` interface. A loader stacks single tensors into `[B, 3, 224, 224]` and labels into `[B]`.

## src/preprocessing.py

Pillow decodes and reorients single images. OpenCV computes the variance of a Laplacian for a rough sharpness score and can apply CLAHE for a contrast-enhanced preview. NumPy supplies mean brightness and standard deviation of luminance. The quality thresholds are fixed app heuristics. The dataset validator reports measurements without removing samples for low quality.

`roi_transform(training)` resizes to 224 × 224, represents grayscale in three channels to fit ImageNet backbones, converts bytes to floats, and standardizes each channel. For example, gray 128 becomes about 0.502 before subtracting the channel mean and dividing by its standard deviation. Mild rotation, translation, scaling and brightness change happen only during training.

## src/models/roilanet.py and src/roi_extraction.py

The landmark regressor follows the paper's 56 × 56 input, three VGG16 blocks, LRN, and a 12,544 → 512 → 128 → 18 regression head. The eighteen numbers are returned as nine XY pairs. `align_from_landmarks` solves for a thin-plate-spline inverse map from the output grid to the original image. OpenCV bilinearly resamples the image. Identity-aligned synthetic landmarks verify the geometry. The network needs authorized localization weights or annotated training data to yield trustworthy points.

The separate MediaPipe path detects one hand. It derives a box from the wrist, four knuckles and palm width, then warps the box to 128 × 128. It preserves handedness and rejects a crop outside the frame. Capture quality and verification use their own protocol.

## src/models/__init__.py and src/embeddings.py

`build_model(name, num_classes, pretrained)` initializes VGG16, ResNet18 or
MobileNetV2 using torchvision. `PalmClassifier` keeps the spatial feature
extractor, averages each channel across its last feature map, and learns a
linear classification head. VGG16 and ResNet18 return 512 pooled numbers per
image and MobileNetV2 returns 1,280. For 480 palms, `forward` returns
`[B, 480]` logits. `embed_image(model, image, device)` takes the same ROI
transform, inserts the singleton batch dimension, extracts the pre-head vector
and normalizes its length. A classifier predicts a fixed class vocabulary.
The embedding can compare previously unseen palms after enrollment.

`load_checkpoint(path, device)` uses torch's weights-only loading mode, checks
the preprocessing version, restores the exact architecture and switches to
evaluation mode. Only trusted local project checkpoints should enter this workflow.

## src/train.py

`make_loader(root, rows, classes, batch_size, training, seed)` creates batches
from one split. `run_epoch(model, loader, device, criterion, optimizer)`
predicts logits and computes mean cross-entropy. With an optimizer it also
clears old gradients, runs backward and updates trainable weights. Evaluation
uses no gradients. When the backbone is frozen, BatchNorm remains in evaluation
mode so its population statistics stay stable. Accuracy and losses are weighted
by batch size so a small final batch counts correctly.

`train(args)` ties the run to the manifest digest, split seed and preprocessing
version, logs metrics each epoch and saves the best validation state. The
checkpoint stores model parameters, class ordering, metric history and run
settings. A temporary file and atomic rename prevent a partially written
checkpoint from appearing at the normal path.

## src/matching.py

`unit_vector(values)` divides a finite vector by its L2 norm. Cosine is the dot
product of the unit vectors. Euclidean distance is their ordinary geometric
distance. Orthogonal unit vectors have cosine 0 and distance √2. `accepts`
uses an inclusive threshold and reverses the inequality for distance.

`verification_curve(genuine, impostor, metric)` turns positive similarity or
negative distance into a ROC curve. `calibrate` picks the finite validation
threshold closest to the crossing of FAR and FRR, using the lower combined
error to break ties. `error_rates` computes the resulting decision errors on
test comparisons. `equal_error_rate` interpolates the test ROC crossing for a
threshold-independent comparison statistic.

## src/evaluate.py and src/capture_eval.py

`identify` compares class labels against logits for closed-set accuracy,
macro metrics and top-k accuracy. `verification_pairs` uses the first Session 1
crop as the template and each Session 2 crop as a probe. The score matrix has
one row per probe and one column per enrolled palm. Its same-palm entries are
genuine comparisons. All other entries are impostor comparisons. The calibration
and test palms go through identical pairing logic. `latency_ms` reports the
median of ten warmed, batch-size-one embeddings, including synchronization.

`capture_eval` applies MediaPipe and the app quality rules to original captures
before scoring. It reports acquisition success separately because the ROC
includes only scored pairs. The generated file binds its threshold to both the
recognition checkpoint and the specific capture pipeline and detector model.

## src/database.py and app/streamlit_app.py

SQLite stores four pieces of enrollment metadata and one little-endian float32
vector. The key combines study alias, side and model/preprocessing version.
The database uses parameterized SQL, transactions and owner-only file permissions.
`enroll` requires an explicit replacement choice when a template exists.
`retrieve` looks up the exact claimed key. The deletion functions remove one
alias/side or all enrollments. A separate private directory contains the database.

Streamlit validates the selected capture route, the consent control and the
checkpoint-specific calibration before enrollment or matching. The raw image
exists in the upload session and is never saved to SQLite. Matching loads the
template, computes one embedding, scores it and displays the threshold and
decision. Unknown aliases reject before embedding. The model cache is keyed by
the checkpoint hash, so retraining requires reevaluation and re-enrollment.

## src/track.py

The optional command imports a completed evaluation into a local SQLite MLflow
store. Parameters are training choices and split identifiers, metrics are scalar
results over epochs or test sets, and artifacts include the checkpoint and plots.
The checkpoint hash must match the evaluation before a run is logged.

## Study order

Read the data flow in Architecture, then follow `dataset.py` → `preprocessing.py`
→ `models/__init__.py` → `train.py` → `embeddings.py` → `matching.py` and
`evaluate.py`. Finish with the database and Streamlit entrypoint. Read
`roilanet.py` and `roi_extraction.py` after you can explain the official-ROI baseline.

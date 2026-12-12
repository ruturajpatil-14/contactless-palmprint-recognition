"""Exercise the core pipeline with small, non-sensitive fixtures."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.database import delete_all, delete_enrollment, enroll, retrieve
from src.dataset import parse_label, read_manifest, scan, split_manifest
from src.embeddings import embed_image
from src.matching import accepts, calibrate, compare, equal_error_rate, error_rates, verification_curve
from src.models import MODEL_NAMES, build_model, load_checkpoint
from src.models.roilanet import ROILAnet
from src.preprocessing import (IMAGENET_MEAN, IMAGENET_STD, PREPROCESSING_VERSION, load_image,
                               quality_warnings, roi_transform)
from src.roi_extraction import align_from_landmarks, checked_roi
from src.train import make_loader, run_epoch, save_checkpoint


@pytest.fixture(scope="session", autouse=True)
def limit_threads():
    torch.set_num_threads(2)


def test_preprocessing():
    source = Image.new("L", (128, 128), 128)
    encoded = BytesIO()
    source.save(encoded, format="PNG")
    encoded.seek(0)
    image = checked_roi(load_image(encoded))
    tensor = roi_transform()(image)
    assert image.mode == "RGB"
    assert tensor.shape == (3, 224, 224)
    expected = [(128 / 255 - mean) / std for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD)]
    torch.testing.assert_close(tensor[:, 0, 0], torch.tensor(expected))
    assert quality_warnings(image)
    with pytest.raises(ValueError, match="decoded"):
        load_image(BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="square"):
        checked_roi(Image.new("RGB", (224, 160)))


def fixture_rows():
    rows = []
    for session in ("session1", "session2"):
        for index in range(6):
            for sample in (1, 2):
                number = 10 * index + sample
                path = Path(session) / f"{number:05d}.bmp"
                _, palm = parse_label(path)
                row = {"path": path.as_posix(), "session": session, "palm": palm,
                       "sha256": f"{int(session[-1]) * 100 + number:064x}"}
                rows.append(row)
    return rows


def test_manifest_scan(tmp_path):
    import csv

    for session in ("session1", "session2"):
        (tmp_path / session).mkdir()
    Image.new("RGB", (128, 128), (255, 0, 0)).save(tmp_path / "session1" / "00001.bmp")
    (tmp_path / "session2" / "00001.bmp").write_bytes(b"broken")
    (tmp_path / "session2" / "oops.bmp").write_bytes(b"wrong")
    rows, counts = scan(tmp_path)
    assert [counts[key] for key in ("valid", "corrupt", "invalid_labels")] == [1, 1, 1]
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    assert read_manifest(manifest)[0]["palm"] == "palm-001"
    with pytest.raises(ValueError):
        parse_label(Path("session1/06001.bmp"))


def test_splits():
    rows = fixture_rows()
    result = split_manifest(rows, held_out=2)
    assert result == split_manifest(list(reversed(rows)), held_out=2)
    assert {row["session"] for row in result["test"]} == {"session2"}
    assert {row["session"] for row in result["validation"]} == {"session1"}
    training, calibration, testing = ({row["palm"] for row in result[key]}
                                     for key in ("train", "calibration", "verification"))
    assert not (training & calibration or training & testing or calibration & testing)
    rows[1]["sha256"] = rows[0]["sha256"]
    with pytest.raises(ValueError, match="Duplicate"):
        split_manifest(rows, held_out=2)


@pytest.mark.parametrize(("architecture", "dimension"), list(zip(MODEL_NAMES, (512, 512, 1280))))
def test_model_shapes(architecture, dimension):
    model = build_model(architecture, 4).eval()
    frame = Image.new("RGB", (128, 128), (117, 117, 117))
    embedding = embed_image(model, frame, torch.device("cpu"))
    assert embedding.shape == (dimension,)
    assert np.linalg.norm(embedding) == pytest.approx(1.0)
    with torch.inference_mode():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 4)


def test_localizer_shape_and_tps_identity():
    with torch.inference_mode():
        assert ROILAnet().eval()(torch.zeros(2, 3, 56, 56)).shape == (2, 9, 2)
    points = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)]
    image = Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8))
    result = align_from_landmarks(image, points, points, size=8)
    np.testing.assert_array_equal(np.asarray(result), np.asarray(image))
    with pytest.raises(ValueError, match="stable warp"):
        align_from_landmarks(image, points, [(0, 0)] * 9)


def test_similarity_and_error_rates():
    assert compare([1, 0], [0, 1]) == pytest.approx(0)
    assert compare([1, 0], [0, 1], "euclidean") == pytest.approx(2**0.5)
    assert accepts(0.7, 0.7, "cosine")
    assert accepts(0.7, 0.7, "euclidean")
    with pytest.raises(ValueError):
        compare([0, 0], [0, 1])
    genuine, impostor = np.array([0.9, 0.5]), np.array([0.6, 0.1])
    assert error_rates(genuine, impostor, 0.55, "cosine") == {"far": 0.5, "frr": 0.5, "tar": 0.5}
    threshold = calibrate(genuine, impostor, "cosine")
    assert error_rates(genuine, impostor, threshold, "cosine")["far"] == 0.5
    far, tar, _, auc = verification_curve(genuine, impostor, "cosine")
    assert equal_error_rate(far, tar) == pytest.approx(0.5)
    assert auc == pytest.approx(0.75)
    assert error_rates(1 - genuine, 1 - impostor, 1 - threshold, "euclidean")["far"] == 0.5


def test_database(tmp_path):
    path = tmp_path / "private" / "test.sqlite3"
    enroll("fixture-01", "left", "checkpoint-a", [1, 0], path=path)
    assert path.stat().st_mode & 0o777 == 0o600
    np.testing.assert_array_equal(retrieve("fixture-01", "left", "checkpoint-a", path=path), [1, 0])
    assert retrieve("fixture-01", "left", "checkpoint-b", path=path) is None
    with pytest.raises(ValueError, match="already"):
        enroll("fixture-01", "left", "checkpoint-a", [0, 1], path=path)
    enroll("fixture-01", "left", "checkpoint-a", [0, 1], replace=True, path=path)
    np.testing.assert_array_equal(retrieve("fixture-01", "left", "checkpoint-a", path=path), [0, 1])
    assert delete_enrollment("fixture-01", "left", path=path) == 1
    enroll("fixture-02", "right", "checkpoint-b", [1, 1], path=path)
    assert delete_all(path=path) == 1
    assert retrieve("fixture-02", "right", "checkpoint-b", path=path) is None


def test_training_and_checkpoint(tmp_path):
    rows = fixture_rows()[:4]
    classes = sorted({row["palm"] for row in rows})
    for index, row in enumerate(rows):
        path = tmp_path / row["path"]
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (128, 128), (100 + index * 15,) * 3).save(path)
    model = build_model("mobilenet_v2", len(classes))
    model.features.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.head.parameters())
    loader = make_loader(tmp_path, rows, classes, 2)
    device = torch.device("cpu")
    result = run_epoch(model, loader, device, torch.nn.CrossEntropyLoss(), optimizer)
    assert result["loss"] > 0
    checkpoint = dict(format=1, preprocessing=PREPROCESSING_VERSION, model="mobilenet_v2",
                      classes=classes, weights=model.state_dict())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, checkpoint)
    loaded, metadata = load_checkpoint(path, device)
    assert metadata["classes"] == classes
    torch.testing.assert_close(model.head.weight, loaded.head.weight)


def test_app_entry_points():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/streamlit_app.py", default_timeout=15).run()
    assert not app.exception
    assert app.title[0].value == "Contactless Palmprint Recognition"
    app.sidebar.radio[0].set_value("Palm enrollment").run()
    assert not app.exception
    assert any("Delete" in expander.label for expander in app.expander)
    app.sidebar.radio[0].set_value("Palm verification").run()
    assert not app.exception
    app.sidebar.radio[0].set_value("Model performance").run()
    assert not app.exception


def test_tiny_finite_embeddings_are_normalized():
    assert compare([1e-18, 0], [0, 1e-18]) == pytest.approx(0)


def test_mediapipe_crop_geometry():
    from src.roi_extraction import palm_crop

    image = Image.new("RGB", (320, 320), (25, 155, 200))
    points = np.full((21, 2), [160.0, 100.0], dtype=np.float32)
    points[0] = [160, 240]
    points[5] = [110, 100]
    points[17] = [210, 100]
    roi = palm_crop(image, points)
    assert roi.size == (128, 128)
    assert roi.getpixel((0, 0)) == (25, 155, 200)
    with pytest.raises(ValueError, match="closer"):
        palm_crop(image, points / 4)


def test_capture_caps_detector_size():
    from types import SimpleNamespace
    from src.roi_extraction import capture_palm

    class Detector:
        def detect(self, frame):
            assert (frame.width, frame.height) == (1024, 1024)
            return SimpleNamespace(hand_landmarks=[])

    with pytest.raises(ValueError, match="visible open hand"):
        capture_palm(Image.new("RGB", (480, 2400)), Detector())

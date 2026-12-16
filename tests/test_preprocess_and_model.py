"""Tests for preprocessing, the dataset, perturbations, model forward pass and Grad-CAM."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from cxr_eval.data.preprocess import build_cache, load_dicom_unit, to_cache
from cxr_eval.eval.gradcam import (
    GradCAM,
    border_mass,
    box_area_fraction,
    peak_in_original,
    point_in_boxes,
    summarise_border_mass,
)
from cxr_eval.model.dataset import CXRDataset, add_gaussian_noise, augment, scale_contrast
from cxr_eval.model.nets import build_model, gradcam_layer, load_checkpoint


def _dicom(path, pixels: np.ndarray, photometric: str = "MONOCHROME2"):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = SecondaryCaptureImageStorage, meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = pixels.astype(np.uint8).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def test_load_dicom_unit_scales_and_inverts_monochrome1(tmp_path):
    pixels = np.tile(np.arange(10, 74, dtype=np.uint8), (8, 1))
    m2, shape = load_dicom_unit(_dicom(tmp_path / "a.dcm", pixels))
    m1, _ = load_dicom_unit(_dicom(tmp_path / "b.dcm", pixels, "MONOCHROME1"))
    assert shape == (8, 64)
    assert m2.min() == 0 and m2.max() == 1
    np.testing.assert_allclose(m1, 1 - m2, atol=1e-6)


def test_constant_image_does_not_divide_by_zero(tmp_path):
    unit, _ = load_dicom_unit(_dicom(tmp_path / "c.dcm", np.full((16, 16), 7, np.uint8)))
    assert np.all(unit == 0)


def test_cache_shape_and_dtype(tmp_path):
    paths = [_dicom(tmp_path / f"{i}.dcm", np.random.default_rng(i).integers(0, 255, (50, 70))) for i in range(3)]
    assert to_cache(paths[0], 32).shape == (32, 32)
    build_cache(paths, tmp_path / "cache.npy", 24, workers=1, show_progress=False)
    cache = np.load(tmp_path / "cache.npy")
    assert cache.shape == (3, 24, 24) and cache.dtype == np.uint8


def test_dataset_output_and_determinism(tmp_path):
    np.save(tmp_path / "c.npy", np.random.default_rng(0).integers(0, 255, (4, 40, 40), dtype=np.uint8))
    ds = CXRDataset(tmp_path / "c.npy", [0, 1, 2, 3], [0, 1, 0, 1], image_size=32, train=False)
    x, y = ds[1]
    assert x.shape == (3, 32, 32) and y.item() == 1.0
    noisy = CXRDataset(tmp_path / "c.npy", [0, 1, 2, 3], [0, 1, 0, 1], 32, perturb=("noise", 0.05))
    assert torch.equal(noisy[2][0], noisy[2][0])  # same seed -> same noise
    assert not torch.equal(noisy[2][0], ds[2][0])
    train = CXRDataset(tmp_path / "c.npy", [0, 1, 2, 3], [0, 1, 0, 1], 32, train=True)
    assert torch.equal(train[0][0], train[0][0])
    first = train[0][0]
    train.set_epoch(1)
    assert not torch.equal(first, train[0][0])  # augmentation changes per epoch


def test_train_loader_workers_see_new_epoch(tmp_path):
    """Regression: persistent DataLoader workers keep a stale dataset copy, freezing augmentation at epoch 0."""
    from cxr_eval.model.train import make_loader

    np.save(tmp_path / "c.npy", np.random.default_rng(0).integers(0, 255, (2, 40, 40), dtype=np.uint8))
    ds = CXRDataset(tmp_path / "c.npy", [0, 1], [0, 1], 32, train=True)
    loader = make_loader(ds, batch_size=2, shuffle=False, num_workers=1, seed=0, persistent=False)
    batches = []
    for epoch in range(2):
        ds.set_epoch(epoch)
        batches.append(next(iter(loader))[0])
    assert not torch.equal(batches[0], batches[1])


def test_view_balance_weights_remove_view_label_association():
    import pandas as pd

    from cxr_eval.model.train import view_balance_weights

    # AP: 6 of 10 positive; PA: 1 of 10 positive; two rows without a view (one of each class).
    views = pd.Series(["AP"] * 10 + ["PA"] * 10 + [None, None])
    labels = pd.Series([1] * 6 + [0] * 4 + [1] + [0] * 9 + [1, 0])
    w = view_balance_weights(views, labels)
    prevalence = labels.mean()
    for view in ("AP", "PA"):
        m = (views == view).to_numpy()
        assert np.average(labels[m], weights=w[m]) == pytest.approx(prevalence)  # same positive rate per view
        assert w[m].sum() == pytest.approx(m.sum())  # each view keeps its share of draws
    assert np.average(labels, weights=w) == pytest.approx(prevalence)  # overall prevalence unchanged
    assert np.isfinite(w).all() and (w > 0).all()


def test_noise_augmentation_is_seeded_and_optional():
    x = torch.full((1, 32, 32), 0.5)
    clean = augment(x, 24, np.random.default_rng(3))
    noisy_a = augment(x, 24, np.random.default_rng(3), noise_sigma_max=0.05, noise_prob=1.0)
    noisy_b = augment(x, 24, np.random.default_rng(3), noise_sigma_max=0.05, noise_prob=1.0)
    assert torch.equal(noisy_a, noisy_b)  # deterministic for a given rng
    assert not torch.equal(clean, noisy_a)
    assert 0 <= noisy_a.min() and noisy_a.max() <= 1
    assert torch.equal(clean, augment(x, 24, np.random.default_rng(3), noise_sigma_max=0.05, noise_prob=0.0))


def test_perturbations_stay_in_range():
    x = torch.rand(1, 32, 32)
    assert 0 <= add_gaussian_noise(x, 0.5, torch.Generator().manual_seed(0)).min()
    assert add_gaussian_noise(x, 0.5, torch.Generator().manual_seed(0)).max() <= 1
    low = scale_contrast(x, 0.8)
    assert low.std() < x.std()
    assert torch.isclose(low.mean(), x.mean(), atol=0.02)
    aug = augment(x, 24, np.random.default_rng(0))
    assert aug.shape == (1, 24, 24) and aug.min() >= 0 and aug.max() <= 1


@pytest.mark.parametrize("arch", ["densenet121", "resnet50"])
def test_forward_pass_and_gradcam(arch):
    torch.manual_seed(0)
    model = build_model(arch, pretrained=False).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert model(x).shape == (2, 1)
    cam_fn = GradCAM(model, gradcam_layer(model, arch))
    cams, logits = cam_fn(x)
    cam_fn.close()
    assert cams.shape == (2, 64, 64) and logits.shape == (2,)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6


def test_build_model_rejects_unknown_arch():
    with pytest.raises(ValueError):
        build_model("vgg16", pretrained=False)


class _NotAWeight:
    """Arbitrary object: a weights-only loader must refuse to unpickle it."""


def test_checkpoint_round_trip_and_rejects_pickled_objects(tmp_path):
    # Same layout as the train stage writes.
    torch.manual_seed(0)
    model = build_model("resnet50", pretrained=False)
    path = tmp_path / "best.pt"
    torch.save(
        {"arch": "resnet50", "state_dict": model.state_dict(), "epoch": 2, "val_auroc": 0.88, "image_size": 64}, path
    )
    loaded, ckpt = load_checkpoint(path)
    assert ckpt["arch"] == "resnet50" and ckpt["epoch"] == 2 and not loaded.training
    for name, tensor in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor)

    bad = tmp_path / "bad.pt"
    torch.save({"arch": "resnet50", "state_dict": model.state_dict(), "payload": _NotAWeight()}, bad)
    with pytest.raises(Exception, match="(?i)weights.only"):
        load_checkpoint(bad)


def test_pointing_game_geometry():
    cam = np.zeros((10, 10))
    cam[2, 7] = 1  # row 2, col 7
    x, y = peak_in_original(cam, rows=1000, cols=1000)
    assert (x, y) == (750.0, 250.0)
    assert point_in_boxes(x, y, [[700, 200, 100, 100]])
    assert not point_in_boxes(x, y, [[0, 0, 100, 100]])
    assert box_area_fraction([[0, 0, 50, 100], [25, 0, 50, 100]], 100, 100) == pytest.approx(0.75)  # union
    border = np.zeros((16, 16))
    border[0, :] = 1
    assert border_mass(border) == pytest.approx(1.0)


def test_empty_cams_never_produce_nan_summary():
    # An all-zero CAM (ReLU removed every activation) has no border share.
    assert np.isnan(border_mass(np.zeros((16, 16))))
    full = np.zeros((16, 16))
    full[0, :] = 1
    mean, empty = summarise_border_mass([border_mass(full), border_mass(np.zeros((16, 16)))])
    assert mean == pytest.approx(1.0) and empty == 1
    assert summarise_border_mass([border_mass(np.zeros((16, 16)))] * 3) == (None, 3)  # was NaN before the fix
    assert summarise_border_mass([]) == (None, 0)

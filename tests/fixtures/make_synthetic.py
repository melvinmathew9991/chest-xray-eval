"""Generate a tiny SYNTHETIC dataset with the same file layout as RSNA + NIH.

Everything here is random noise and invented IDs. It contains no patient data
and exists only so tests and CI can run the pipeline end to end on a CPU.
"""

from __future__ import annotations

import json
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid


def _write_dicom(path: Path, sex: str, age: str, view: str, pixels: np.ndarray) -> None:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Invalid value for VR AS")  # mimic RSNA's "51" ages
        ds.PatientSex, ds.PatientAge, ds.ViewPosition = sex, age, view
    ds.Modality = "CR"
    ds.Rows, ds.Columns = pixels.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = pixels.tobytes()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Invalid value for VR AS")  # mimic RSNA's "51" ages
        ds.save_as(path, enforce_file_format=True)


def make_synthetic(root: Path, n_patients: int = 120, seed: int = 0, size: int = 32,
                   n_duplicates: int = 3) -> dict:
    """Write root/rsna/... and root/nih/...; return a dict of counts."""
    rng = np.random.default_rng(seed)
    rsna, nih = root / "rsna", root / "nih"
    (rsna / "stage_2_train_images").mkdir(parents=True, exist_ok=True)
    nih.mkdir(parents=True, exist_ok=True)

    label_rows, class_rows, mapping, entry = [], [], [], []
    n_images = 0
    pixel_bank: list[tuple[int, np.ndarray]] = []  # (patient, pixels) for planting duplicates
    for p in range(n_patients):
        patient_id = 10_000_000 + p
        sex = rng.choice(["M", "F"])
        for follow_up in range(int(rng.integers(1, 4))):  # 1-3 images per patient
            rsna_id = str(uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | n_images))
            nih_image = f"{patient_id:08d}_{follow_up:03d}.png"
            age = "150" if rng.random() < 0.02 else str(int(rng.integers(5, 95)))  # include outliers
            view = str(rng.choice(["PA", "AP"]))
            positive = rng.random() < (0.45 if view == "AP" else 0.15)  # AP-enriched, like the real data
            pixels = rng.integers(0, 256, (size, size), dtype=np.uint8)
            if p >= n_patients - n_duplicates and pixel_bank:  # last patients reuse another's image
                pixels = pixel_bank[0][1]
            pixel_bank.append((p, pixels))
            _write_dicom(rsna / "stage_2_train_images" / f"{rsna_id}.dcm", sex, age, view, pixels)
            if positive:
                for _ in range(int(rng.integers(1, 3))):
                    # box in original-pixel coordinates, inside the image (like RSNA's 1024 px boxes)
                    label_rows.append([rsna_id, 0.2 * size, 0.3 * size, 0.3 * size, 0.4 * size, 1])
                class_rows.append([rsna_id, "Lung Opacity"])
            else:
                label_rows.append([rsna_id, None, None, None, None, 0])
                class_rows.append([rsna_id, str(rng.choice(["Normal", "No Lung Opacity / Not Normal"]))])
            mapping.append({"subset_img_id": rsna_id, "img_id": nih_image})
            if positive:  # NIH text mining is noisy: some RSNA positives carry no pneumonia-like label
                finding = str(rng.choice(["Pneumonia", "Infiltration", "Consolidation|Effusion", "No Finding"],
                                         p=[0.4, 0.3, 0.15, 0.15]))
            else:
                finding = str(rng.choice(["No Finding", "Effusion", "Infiltration"], p=[0.6, 0.25, 0.15]))
            entry.append([nih_image, finding, follow_up, patient_id])
            n_images += 1

    pd.DataFrame(label_rows, columns=["patientId", "x", "y", "width", "height", "Target"]).to_csv(
        rsna / "stage_2_train_labels.csv", index=False)
    pd.DataFrame(class_rows, columns=["patientId", "class"]).to_csv(
        rsna / "stage_2_detailed_class_info.csv", index=False)
    with open(nih / "pneumonia-challenge-dataset-mappings_2018.json", "w", encoding="utf-8") as fh:
        json.dump(mapping, fh)
    pd.DataFrame(entry, columns=["Image Index", "Finding Labels", "Follow-up #", "Patient ID"]).to_csv(
        nih / "Data_Entry_2017.csv", index=False)
    return {"patients": n_patients, "images": n_images}


if __name__ == "__main__":
    import sys

    print(make_synthetic(Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic/raw")))

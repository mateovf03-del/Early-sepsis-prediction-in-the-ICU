"""Read Challenge 2019 patient files and create patient-disjoint splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PatientRecord:
    patient_id: str
    hospital: str
    frame: pd.DataFrame
    labels: np.ndarray
    first_positive_hour: int | None
    clinical_onset_hour: int | None
    septic_at_admission: bool


def _read_hospital(directory: Path, hospital: str) -> list[PatientRecord]:
    if not directory.is_dir():
        raise FileNotFoundError(
            f"Missing {hospital} data directory: {directory}. "
            "Download the PhysioNet Challenge 2019 training .psv files first."
        )
    paths = sorted(directory.glob("*.psv"))
    if not paths:
        raise FileNotFoundError(f"No .psv patient files found in {directory}.")

    records: list[PatientRecord] = []
    for path in paths:
        frame = pd.read_csv(path, sep="|")
        if "SepsisLabel" not in frame.columns:
            raise ValueError(f"{path} does not have a SepsisLabel column.")
        if frame.empty:
            raise ValueError(f"{path} contains no hourly records.")
        label_values = pd.to_numeric(
            frame.pop("SepsisLabel"), errors="raise"
        ).to_numpy(dtype=float)
        if not np.isfinite(label_values).all() or not np.isin(
            label_values, [0.0, 1.0]
        ).all():
            raise ValueError(f"{path} contains non-binary SepsisLabel values.")
        labels = label_values.astype(np.int64)
        positive = np.flatnonzero(labels == 1)
        first_positive = int(positive[0]) if positive.size else None
        # Challenge labels become positive six hours before clinical onset.
        onset = first_positive + 6 if first_positive is not None else None
        records.append(
            PatientRecord(
                patient_id=f"{hospital}:{path.stem}",
                hospital=hospital,
                frame=frame,
                labels=labels,
                first_positive_hour=first_positive,
                clinical_onset_hour=onset,
                septic_at_admission=bool(labels[0]),
            )
        )
    return records


def load_patients(hospital_a_dir: str | Path, hospital_b_dir: str | Path) -> list[PatientRecord]:
    """Load Hospital A and B records, preserving each patient as one unit."""
    records = _read_hospital(Path(hospital_a_dir), "A")
    records.extend(_read_hospital(Path(hospital_b_dir), "B"))
    identifiers = [record.patient_id for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Patient identifiers must be unique across both hospitals.")
    return records


def eligible_patients(
    records: Iterable[PatientRecord], exclude_septic_at_admission: bool = True
) -> list[PatientRecord]:
    """Return records eligible for incident-onset model development."""
    if exclude_septic_at_admission:
        return [r for r in records if not r.septic_at_admission]
    return list(records)


def subsample_patients(
    records: Iterable[PatientRecord], fraction: float, seed: int
) -> list[PatientRecord]:
    """Select one reproducible patient cohort before any model-specific work."""
    patient_records = list(records)
    if not 0 < fraction <= 1:
        raise ValueError("subsampling_fraction must be in (0, 1].")
    if fraction == 1 or not patient_records:
        return patient_records
    count = max(1, int(round(len(patient_records) * fraction)))
    rng = np.random.default_rng(seed)
    selected = set(rng.choice(len(patient_records), size=count, replace=False).tolist())
    return [record for i, record in enumerate(patient_records) if i in selected]


def make_patient_splits(
    records: Iterable[PatientRecord],
    train_fraction: float,
    validation_fraction: float,
    seed: int,
) -> dict[str, list[str]]:
    """Stratify at patient level by hospital and outcome; never split hourly rows."""
    records = list(records)
    if not records:
        raise ValueError("No eligible patients are available for splitting.")
    if train_fraction <= 0 or validation_fraction < 0:
        raise ValueError("Split fractions must be positive (validation may be zero).")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if test_fraction <= 0:
        raise ValueError("train_fraction + validation_fraction must be less than 1.")

    groups: dict[tuple[str, bool, bool], list[PatientRecord]] = {}
    for record in records:
        key = (record.hospital, bool(np.any(record.labels)), record.septic_at_admission)
        groups.setdefault(key, []).append(record)

    rng = np.random.default_rng(seed)
    splits: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    fractions = np.asarray([train_fraction, validation_fraction, test_fraction])
    for key in sorted(groups):
        group = groups[key]
        order = rng.permutation(len(group))
        n = len(group)
        exact = fractions * n
        counts = np.floor(exact).astype(int)
        for index in np.argsort(-(exact - counts))[: n - int(counts.sum())]:
            counts[index] += 1
        if n >= 3 and validation_fraction > 0:
            for destination in (1, 2):
                if counts[destination] == 0:
                    donor = int(np.argmax(counts))
                    counts[donor] -= 1
                    counts[destination] += 1
        cursor = 0
        for name, count in zip(splits, counts):
            splits[name].extend(group[int(i)].patient_id for i in order[cursor : cursor + count])
            cursor += int(count)
    for values in splits.values():
        values.sort()
    all_ids = [record.patient_id for record in records]
    flattened = [patient_id for values in splits.values() for patient_id in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(all_ids):
        raise RuntimeError("Patient split creation failed its disjointness/coverage check.")
    return splits


def records_for_split(
    records: Iterable[PatientRecord], patient_ids: Iterable[str]
) -> list[PatientRecord]:
    lookup = {record.patient_id: record for record in records}
    requested = list(patient_ids)
    missing = set(requested) - set(lookup)
    if missing:
        raise ValueError(f"Split file references unknown patient IDs: {sorted(missing)[:5]}")
    return [lookup[patient_id] for patient_id in requested]

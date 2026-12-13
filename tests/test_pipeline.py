from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import PatientRecord, load_patients, make_patient_splits
from src.metrics import (
    alarm_from_probabilities,
    challenge_patient_utility,
    normalized_challenge_utility,
)
from src.pipeline import load_fixed_splits, save_fixed_splits
from src.preprocessing import Preprocessor


def patient(patient_id: str, hospital: str, positive: bool, value: float) -> PatientRecord:
    labels = np.zeros(5, dtype=int)
    if positive:
        labels[2:] = 1
    return PatientRecord(
        patient_id=patient_id,
        hospital=hospital,
        frame=pd.DataFrame({"HR": [value, np.nan, value + 2, np.nan, value + 4]}),
        labels=labels,
        first_positive_hour=2 if positive else None,
        clinical_onset_hour=8 if positive else None,
        septic_at_admission=False,
    )


class PipelineTests(unittest.TestCase):
    def test_loader_estimates_onset_and_flags_admission_positive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hospital_a = root / "A"
            hospital_b = root / "B"
            hospital_a.mkdir()
            hospital_b.mkdir()
            pd.DataFrame(
                {"HR": [70, 72, 80, 85], "SepsisLabel": [0, 0, 1, 1]}
            ).to_csv(hospital_a / "p1.psv", sep="|", index=False)
            pd.DataFrame(
                {"HR": [90, 92, 95, 98], "SepsisLabel": [1, 1, 1, 1]}
            ).to_csv(hospital_b / "p1.psv", sep="|", index=False)
            records = load_patients(hospital_a, hospital_b)
        self.assertEqual(records[0].clinical_onset_hour, 8)
        self.assertFalse(records[0].septic_at_admission)
        self.assertTrue(records[1].septic_at_admission)

    def test_splits_are_disjoint_and_cover_all_patients(self):
        records = [
            patient(f"{hospital}{i}", hospital, i % 2 == 0, float(i))
            for hospital in ("A", "B")
            for i in range(20)
        ]
        splits = make_patient_splits(records, 0.7, 0.15, 11)
        values = [item for group in splits.values() for item in group]
        self.assertEqual(len(values), len(set(values)))
        self.assertEqual(set(values), {record.patient_id for record in records})
        self.assertEqual(
            splits, make_patient_splits(records, 0.7, 0.15, 11)
        )

    def test_fixed_split_ids_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            hospital_a, hospital_b = root / "A", root / "B"
            hospital_a.mkdir()
            hospital_b.mkdir()
            for hospital, directory in (("A", hospital_a), ("B", hospital_b)):
                for index in range(10):
                    labels = [0, 0, 1, 1] if index < 5 else [0, 0, 0, 0]
                    pd.DataFrame(
                        {"HR": [70, 72, 80, 85], "SepsisLabel": labels}
                    ).to_csv(directory / f"p{index}.psv", sep="|", index=False)
            config = {
                "data": {
                    "hospital_a_dir": str(hospital_a),
                    "hospital_b_dir": str(hospital_b),
                    "split_ids_path": str(root / "split_ids.json"),
                    "subsampling_fraction": 1.0,
                    "split_seed": 11,
                    "train_fraction": 0.7,
                    "validation_fraction": 0.15,
                    "exclude_septic_at_admission": True,
                }
            }
            records = load_patients(hospital_a, hospital_b)
            saved = save_fixed_splits(config, records)
            _, loaded = load_fixed_splits(config)
        self.assertEqual(
            {name: sorted(r.patient_id for r in group) for name, group in loaded.items()},
            saved,
        )

    def test_locf_masks_and_delta_are_causal(self):
        records = [patient("A0", "A", False, 10.0)]
        preprocessor = Preprocessor.fit(records, max_delta_hours=72)
        transformed = preprocessor.transform(records[0])
        values = transformed[:, 0]
        masks = transformed[:, 1]
        delta = (
            transformed[:, 2] * preprocessor.delta_scales[0]
            + preprocessor.delta_means[0]
        )
        np.testing.assert_array_equal(masks, [1, 0, 1, 0, 1])
        np.testing.assert_allclose(delta, [0, 1, 0, 1, 0], atol=1e-6)
        expected = np.asarray([10, 10, 12, 12, 14], dtype=float)
        standardized = (expected - preprocessor.value_means[0]) / preprocessor.value_scales[0]
        np.testing.assert_allclose(values, standardized)

    def test_official_utility_rewards_optimal_label_hour(self):
        labels = np.asarray([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
        at_optimal = np.zeros_like(labels)
        at_optimal[2] = 1
        early = np.zeros_like(labels)
        early[0] = 1
        perfect = np.ones_like(labels)
        no_alarm = np.zeros_like(labels)
        self.assertAlmostEqual(
            challenge_patient_utility(labels, at_optimal)
            - challenge_patient_utility(labels, no_alarm),
            1.0,
        )
        self.assertGreater(
            challenge_patient_utility(labels, early),
            challenge_patient_utility(labels, no_alarm),
        )
        self.assertLess(
            challenge_patient_utility(labels, early)
            - challenge_patient_utility(labels, no_alarm),
            1.0,
        )
        self.assertAlmostEqual(
            normalized_challenge_utility([labels], [perfect]), 1.0
        )

    def test_alarm_persistence_emits_only_first_alarm(self):
        result = alarm_from_probabilities([0.6, 0.7, 0.8, 0.2], 0.6, 2)
        np.testing.assert_array_equal(result, [0, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()

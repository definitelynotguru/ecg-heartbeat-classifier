"""Tests enforcing strict patient-level separation and 201/202 isolation."""

import pytest

from ecg_classifier.data.splits import (
    ALL_MITDB_RECORDS,
    PACED_RECORDS,
    get_split_definition,
    record_to_subject,
    verify_no_subject_overlap,
)


def test_strict_inter_patient_split_has_zero_subject_overlap():
    split = get_split_definition(mode="strict_inter_patient", exclude_paced=True)
    assert split.strict_subject_disjoint is True

    # Verify zero overlap across train, val, test at subject level
    verify_no_subject_overlap(split)
    overlaps = split.subject_overlaps()
    assert overlaps["train_val"] == set()
    assert overlaps["train_test"] == set()
    assert overlaps["val_test"] == set()

    # Verify 201 and 202 share a subject ID and sit in the same partition (train)
    assert record_to_subject("201") == record_to_subject("202") == "201_202"
    assert "201" in split.train_records
    assert "202" in split.train_records
    assert "202" not in split.test_records

    # Verify paced records excluded and all 48 records accounted for
    assert set(split.excluded_records) == set(PACED_RECORDS)
    all_assigned = set(split.train_records) | set(split.val_records) | set(split.test_records) | set(split.excluded_records)
    assert all_assigned == set(ALL_MITDB_RECORDS)
    assert len(split.train_records) == 18
    assert len(split.val_records) == 5
    assert len(split.test_records) == 21


def test_de_chazal_split_flags_201_202_subject_overlap():
    split = get_split_definition(mode="de_chazal", exclude_paced=True)
    assert split.strict_subject_disjoint is False
    overlaps = split.subject_overlaps()
    assert overlaps["train_test"] == {"201_202"}
    with pytest.raises(ValueError, match="Subject overlap detected"):
        verify_no_subject_overlap(split)

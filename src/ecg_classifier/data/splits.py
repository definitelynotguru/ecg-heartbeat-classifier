"""Patient-level dataset split definitions and overlap verification."""

from __future__ import annotations

from dataclasses import dataclass

ALL_MITDB_RECORDS: tuple[str, ...] = (
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
)

PACED_RECORDS: tuple[str, ...] = ("102", "104", "107", "217")

# Traditional de Chazal et al. (2004) 22/22 split (record-disjoint, but 201 and 202 share a subject).
DE_CHAZAL_DS1: tuple[str, ...] = (
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
    "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
)
DE_CHAZAL_DS2: tuple[str, ...] = (
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
    "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
)

# Validation subjects carved out of DS1 so all 4 classes (N, S, V, F) have meaningful support in both train and val.
DEFAULT_VAL_RECORDS: tuple[str, ...] = ("114", "205", "207", "209", "223")

# Records 201 and 202 originate from the same subject (68-year-old male).
SHARED_SUBJECT_MAP: dict[str, str] = {
    "201": "201_202",
    "202": "201_202",
}


def record_to_subject(record_id: str) -> str:
    """Return the canonical subject identifier for a MIT-BIH record ID."""
    return SHARED_SUBJECT_MAP.get(str(record_id), str(record_id))


@dataclass(frozen=True)
class SplitDefinition:
    mode: str
    train_records: tuple[str, ...]
    val_records: tuple[str, ...]
    test_records: tuple[str, ...]
    excluded_records: tuple[str, ...]
    strict_subject_disjoint: bool
    notes: str

    def subjects_by_partition(self) -> dict[str, set[str]]:
        return {
            "train": {record_to_subject(r) for r in self.train_records},
            "val": {record_to_subject(r) for r in self.val_records},
            "test": {record_to_subject(r) for r in self.test_records},
        }

    def subject_overlaps(self) -> dict[str, set[str]]:
        subs = self.subjects_by_partition()
        return {
            "train_val": subs["train"] & subs["val"],
            "train_test": subs["train"] & subs["test"],
            "val_test": subs["val"] & subs["test"],
        }


def get_split_definition(
    mode: str = "strict_inter_patient",
    exclude_paced: bool = True,
) -> SplitDefinition:
    """Build the record-level train/val/test split definition."""
    excluded = PACED_RECORDS if exclude_paced else ()
    val_set = set(DEFAULT_VAL_RECORDS)

    if mode == "strict_inter_patient":
        # Move record 202 from DS2 into the DS1 development pool so subject 201_202 stays intact.
        ds1_strict = tuple(sorted((*DE_CHAZAL_DS1, "202")))
        ds2_strict = tuple(sorted(r for r in DE_CHAZAL_DS2 if r != "202"))
        train_records = tuple(r for r in ds1_strict if r not in val_set)
        val_records = tuple(sorted(val_set))
        test_records = ds2_strict

        split = SplitDefinition(
            mode=mode,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            excluded_records=excluded,
            strict_subject_disjoint=True,
            notes=(
                "Primary strictly subject-disjoint split. Record 202 is moved into the DS1 "
                "training pool alongside record 201 (same subject). Held-out test set DS2_strict "
                "contains 21 unseen subjects."
            ),
        )
        verify_no_subject_overlap(split)
        return split

    if mode == "de_chazal":
        train_records = tuple(sorted(r for r in DE_CHAZAL_DS1 if r not in val_set))
        val_records = tuple(sorted(val_set))
        test_records = tuple(sorted(DE_CHAZAL_DS2))
        return SplitDefinition(
            mode=mode,
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            excluded_records=excluded,
            strict_subject_disjoint=False,
            notes=(
                "Traditional de Chazal et al. (2004) 22/22 record-disjoint split for literature "
                "comparison. WARNING: records 201 (train) and 202 (test) originate from the same subject."
            ),
        )

    raise ValueError(f"Unsupported split mode: {mode!r}. Expected 'strict_inter_patient' or 'de_chazal'.")


def verify_no_subject_overlap(split: SplitDefinition) -> None:
    """Raise ValueError if any subject appears in more than one partition."""
    overlaps = split.subject_overlaps()
    non_empty = {pair: sorted(subs) for pair, subs in overlaps.items() if subs}
    if non_empty:
        raise ValueError(f"Subject overlap detected across partitions: {non_empty}")

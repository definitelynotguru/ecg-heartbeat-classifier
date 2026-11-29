"""Tests for AAMI EC57 annotation mapping and audit counts."""

from ecg_classifier.data.annotations import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    audit_annotation_symbols,
    map_symbol_to_aami,
    map_symbol_to_target,
)


def test_aami_symbol_mappings():
    for sym in ("N", "L", "R", "e", "j"):
        assert map_symbol_to_aami(sym) == "N"
        assert map_symbol_to_target(sym) == 0

    for sym in ("A", "a", "J", "S"):
        assert map_symbol_to_aami(sym) == "S"
        assert map_symbol_to_target(sym) == 1

    for sym in ("V", "E"):
        assert map_symbol_to_aami(sym) == "V"
        assert map_symbol_to_target(sym) == 2

    assert map_symbol_to_aami("F") == "F"
    assert map_symbol_to_target("F") == 3

    for sym in ("/", "f", "Q"):
        assert map_symbol_to_aami(sym) == "Q"
        assert map_symbol_to_target(sym) is None

    for non_beat in ("+", "~", "|", "[", "!", "]", "x", '"'):
        assert map_symbol_to_aami(non_beat) is None
        assert map_symbol_to_target(non_beat) is None


def test_class_encoding_roundtrip():
    assert CLASS_NAMES == ("N", "S", "V", "F")
    for idx, name in enumerate(CLASS_NAMES):
        assert CLASS_TO_IDX[name] == idx
        assert IDX_TO_CLASS[idx] == name


def test_audit_annotation_symbols_counts_all_categories():
    symbols = ["N", "L", "A", "V", "F", "/", "Q", "+", "~", "N"]
    audit = audit_annotation_symbols(symbols)
    assert audit["total_annotations"] == 10
    assert audit["target_counts"] == {"N": 3, "S": 1, "V": 1, "F": 1}
    assert audit["total_target_beats"] == 6
    assert audit["excluded_q_total"] == 2
    assert audit["excluded_q_by_symbol"] == {"/": 1, "Q": 1}
    assert audit["excluded_non_beat_total"] == 2
    assert audit["excluded_non_beat_by_symbol"] == {"+": 1, "~": 1}

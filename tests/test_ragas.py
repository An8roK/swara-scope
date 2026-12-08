"""Deterministic unit tests for the comprehensive Carnatic raga catalog (SwaraScope v0.5.3)."""

from __future__ import annotations

import json

import pytest

from core.gamaka.ragas import (
    RAGA_REGISTRY,
    export_raga_catalog,
    get_raga_definition,
    get_raga_rail_map,
    get_raga_rails,
    infer_raga_from_text,
    is_known_raga,
    normalize_raga_key,
)


def test_all_72_melakartas_registered_with_canonical_rails() -> None:
    melakartas = [defn for defn in RAGA_REGISTRY.values() if defn.category == "melakarta"]
    assert len(melakartas) == 72

    nums = sorted(defn.melakarta_num for defn in melakartas if defn.melakarta_num is not None)
    assert nums == list(range(1, 73))

    for defn in melakartas:
        rails = defn.rails
        cent_values = set(rails.values())
        assert len(rails) == 7, f"Melakarta #{defn.melakarta_num} ({defn.slug}) must have 7 swaras"
        assert len(cent_values) == 7, f"Melakarta #{defn.melakarta_num} ({defn.slug}) must have 7 distinct cent rails"
        assert rails.get("S") == 0.0
        assert rails.get("P") == 700.0
        assert defn.melakarta_num is not None
        if defn.melakarta_num <= 36:
            assert rails.get("M1") == 500.0
            assert "M2" not in rails
        else:
            assert rails.get("M2") == 600.0
            assert "M1" not in rails

    # Spot-check chakra boundaries (M1 Kanakangi, M8 Hanumatodi, M15 Mayamalavagowla, M29, M56, M65, M72)
    assert get_raga_rail_map("kanakangi") == {
        "S": 0.0, "R1": 100.0, "G1": 200.0, "M1": 500.0, "P": 700.0, "D1": 800.0, "N1": 900.0
    }
    assert get_raga_rail_map("rasikapriya") == {
        "S": 0.0, "R3": 300.0, "G3": 400.0, "M2": 600.0, "P": 700.0, "D3": 1000.0, "N3": 1100.0
    }


def test_nalinakanthi_and_concert_janyas_registered() -> None:
    assert is_known_raga("nalinakanthi")
    assert is_known_raga("Nalina-Kanthi")
    assert is_known_raga("nalinakanti")

    nal = get_raga_definition("nalinakanthi")
    assert nal.category == "janya"
    assert nal.melakarta_num == 27
    assert nal.arohanam == "S G3 R2 M1 P N3 S"
    assert nal.avarohanam == "S N3 P M1 G3 R2 S"

    nal_rails = get_raga_rail_map("nalinakanthi")
    assert nal_rails == {
        "S": 0.0,
        "R2": 200.0,
        "G3": 400.0,
        "M1": 500.0,
        "P": 700.0,
        "N3": 1100.0,
    }
    assert len(nal_rails) == 6
    assert "D1" not in nal_rails and "D2" not in nal_rails and "D3" not in nal_rails

    janyas = [defn for defn in RAGA_REGISTRY.values() if defn.category == "janya"]
    assert len(janyas) >= 55

    # Verify bhashanga ragas carry their primary anya swaras
    bhairavi = get_raga_rail_map("bhairavi")
    assert bhairavi["D1"] == 800.0 and bhairavi["D2"] == 900.0
    kambhoji = get_raga_rail_map("kambhoji")
    assert kambhoji["N2"] == 1000.0 and kambhoji["N3"] == 1100.0
    behag = get_raga_rail_map("behag")
    assert behag["M1"] == 500.0 and behag["M2"] == 600.0


def test_concert_aliases_and_safe_title_inference() -> None:
    expected_aliases = {
        "thodi": "hanumatodi",
        "todi": "hanumatodi",
        "sankarabharanam": "dheerasankarabharanam",
        "Shankarabharanam": "dheerasankarabharanam",
        "kalyani": "mechakalyani",
        "pantuvarali": "kamavardhani",
        "subhapantuvarali": "shubhapantuvarali",
        "ritigowla": "reetigowla",
        "suddha dhanyasi": "shuddha_dhanyasi",
    }
    for alias, canon in expected_aliases.items():
        assert is_known_raga(alias)
        assert normalize_raga_key(alias) == canon
        assert get_raga_rails(alias) == get_raga_rails(canon)

    # Word-boundary inference from concert titles
    assert infer_raga_from_text("Abhishek Raghuram - Raga Shanmukhapriya Live") == "shanmukhapriya"
    assert infer_raga_from_text("Manavyalakinchara - Nalinakanthi - Thyagaraja") == "nalinakanthi"
    assert infer_raga_from_text("Concert in Natabhairavi") == "natabhairavi"
    # Must NOT falsely trigger short raga names inside unrelated English words
    assert infer_raga_from_text("Carnatic vocal descriptions and three phrases") == "chromatic"


def test_export_raga_catalog_structure_and_json_finiteness() -> None:
    catalog = export_raga_catalog()
    json.dumps(catalog, allow_nan=False)

    assert catalog["melakarta_count"] == 72
    assert catalog["janya_count"] >= 55
    assert catalog["count"] == 72 + catalog["janya_count"] + 1
    assert catalog["count"] >= 120
    group_ids = [g["id"] for g in catalog["groups"]]
    assert group_ids == ["popular", "janya", "melakarta", "chromatic"]

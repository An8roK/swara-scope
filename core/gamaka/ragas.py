"""Comprehensive Carnatic raga swara rail catalog for SwaraScope v0.5.3.

Pure headless registry (stdlib + numpy only) covering:
- All 72 Melakarta parent scales systematically generated from the 12-chakra x 6-raga scheme
- 64 essential concert Janya ragas (including Nalinakanthi and bhashanga anya swaras)
- Chromatic 12-TET fallback
- Common concert spelling aliases, word-boundary title inference, nearest-rail queries,
  and dwell-filtered counting of distinct raga scale degrees crossed by a melodic gesture.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

# Complete 16-name Carnatic swara-to-12TET-cent mapping (includes vivadi enharmonics G1/R3/N1/D3)
SWARA_TO_CENTS: dict[str, float] = {
    "S": 0.0,
    "R1": 100.0,
    "R2": 200.0,
    "G1": 200.0,
    "R3": 300.0,
    "G2": 300.0,
    "G3": 400.0,
    "M1": 500.0,
    "M2": 600.0,
    "P": 700.0,
    "D1": 800.0,
    "D2": 900.0,
    "N1": 900.0,
    "D3": 1000.0,
    "N2": 1000.0,
    "N3": 1100.0,
}

# Canonical 12-TET display labels for chromatic pitch classes
SWARA_NAMES_12TET: dict[int, str] = {
    0: "S",
    100: "R1",
    200: "R2",
    300: "G2",
    400: "G3",
    500: "M1",
    600: "M2",
    700: "P",
    800: "D1",
    900: "D2",
    1000: "N2",
    1100: "N3",
}

_RG_PAIRS: tuple[tuple[str, str], ...] = (
    ("R1", "G1"),
    ("R1", "G2"),
    ("R1", "G3"),
    ("R2", "G2"),
    ("R2", "G3"),
    ("R3", "G3"),
)

_DN_PAIRS: tuple[tuple[str, str], ...] = (
    ("D1", "N1"),
    ("D1", "N2"),
    ("D1", "N3"),
    ("D2", "N2"),
    ("D2", "N3"),
    ("D3", "N3"),
)

# Canonical 72 Melakarta catalog: (melakarta_num, slug, display_name)
_MELAKARTA_NAMES: tuple[tuple[int, str, str], ...] = (
    # Chakra 1: Indu (M1, R1, G1)
    (1, "kanakangi", "Kanakangi"),
    (2, "ratnangi", "Ratnangi"),
    (3, "ganamurti", "Ganamurti"),
    (4, "vanaspati", "Vanaspati"),
    (5, "manavati", "Manavati"),
    (6, "tanarupi", "Tanarupi"),
    # Chakra 2: Netra (M1, R1, G2)
    (7, "senavati", "Senavati"),
    (8, "hanumatodi", "Hanumatodi (Thodi)"),
    (9, "dhenuka", "Dhenuka"),
    (10, "natakapriya", "Natakapriya"),
    (11, "kokilapriya", "Kokilapriya"),
    (12, "rupavati", "Rupavati"),
    # Chakra 3: Agni (M1, R1, G3)
    (13, "gayakapriya", "Gayakapriya"),
    (14, "vakulabharanam", "Vakulabharanam"),
    (15, "mayamalavagowla", "Mayamalavagowla"),
    (16, "chakravakam", "Chakravakam"),
    (17, "suryakantam", "Suryakantam"),
    (18, "hatakambari", "Hatakambari"),
    # Chakra 4: Veda (M1, R2, G2)
    (19, "jhankaradhwani", "Jhankaradhwani"),
    (20, "natabhairavi", "Natabhairavi"),
    (21, "keeravani", "Keeravani"),
    (22, "kharaharapriya", "Kharaharapriya"),
    (23, "gowrimanohari", "Gowrimanohari"),
    (24, "varunapriya", "Varunapriya"),
    # Chakra 5: Bana (M1, R2, G3)
    (25, "mararanjani", "Mararanjani"),
    (26, "charukesi", "Charukesi"),
    (27, "sarasangi", "Sarasangi"),
    (28, "harikambhoji", "Harikambhoji"),
    (29, "dheerasankarabharanam", "Dheerasankarabharanam (Sankarabharanam)"),
    (30, "naganandini", "Naganandini"),
    # Chakra 6: Rutu (M1, R3, G3)
    (31, "yagapriya", "Yagapriya"),
    (32, "ragavardhani", "Ragavardhani"),
    (33, "gangeyabhushani", "Gangeyabhushani"),
    (34, "vagadheeswari", "Vagadheeswari"),
    (35, "shulini", "Shulini"),
    (36, "chalanata", "Chalanata"),
    # Chakra 7: Rishi (M2, R1, G1)
    (37, "salagam", "Salagam"),
    (38, "jalarnavam", "Jalarnavam"),
    (39, "jhalavarali", "Jhalavarali"),
    (40, "navaneetam", "Navaneetam"),
    (41, "pavani", "Pavani"),
    (42, "raghupriya", "Raghupriya"),
    # Chakra 8: Vasu (M2, R1, G2)
    (43, "gavambhodi", "Gavambhodi"),
    (44, "bhavapriya", "Bhavapriya"),
    (45, "shubhapantuvarali", "Shubhapantuvarali"),
    (46, "shadvidhamargini", "Shadvidhamargini"),
    (47, "suvarnangi", "Suvarnangi"),
    (48, "divyamani", "Divyamani"),
    # Chakra 9: Brahma (M2, R1, G3)
    (49, "dhavalambari", "Dhavalambari"),
    (50, "namanarayani", "Namanarayani"),
    (51, "kamavardhani", "Kamavardhani (Pantuvarali)"),
    (52, "ramapriya", "Ramapriya"),
    (53, "gamanashrama", "Gamanashrama"),
    (54, "vishwambhari", "Vishwambhari"),
    # Chakra 10: Disi (M2, R2, G2)
    (55, "shyamalangi", "Shyamalangi"),
    (56, "shanmukhapriya", "Shanmukhapriya"),
    (57, "simhendramadhyamam", "Simhendramadhyamam"),
    (58, "hemavati", "Hemavati"),
    (59, "dharmavati", "Dharmavati"),
    (60, "neethimathi", "Neethimathi"),
    # Chakra 11: Rudra (M2, R2, G3)
    (61, "kantamani", "Kantamani"),
    (62, "rishabhapriya", "Rishabhapriya"),
    (63, "latangi", "Latangi"),
    (64, "vachaspati", "Vachaspati"),
    (65, "mechakalyani", "Mechakalyani (Kalyani)"),
    (66, "chitrambari", "Chitrambari"),
    # Chakra 12: Aditya (M2, R3, G3)
    (67, "sucharitra", "Sucharitra"),
    (68, "jyotiswarupini", "Jyotiswarupini"),
    (69, "dhatuvardhani", "Dhatuvardhani"),
    (70, "nasikabhushani", "Nasikabhushani"),
    (71, "kosalam", "Kosalam"),
    (72, "rasikapriya", "Rasikapriya"),
)

# 64 essential concert Janya ragas:
# (slug, display_name, parent_melakarta_num, arohanam, avarohanam, ordered_swara_tokens)
_JANYA_SPECS: tuple[tuple[str, str, int, str, str, tuple[str, ...]], ...] = (
    ("nalinakanthi", "Nalinakanthi", 27, "S G3 R2 M1 P N3 S", "S N3 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "N3")),
    ("abheri", "Abheri", 22, "S G2 M1 P N2 S", "S N2 D2 P M1 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D2", "N2")),
    ("abhogi", "Abhogi", 22, "S R2 G2 M1 D2 S", "S D2 M1 G2 R2 S", ("S", "R2", "G2", "M1", "D2")),
    ("ahiri", "Ahiri", 14, "S R1 S G3 M1 P D1 N2 S", "S N2 D1 P M1 G3 R1 S", ("S", "R1", "R2", "G2", "G3", "M1", "P", "D1", "D2", "N2")),
    ("amritavarshini", "Amritavarshini", 66, "S G3 M2 P N3 S", "S N3 P M2 G3 S", ("S", "G3", "M2", "P", "N3")),
    ("anandabhairavi", "Anandabhairavi", 20, "S G2 R2 G2 M1 P D2 P S", "S N2 D2 P M1 G2 R2 S", ("S", "R2", "G2", "G3", "M1", "P", "D1", "D2", "N2", "N3")),
    ("arabhi", "Arabhi", 29, "S R2 M1 P D2 S", "S N3 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N3")),
    ("athana", "Athana", 29, "S R2 M1 P N3 S", "S N3 D2 P M1 P G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("bahudari", "Bahudari", 28, "S G3 M1 P D2 N2 S", "S N2 P M1 G3 S", ("S", "G3", "M1", "P", "D2", "N2")),
    ("begada", "Begada", 29, "S G3 R2 G3 M1 P D2 N2 D2 P S", "S N3 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "M2", "P", "D2", "N2", "N3")),
    ("behag", "Behag", 29, "S G3 M1 P N3 D2 N3 S", "S N3 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "M2", "P", "D2", "N2", "N3")),
    ("bhairavi", "Bhairavi", 20, "S R2 G2 M1 P D2 N2 S", "S N2 D1 P M1 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D1", "D2", "N2")),
    ("bilahari", "Bilahari", 29, "S R2 G3 P D2 S", "S N3 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("bindumalini", "Bindumalini", 16, "S G3 R1 G3 M1 P N2 S", "S N2 S D2 P G3 R1 S", ("S", "R1", "G3", "M1", "P", "D2", "N2")),
    ("brindavana_saranga", "Brindavana Saranga", 22, "S R2 M1 P N3 S", "S N2 P M1 R2 G2 R2 S", ("S", "R2", "G2", "M1", "P", "N2", "N3")),
    ("chenchurutti", "Chenchurutti", 28, "D2 S R2 G3 M1 P D2 N2", "N2 D2 P M1 G3 R2 S N2 D2 P", ("S", "R2", "G3", "M1", "P", "D2", "N2")),
    ("darbar", "Darbar", 22, "S R2 M1 P D2 N2 S", "S N2 D2 P M1 R2 G2 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D2", "N2")),
    ("desh", "Desh", 28, "S R2 M1 P N3 S", "S N2 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("devagandhari", "Devagandhari", 29, "S R2 M1 P D2 S", "S N3 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("dhanyasi", "Dhanyasi", 8, "S G2 M1 P N2 S", "S N2 D1 P M1 G2 R1 S", ("S", "R1", "G2", "M1", "P", "D1", "N2")),
    ("gambhira_nata", "Gambhira Nata", 36, "S G3 M1 P N3 S", "S N3 P M1 G3 S", ("S", "G3", "M1", "P", "N3")),
    ("hamsadhwani", "Hamsadhwani", 29, "S R2 G3 P N3 S", "S N3 P G3 R2 S", ("S", "R2", "G3", "P", "N3")),
    ("hamsanadam", "Hamsanadam", 60, "S R2 M2 P N3 S", "S N3 P M2 R2 S", ("S", "R2", "M2", "P", "N3")),
    ("hamsanandi", "Hamsanandi", 53, "S R1 G3 M2 D2 N3 S", "S N3 D2 M2 G3 R1 S", ("S", "R1", "G3", "M2", "D2", "N3")),
    ("hindolam", "Hindolam", 20, "S G2 M1 D1 N2 S", "S N2 D1 M1 G2 S", ("S", "G2", "M1", "D1", "N2")),
    ("huseni", "Huseni", 22, "S R2 G2 M1 P N2 D2 M1 P N2 S", "S N2 D1 P M1 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D1", "D2", "N2")),
    ("jonpuri", "Jonpuri", 20, "S R2 M1 P D1 N2 S", "S N2 D1 P M1 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D1", "N2")),
    ("kaanada", "Kaanada", 22, "S R2 G2 M1 D2 N2 S", "S N2 P M1 G2 M1 R2 S", ("S", "R2", "G2", "M1", "P", "D2", "N2")),
    ("kambhoji", "Kambhoji", 28, "S R2 G3 M1 P D2 S", "S N2 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("kapi", "Kapi", 22, "S R2 M1 P N3 S", "S N2 D2 N2 P M1 G2 R2 S", ("S", "R2", "G2", "G3", "M1", "P", "D1", "D2", "N2", "N3")),
    ("kedaram", "Kedaram", 29, "S M1 G3 M1 P N3 S", "S N3 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "N3")),
    ("kedaragowla", "Kedaragowla", 28, "S R2 M1 P N2 S", "S N2 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2")),
    ("khamas", "Khamas", 28, "S M1 G3 M1 P D2 N2 S", "S N2 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("kuntalavarali", "Kuntalavarali", 28, "S M1 P D2 N2 D2 S", "S N2 D2 P M1 S", ("S", "M1", "P", "D2", "N2")),
    ("lalita", "Lalita", 15, "S R1 G3 M1 D1 N3 S", "S N3 D1 M1 G3 R1 S", ("S", "R1", "G3", "M1", "D1", "N3")),
    ("madhyamavati", "Madhyamavati", 22, "S R2 M1 P N2 S", "S N2 P M1 R2 S", ("S", "R2", "M1", "P", "N2")),
    ("malahari", "Malahari", 15, "S R1 M1 P D1 S", "S D1 P M1 G3 R1 S", ("S", "R1", "G3", "M1", "P", "D1")),
    ("mohanam", "Mohanam", 28, "S R2 G3 P D2 S", "S D2 P G3 R2 S", ("S", "R2", "G3", "P", "D2")),
    ("mukhari", "Mukhari", 22, "S R2 M1 P N2 D2 S", "S N2 D1 P M1 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D1", "D2", "N2")),
    ("nata", "Nata", 36, "S R3 G3 M1 P D3 N3 S", "S N3 P M1 R3 S", ("S", "R3", "G3", "M1", "P", "D3", "N3")),
    ("natakuranji", "Natakuranji", 28, "S R2 G3 M1 N2 D2 N2 P D2 N2 S", "S N2 D2 M1 G3 S", ("S", "R2", "G3", "M1", "P", "D2", "N2")),
    ("neelambari", "Neelambari", 29, "S R2 G3 M1 P D2 P N3 S", "S N3 P M1 G3 R2 G3 S", ("S", "R2", "G3", "M1", "P", "D2", "N2", "N3")),
    ("poorvikalyani", "Poorvikalyani", 53, "S R1 G3 M2 P D2 P S", "S N3 D2 P M2 G3 R1 S", ("S", "R1", "G3", "M2", "P", "D2", "N3")),
    ("punnagavarali", "Punnagavarali", 8, "N2 S R1 G2 M1 P D1 N2", "N2 D1 P M1 G2 R1 S N2", ("S", "R1", "G2", "M1", "P", "D1", "N2")),
    ("ranjani", "Ranjani", 59, "S R2 G2 M2 D2 S", "S N3 D2 M2 G2 S", ("S", "R2", "G2", "M2", "D2", "N3")),
    ("reetigowla", "Reetigowla", 22, "S G2 R2 G2 M1 N2 D2 M1 N2 N2 S", "S N2 D2 M1 G2 M1 P M1 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D2", "N2")),
    ("revati", "Revati", 2, "S R1 M1 P N2 S", "S N2 P M1 R1 S", ("S", "R1", "M1", "P", "N2")),
    ("sahana", "Sahana", 28, "S R2 G3 M1 P M1 D2 N2 S", "S N2 D2 P M1 G3 M1 R2 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2")),
    ("sama", "Sama", 28, "S R2 M1 P D2 S", "S D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2")),
    ("saranga", "Saranga", 65, "S R2 G3 M2 P D2 N3 S", "S N3 D2 P M2 R2 G3 M1 R2 S", ("S", "R2", "G3", "M1", "M2", "P", "D2", "N3")),
    ("saraswati", "Saraswati", 64, "S R2 M2 P D2 S", "S N2 D2 P M2 R2 S", ("S", "R2", "M2", "P", "D2", "N2")),
    ("saveri", "Saveri", 15, "S R1 M1 P D1 S", "S N3 D1 P M1 G3 R1 S", ("S", "R1", "G3", "M1", "P", "D1", "N3")),
    ("shivaranjani", "Shivaranjani", 22, "S R2 G2 P D2 S", "S D2 P G2 R2 S", ("S", "R2", "G2", "P", "D2")),
    ("shree", "Shree", 22, "S R2 M1 P N2 S", "S N2 P D2 N2 P M1 R2 G2 R2 S", ("S", "R2", "G2", "M1", "P", "D2", "N2")),
    ("shuddha_dhanyasi", "Shuddha Dhanyasi", 22, "S G2 M1 P N2 S", "S N2 P M1 G2 S", ("S", "G2", "M1", "P", "N2")),
    ("shuddha_saveri", "Shuddha Saveri", 29, "S R2 M1 P D2 S", "S D2 P M1 R2 S", ("S", "R2", "M1", "P", "D2")),
    ("sindhubhairavi", "Sindhubhairavi", 8, "S R2 G2 M1 G2 P D1 N2 S", "N2 D1 P M1 G2 R1 S N2 S", ("S", "R1", "R2", "G2", "G3", "M1", "P", "D1", "D2", "N2", "N3")),
    ("sriranjani", "Sriranjani", 22, "S R2 G2 M1 D2 N2 S", "S N2 D2 M1 G2 R2 S", ("S", "R2", "G2", "M1", "D2", "N2")),
    ("surati", "Surati", 28, "S R2 M1 P N2 S", "S N2 D2 P M1 G3 P M1 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2")),
    ("valaji", "Valaji", 28, "S G3 P D2 N2 S", "S N2 D2 P G3 S", ("S", "G3", "P", "D2", "N2")),
    ("vasantha", "Vasantha", 17, "S M1 G3 M1 D2 N3 S", "S N3 D2 M1 G3 R1 S", ("S", "R1", "G3", "M1", "D2", "N3")),
    ("vegavahini", "Vegavahini", 16, "S R1 G3 M1 P D2 N2 D2 S", "S N2 D2 P M1 G3 R1 S", ("S", "R1", "G3", "M1", "P", "D2", "N2")),
    ("yadukulakambhoji", "Yadukulakambhoji", 28, "S R2 M1 P D2 S", "S N2 D2 P M1 G3 R2 S", ("S", "R2", "G3", "M1", "P", "D2", "N2")),
    ("yamuna_kalyani", "Yamuna Kalyani", 65, "S R2 G3 P M2 P D2 S", "S D2 P M2 P G3 M1 R2 S", ("S", "R2", "G3", "M1", "M2", "P", "D2")),
)

# Featured concert favorites shown at top of the UI picker
POPULAR_CONCERT_SLUGS: tuple[str, ...] = (
    "shanmukhapriya",
    "hanumatodi",
    "dheerasankarabharanam",
    "mechakalyani",
    "bhairavi",
    "kharaharapriya",
    "kambhoji",
    "mayamalavagowla",
    "nalinakanthi",
    "mohanam",
    "hamsadhwani",
    "hindolam",
    "abheri",
    "abhogi",
    "anandabhairavi",
    "begada",
    "bilahari",
    "charukesi",
    "kamavardhani",
    "kapi",
    "keeravani",
    "madhyamavati",
    "poorvikalyani",
    "reetigowla",
    "sahana",
    "saveri",
    "shuddha_dhanyasi",
    "simhendramadhyamam",
)

# Legacy v0.2.1 short slugs preserved for backward compatibility
LEGACY_RAGA_SLUGS: frozenset[str] = frozenset(
    {
        "chromatic",
        "shanmukhapriya",
        "thodi",
        "sankarabharanam",
        "bhairavi",
        "kalyani",
        "mayamalavagowla",
    }
)


@dataclass(frozen=True)
class RagaDefinition:
    """Structured metadata and tonic-relative cent rails for one Carnatic raga."""

    slug: str
    display_name: str
    category: str  # "melakarta" | "janya" | "chromatic"
    melakarta_num: int | None
    arohanam: str
    avarohanam: str
    rails: dict[str, float]
    swara_summary: str

    def to_dict(self, aliases: tuple[str, ...] = ()) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "display_name": self.display_name,
            "category": self.category,
            "melakarta_num": self.melakarta_num,
            "arohanam": self.arohanam,
            "avarohanam": self.avarohanam,
            "rails": dict(self.rails),
            "swara_summary": self.swara_summary,
            "aliases": list(aliases),
        }


def _clean_raga_token(raga: str | None) -> str:
    if not raga:
        return ""
    return re.sub(r"[^a-z0-9]+", "", raga.strip().lower())


def _build_rails_dict(tokens: tuple[str, ...]) -> dict[str, float]:
    ordered = sorted(tokens, key=lambda tok: (SWARA_TO_CENTS[tok], tok))
    return {tok: float(SWARA_TO_CENTS[tok]) for tok in ordered}


def _build_raga_registry() -> dict[str, RagaDefinition]:
    registry: dict[str, RagaDefinition] = {}

    # 1. Chromatic fallback
    chrom_tokens = ("S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3")
    chrom_rails = _build_rails_dict(chrom_tokens)
    registry["chromatic"] = RagaDefinition(
        slug="chromatic",
        display_name="None (Chromatic)",
        category="chromatic",
        melakarta_num=None,
        arohanam="S R1 R2 G2 G3 M1 M2 P D1 D2 N2 N3 S",
        avarohanam="S N3 N2 D2 D1 P M2 M1 G3 G2 R2 R1 S",
        rails=chrom_rails,
        swara_summary="12-TET Chromatic",
    )

    # 2. All 72 Melakartas (12 chakras x 6 ragas)
    for num, slug, display_name in _MELAKARTA_NAMES:
        zero_idx = num - 1
        m_tok = "M1" if num <= 36 else "M2"
        in_half = zero_idx % 36
        rg_idx = in_half // 6
        dn_idx = in_half % 6
        r_tok, g_tok = _RG_PAIRS[rg_idx]
        d_tok, n_tok = _DN_PAIRS[dn_idx]
        tokens = ("S", r_tok, g_tok, m_tok, "P", d_tok, n_tok)
        rails = _build_rails_dict(tokens)
        aro = f"S {r_tok} {g_tok} {m_tok} P {d_tok} {n_tok} S"
        ava = f"S {n_tok} {d_tok} P {m_tok} {g_tok} {r_tok} S"
        registry[slug] = RagaDefinition(
            slug=slug,
            display_name=display_name,
            category="melakarta",
            melakarta_num=num,
            arohanam=aro,
            avarohanam=ava,
            rails=rails,
            swara_summary=" ".join(tokens),
        )

    # 3. 64 Concert Janya Ragas
    for slug, display_name, parent_num, aro, ava, tokens in _JANYA_SPECS:
        rails = _build_rails_dict(tokens)
        registry[slug] = RagaDefinition(
            slug=slug,
            display_name=display_name,
            category="janya",
            melakarta_num=parent_num,
            arohanam=aro,
            avarohanam=ava,
            rails=rails,
            swara_summary=" ".join(tokens),
        )

    return registry


RAGA_REGISTRY: dict[str, RagaDefinition] = _build_raga_registry()

# Common concert spelling aliases -> canonical registry slug
RAGA_ALIASES: dict[str, str] = {
    "none": "chromatic",
    "thodi": "hanumatodi",
    "todi": "hanumatodi",
    "hanumathodi": "hanumatodi",
    "sankarabharanam": "dheerasankarabharanam",
    "shankarabharanam": "dheerasankarabharanam",
    "dhirasankarabharanam": "dheerasankarabharanam",
    "kalyani": "mechakalyani",
    "pantuvarali": "kamavardhani",
    "panthuvarali": "kamavardhani",
    "subhapantuvarali": "shubhapantuvarali",
    "subhapanthuvarali": "shubhapantuvarali",
    "shubhapanthuvarali": "shubhapantuvarali",
    "mayamalavagaula": "mayamalavagowla",
    "harikamboji": "harikambhoji",
    "kamboji": "kambhoji",
    "kambodhi": "kambhoji",
    "yadukulakamboji": "yadukulakambhoji",
    "yadukulakambodhi": "yadukulakambhoji",
    "kiravani": "keeravani",
    "charukeshi": "charukesi",
    "simhendramadhyama": "simhendramadhyamam",
    "hemavathi": "hemavati",
    "dharmavathi": "dharmavati",
    "vachaspathi": "vachaspati",
    "lathangi": "latangi",
    "gaurimanohari": "gowrimanohari",
    "nalinakanti": "nalinakanthi",
    "ritigowla": "reetigowla",
    "reetigaula": "reetigowla",
    "ritigaula": "reetigowla",
    "kedaragaula": "kedaragowla",
    "suddhadhanyasi": "shuddha_dhanyasi",
    "shuddhadhanyasi": "shuddha_dhanyasi",
    "suddhasaveri": "shuddha_saveri",
    "shuddhasaveri": "shuddha_saveri",
    "sri": "shree",
    "sriraga": "shree",
    "kanada": "kaanada",
    "atana": "athana",
    "purvikalyani": "poorvikalyani",
    "poorvakalyani": "poorvikalyani",
    "nilambari": "neelambari",
    "vasanta": "vasantha",
    "sivaranjani": "shivaranjani",
    "amrutavarshini": "amritavarshini",
    "amruthavarshini": "amritavarshini",
    "brindavanasaranga": "brindavana_saranga",
    "brindavani": "brindavana_saranga",
    "gambhiranata": "gambhira_nata",
    "yamunakalyani": "yamuna_kalyani",
    "yaman": "yamuna_kalyani",
    "senchurutti": "chenchurutti",
    "jinjhoti": "chenchurutti",
    "nattai": "nata",
    "naata": "nata",
    "sri_ranjani": "sriranjani",
    "shriranjani": "sriranjani",
    "sindubhairavi": "sindhubhairavi",
    "nithimathi": "neethimathi",
    "neetimati": "neethimathi",
    "chalanatta": "chalanata",
    "vagadhiswari": "vagadheeswari",
    "kanakambari": "kanakangi",
}

# Build normalized lookup map: cleaned_token -> canonical slug
_CLEAN_TOKEN_TO_SLUG: dict[str, str] = {}
for _slug in RAGA_REGISTRY:
    _CLEAN_TOKEN_TO_SLUG[_clean_raga_token(_slug)] = _slug
for _alias, _target in RAGA_ALIASES.items():
    _CLEAN_TOKEN_TO_SLUG[_clean_raga_token(_alias)] = _target

# Reverse alias map: canonical_slug -> tuple of human-facing aliases
_SLUG_TO_ALIASES: dict[str, tuple[str, ...]] = {}
for _alias, _target in RAGA_ALIASES.items():
    if _alias != "none":
        _SLUG_TO_ALIASES.setdefault(_target, ())
        _SLUG_TO_ALIASES[_target] = (*_SLUG_TO_ALIASES[_target], _alias)

# Backward-compatible cent-rail dict (includes canonical slugs + v0.2.1 legacy slugs)
RAGA_RAILS_CENTS: dict[str, tuple[float, ...]] = {
    slug: tuple(sorted({float(c) for c in defn.rails.values()}))
    for slug, defn in RAGA_REGISTRY.items()
}
for _legacy in LEGACY_RAGA_SLUGS:
    if _legacy not in RAGA_RAILS_CENTS:
        _canon = _CLEAN_TOKEN_TO_SLUG[_clean_raga_token(_legacy)]
        RAGA_RAILS_CENTS[_legacy] = RAGA_RAILS_CENTS[_canon]

# Pre-compiled word-boundary matcher for safe title-based raga inference (longest tokens first)
_INFER_CANDIDATES: list[tuple[str, str]] = []
for _slug, _defn in RAGA_REGISTRY.items():
    if _slug == "chromatic":
        continue
    _INFER_CANDIDATES.append((_slug.replace("_", " "), _slug))
    if "_" in _slug:
        _INFER_CANDIDATES.append((_slug.replace("_", ""), _slug))
for _alias, _target in RAGA_ALIASES.items():
    if _target != "chromatic" and len(_alias) >= 4:
        _INFER_CANDIDATES.append((_alias.replace("_", " "), _target))
# Deduplicate and sort longest-first so "natabhairavi" matches before "bhairavi" or "nata"
_seen_pat: set[str] = set()
_INFER_REGEXES: list[tuple[re.Pattern[str], str]] = []
for _term, _slug in sorted(_INFER_CANDIDATES, key=lambda kv: (-len(kv[0]), kv[0])):
    if _term in _seen_pat or len(_term) < 4:
        continue
    _seen_pat.add(_term)
    _INFER_REGEXES.append((re.compile(rf"(?<![a-z0-9]){re.escape(_term)}(?![a-z0-9])", re.IGNORECASE), _slug))


def is_known_raga(raga: str | None) -> bool:
    """Return True if ``raga`` matches any registered Melakarta, Janya, alias, or ``chromatic``."""
    key = _clean_raga_token(raga)
    if key in ("none", "chromatic"):
        return True
    return key in _CLEAN_TOKEN_TO_SLUG


def normalize_raga_key(raga: str | None) -> str:
    """Resolve a user/API raga name or alias to its canonical registry slug, else ``'chromatic'``."""
    if not raga:
        return "chromatic"
    key = _clean_raga_token(raga)
    if key in ("", "none", "auto"):
        return "chromatic"
    if key in _CLEAN_TOKEN_TO_SLUG:
        return _CLEAN_TOKEN_TO_SLUG[key]
    # Word-boundary fallback for strings like "Raga Shanmukhapriya"
    inferred = infer_raga_from_text(raga)
    if inferred != "chromatic":
        return inferred
    return "chromatic"


def get_raga_definition(raga: str | None = "chromatic") -> RagaDefinition:
    """Return the full ``RagaDefinition`` for a canonical slug or alias."""
    return RAGA_REGISTRY[normalize_raga_key(raga)]


def get_raga_rails(raga: str | None = "chromatic") -> tuple[float, ...]:
    """Return sorted unique tonic-relative swara rails (in cents mod 1200c) for ``raga``."""
    canon = normalize_raga_key(raga)
    return RAGA_RAILS_CENTS[canon]


def get_raga_rail_map(raga: str | None = "chromatic") -> dict[str, float]:
    """Return an ordered ``{swara_name: rail_cents}`` map for ``raga``."""
    return dict(get_raga_definition(raga).rails)


def export_raga_catalog() -> dict[str, Any]:
    """Return the complete structured raga catalog for the ``GET /api/ragas`` endpoint."""
    melakartas = [
        RAGA_REGISTRY[slug].to_dict(_SLUG_TO_ALIASES.get(slug, ()))
        for _, slug, _ in _MELAKARTA_NAMES
    ]
    janyas = [
        RAGA_REGISTRY[slug].to_dict(_SLUG_TO_ALIASES.get(slug, ()))
        for slug, *_ in sorted(_JANYA_SPECS, key=lambda s: s[1].lower())
    ]
    popular = [
        RAGA_REGISTRY[slug].to_dict(_SLUG_TO_ALIASES.get(slug, ()))
        for slug in POPULAR_CONCERT_SLUGS
        if slug in RAGA_REGISTRY
    ]
    chromatic_item = RAGA_REGISTRY["chromatic"].to_dict(("none",))
    all_ragas = [chromatic_item, *melakartas, *janyas]

    return {
        "count": len(all_ragas),
        "melakarta_count": len(melakartas),
        "janya_count": len(janyas),
        "groups": [
            {"id": "popular", "label": "Popular Concert Ragas", "ragas": popular},
            {"id": "janya", "label": "Janya Ragas", "ragas": janyas},
            {"id": "melakarta", "label": "72 Melakartas", "ragas": melakartas},
            {"id": "chromatic", "label": "Chromatic", "ragas": [chromatic_item]},
        ],
        "ragas": all_ragas,
    }


def infer_raga_from_text(text: str | None) -> str:
    """Infer a known raga slug from a clip title or metadata string, defaulting to ``'chromatic'``."""
    if not text:
        return "chromatic"
    for pattern, slug in _INFER_REGEXES:
        if pattern.search(text):
            return slug
    return "chromatic"


def nearest_raga_rail_distance(cents: float, raga: str | None = "chromatic") -> float:
    """Return absolute cent distance from ``cents`` to the nearest octave-expanded raga rail."""
    if not np.isfinite(cents):
        return 0.0
    rails = np.asarray(get_raga_rails(raga), dtype=np.float64)
    mod_c = float(np.mod(cents, 1200.0))
    # Circular distance mod 1200c
    diff = np.abs(((mod_c - rails + 600.0) % 1200.0) - 600.0)
    return float(np.min(diff))


def count_distinct_swaras_crossed(
    cents_seg: np.ndarray,
    raga: str | None = "chromatic",
    *,
    tolerance_cents: float = 35.0,
    min_dwell_frames: int = 3,
) -> int:
    """Count distinct active raga scale degrees visited by a continuous cent segment.

    A scale degree ``(octave, rail_index)`` is counted only when the pitch stays
    within ``tolerance_cents`` of that rail for at least ``min_dwell_frames``
    consecutive frames (default 3 frames = 30 ms), ignoring fleeting slide pass-throughs.
    """
    arr = np.asarray(cents_seg, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0

    rails = np.asarray(get_raga_rails(raga), dtype=np.float64)
    min_oct = int(np.floor(float(np.min(arr)) / 1200.0)) - 1
    max_oct = int(np.ceil(float(np.max(arr)) / 1200.0)) + 1

    # Build octave-expanded rail grid covering the segment's exact register span
    expanded_rails: list[float] = []
    expanded_ids: list[tuple[int, int]] = []
    for oct_idx in range(min_oct, max_oct + 1):
        for r_idx, r_c in enumerate(rails):
            expanded_rails.append(oct_idx * 1200.0 + float(r_c))
            expanded_ids.append((oct_idx, r_idx))

    rail_arr = np.asarray(expanded_rails, dtype=np.float64)
    # Assign each frame to its nearest rail if within tolerance_cents, else -1
    dists = np.abs(arr[:, None] - rail_arr[None, :])
    nearest_idx = np.argmin(dists, axis=1)
    nearest_dist = dists[np.arange(arr.size), nearest_idx]
    assigned = np.where(nearest_dist <= float(tolerance_cents), nearest_idx, -1)

    visited: set[tuple[int, int]] = set()
    run_id = int(assigned[0])
    run_len = 1
    for i in range(1, assigned.size):
        cur = int(assigned[i])
        if cur == run_id:
            run_len += 1
        else:
            if run_id >= 0 and run_len >= min_dwell_frames:
                visited.add(expanded_ids[run_id])
            run_id = cur
            run_len = 1
    if run_id >= 0 and run_len >= min_dwell_frames:
        visited.add(expanded_ids[run_id])

    return len(visited)

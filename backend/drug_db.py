"""Lightweight SQLite drug-interaction lookup table for MediPulse AI."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from backend.schemas import CitationItem


@dataclass(frozen=True)
class DrugInteraction:
    """Structured drug-drug interaction record."""

    drug_a: str
    drug_b: str
    severity: str
    mechanism: str
    clinical_effect: str
    management: str


_CURATED_INTERACTIONS: list[tuple[str, str, str, str, str, str]] = [
    (
        "aspirin",
        "warfarin",
        "Major",
        "Additive antiplatelet and anticoagulant effects plus GI mucosal injury",
        "Markedly increased risk of major gastrointestinal and intracranial hemorrhage.",
        "Avoid concurrent full-dose aspirin; monitor INR closely and add gastroprotection "
        "if low-dose aspirin is required.",
    ),
    (
        "ibuprofen",
        "warfarin",
        "Major",
        "NSAID platelet inhibition, CYP2C9 competition, and gastric erosion",
        "Significantly elevates risk of GI bleeding and unstable INR.",
        "Avoid NSAIDs with warfarin; prefer lowest-dose acetaminophen and monitor INR.",
    ),
    (
        "amiodarone",
        "warfarin",
        "Major",
        "Inhibition of CYP2C9 and CYP3A4 warfarin metabolism",
        "Prolongs prothrombin time/INR and raises serious bleeding risk.",
        "Reduce warfarin dose by 30-50% when starting amiodarone and monitor INR weekly.",
    ),
    (
        "ciprofloxacin",
        "warfarin",
        "Major",
        "CYP1A2/CYP2C9 inhibition and gut flora vitamin K reduction",
        "Elevates INR and increases hemorrhage risk.",
        "Monitor INR closely during and shortly after antibiotic course.",
    ),
    (
        "metronidazole",
        "warfarin",
        "Major",
        "Inhibition of S-warfarin CYP2C9 metabolism",
        "Substantial INR elevation and bleeding risk.",
        "Use alternative antibiotic if possible or reduce warfarin dose and monitor INR.",
    ),
    (
        "nitroglycerin",
        "sildenafil",
        "Contraindicated",
        "Synergistic nitric oxide-cGMP vasodilation",
        "Life-threatening profound hypotension, myocardial ischemia, and syncope.",
        "Strictly contraindicated within 24-48 hours of PDE5 inhibitor administration.",
    ),
    (
        "fluoxetine",
        "tramadol",
        "Major",
        "Additive serotonergic activity and CYP2D6 inhibition reducing O-desmethyltramadol",
        "Increased risk of serotonin syndrome, seizures, and reduced analgesia.",
        "Avoid combination when possible; monitor closely for agitation, clonus, "
        "hyperreflexia, and fever.",
    ),
    (
        "linezolid",
        "sertraline",
        "Major",
        "Reversible non-selective MAO inhibition combined with SSRI",
        "High risk of potentially fatal serotonin syndrome.",
        "Avoid concomitant use; wash out SSRI or choose an alternative antibiotic.",
    ),
    (
        "phenelzine",
        "sertraline",
        "Contraindicated",
        "Irreversible MAO-A/B inhibition with serotonin reuptake blockade",
        "Severe serotonin toxicity, hypertensive crisis, hyperthermia, and autonomic instability.",
        "Strictly contraindicated; allow at least 14 days washout between agents.",
    ),
    (
        "lisinopril",
        "spironolactone",
        "Major",
        "Dual RAAS blockade reducing aldosterone-mediated potassium excretion",
        "Increased risk of clinically significant hyperkalemia and acute kidney injury.",
        "Monitor serum potassium and renal function closely; avoid routine potassium supplements.",
    ),
    (
        "ibuprofen",
        "lisinopril",
        "Moderate",
        "NSAID prostaglandin inhibition constricts afferent renal arteriole",
        "Attenuates antihypertensive efficacy and risks acute renal impairment "
        "('triple whammy' with diuretics).",
        "Minimize NSAID duration, hydrate adequately, and monitor blood pressure "
        "and serum creatinine.",
    ),
    (
        "amiodarone",
        "digoxin",
        "Major",
        "P-glycoprotein inhibition and reduced renal/non-renal digoxin clearance",
        "Doubles serum digoxin levels, risking bradycardia, AV block, and arrhythmias.",
        "Reduce digoxin dose by 50% when initiating amiodarone and check serum digoxin levels.",
    ),
    (
        "digoxin",
        "furosemide",
        "Moderate",
        "Loop diuretic-induced hypokalemia and hypomagnesemia",
        "Sensitizes myocardium to digoxin toxicity and ventricular arrhythmias.",
        "Monitor serum potassium, magnesium, and digoxin concentrations; supplement electrolytes.",
    ),
    (
        "clarithromycin",
        "simvastatin",
        "Contraindicated",
        "Potent CYP3A4 inhibition markedly increases simvastatin exposure",
        "High risk of myopathy and rhabdomyolysis.",
        "Suspend simvastatin during clarithromycin therapy or use azithromycin instead.",
    ),
    (
        "amiodarone",
        "simvastatin",
        "Major",
        "CYP3A4 inhibition increasing active simvastatin acid concentrations",
        "Increased incidence of myopathy and rhabdomyolysis.",
        "Do not exceed simvastatin 20 mg daily with amiodarone, or use pravastatin/rosuvastatin.",
    ),
    (
        "clopidogrel",
        "omeprazole",
        "Moderate",
        "CYP2C19 inhibition impairs bioactivation of clopidogrel prodrug",
        "Reduced antiplatelet response and higher risk of recurrent cardiovascular events.",
        "Prefer pantoprazole or famotidine when acid suppression is needed with clopidogrel.",
    ),
    (
        "ibuprofen",
        "methotrexate",
        "Major",
        "Reduced renal tubular secretion and clearance of methotrexate",
        "Elevated methotrexate toxicity (myelosuppression, mucositis, hepatotoxicity).",
        "Avoid NSAIDs around high-dose methotrexate; monitor CBC and renal function closely.",
    ),
    (
        "ibuprofen",
        "lithium",
        "Major",
        "Prostaglandin-mediated decrease in renal lithium clearance",
        "Elevates serum lithium concentrations into toxic range (tremor, ataxia, confusion).",
        "Avoid NSAIDs or check lithium levels within 4-5 days and adjust dose.",
    ),
    (
        "furosemide",
        "lithium",
        "Major",
        "Sodium depletion triggers compensatory proximal tubular lithium reabsorption",
        "Increased risk of lithium toxicity.",
        "Monitor serum lithium closely and maintain hydration and sodium balance.",
    ),
    (
        "ciprofloxacin",
        "tizanidine",
        "Contraindicated",
        "Potent CYP1A2 inhibition blocks tizanidine first-pass metabolism",
        "Up to 10-fold rise in tizanidine AUC causing severe hypotension and profound sedation.",
        "Strictly contraindicated together.",
    ),
    (
        "carbamazepine",
        "warfarin",
        "Major",
        "Potent CYP2C9/CYP3A4 hepatic enzyme induction",
        "Accelerates warfarin clearance, lowering INR and risking thromboembolism.",
        "Monitor INR closely when starting or stopping carbamazepine and titrate warfarin dose.",
    ),
    (
        "acetaminophen",
        "warfarin",
        "Moderate",
        "Metabolite NAPQI inhibits vitamin K-dependent carboxylase cycle at high/chronic doses",
        "Can elevate INR with repeated daily doses > 2 g/day.",
        "Limit chronic acetaminophen and monitor INR when sustained therapy is used.",
    ),
    (
        "ciprofloxacin",
        "metformin",
        "Moderate",
        "Altered glucose homeostasis and potential renal OCT2/MATE transporter interaction",
        "Increased risk of dysglycemia (hypoglycemia or hyperglycemia).",
        "Monitor blood glucose closely during fluoroquinolone therapy.",
    ),
    (
        "spironolactone",
        "potassium",
        "Major",
        "Potassium-sparing aldosterone antagonism combined with exogenous potassium",
        "Severe, potentially fatal hyperkalemia.",
        "Avoid routine potassium supplementation unless documented hypokalemia exists "
        "with frequent labs.",
    ),
]

_DRUG_ALIASES: dict[str, str] = {
    "acetaminophen": "acetaminophen",
    "paracetamol": "acetaminophen",
    "tylenol": "acetaminophen",
    "amiodarone": "amiodarone",
    "cordarone": "amiodarone",
    "aspirin": "aspirin",
    "acetylsalicylic acid": "aspirin",
    "carbamazepine": "carbamazepine",
    "tegretol": "carbamazepine",
    "ciprofloxacin": "ciprofloxacin",
    "cipro": "ciprofloxacin",
    "clarithromycin": "clarithromycin",
    "biaxin": "clarithromycin",
    "clopidogrel": "clopidogrel",
    "plavix": "clopidogrel",
    "digoxin": "digoxin",
    "lanoxin": "digoxin",
    "fluoxetine": "fluoxetine",
    "prozac": "fluoxetine",
    "furosemide": "furosemide",
    "lasix": "furosemide",
    "ibuprofen": "ibuprofen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "linezolid": "linezolid",
    "zyvox": "linezolid",
    "lisinopril": "lisinopril",
    "prinivil": "lisinopril",
    "zestril": "lisinopril",
    "lithium": "lithium",
    "metformin": "metformin",
    "glucophage": "metformin",
    "methotrexate": "methotrexate",
    "metronidazole": "metronidazole",
    "flagyl": "metronidazole",
    "nitroglycerin": "nitroglycerin",
    "omeprazole": "omeprazole",
    "prilosec": "omeprazole",
    "phenelzine": "phenelzine",
    "nardil": "phenelzine",
    "potassium": "potassium",
    "potassium chloride": "potassium",
    "sertraline": "sertraline",
    "zoloft": "sertraline",
    "sildenafil": "sildenafil",
    "viagra": "sildenafil",
    "simvastatin": "simvastatin",
    "zocor": "simvastatin",
    "spironolactone": "spironolactone",
    "aldactone": "spironolactone",
    "tizanidine": "tizanidine",
    "zanaflex": "tizanidine",
    "tramadol": "tramadol",
    "ultram": "tramadol",
    "warfarin": "warfarin",
    "coumadin": "warfarin",
}


def init_drug_db(db_path: Path) -> None:
    """Create and seed the SQLite drug-interaction tables idempotently."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS drug_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drug_a TEXT NOT NULL,
                drug_b TEXT NOT NULL,
                severity TEXT NOT NULL,
                mechanism TEXT NOT NULL,
                clinical_effect TEXT NOT NULL,
                management TEXT NOT NULL,
                UNIQUE(drug_a, drug_b)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS drug_aliases (
                alias TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL
            )
            """
        )
        for drug_a, drug_b, severity, mechanism, effect, management in _CURATED_INTERACTIONS:
            a, b = sorted((drug_a.lower(), drug_b.lower()))
            conn.execute(
                """
                INSERT OR IGNORE INTO drug_interactions
                (drug_a, drug_b, severity, mechanism, clinical_effect, management)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (a, b, severity, mechanism, effect, management),
            )
        for alias, canonical in _DRUG_ALIASES.items():
            conn.execute(
                "INSERT OR IGNORE INTO drug_aliases (alias, canonical_name) VALUES (?, ?)",
                (alias.lower(), canonical.lower()),
            )
        conn.commit()


def extract_known_drugs(query: str, db_path: Path) -> list[str]:
    """Identify canonical drug names mentioned in the query using the alias table."""
    init_drug_db(db_path)
    lowered = query.lower()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT alias, canonical_name FROM drug_aliases").fetchall()

    matched: list[str] = []
    seen: set[str] = set()
    # Sort longer aliases first so multi-word aliases match before substrings
    for alias, canonical in sorted(rows, key=lambda r: len(r[0]), reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", lowered) and canonical not in seen:
            seen.add(canonical)
            matched.append(canonical)
    return matched


def lookup_interactions(drugs: list[str], db_path: Path) -> list[DrugInteraction]:
    """Look up pairwise interactions (if >=2 drugs) or all known interactions for 1 drug."""
    init_drug_db(db_path)
    normalized = [d.strip().lower() for d in drugs if d.strip()]
    if not normalized:
        return []

    results: list[DrugInteraction] = []
    with sqlite3.connect(db_path) as conn:
        if len(normalized) >= 2:
            seen_pairs: set[tuple[str, str]] = set()
            for i, first in enumerate(normalized):
                for second in normalized[i + 1 :]:
                    a, b = sorted((first, second))
                    if (a, b) in seen_pairs:
                        continue
                    seen_pairs.add((a, b))
                    row = conn.execute(
                        """
                        SELECT drug_a, drug_b, severity, mechanism, clinical_effect, management
                        FROM drug_interactions
                        WHERE drug_a = ? AND drug_b = ?
                        """,
                        (a, b),
                    ).fetchone()
                    if row:
                        results.append(DrugInteraction(*row))
        else:
            single = normalized[0]
            rows = conn.execute(
                """
                SELECT drug_a, drug_b, severity, mechanism, clinical_effect, management
                FROM drug_interactions
                WHERE drug_a = ? OR drug_b = ?
                ORDER BY CASE severity
                    WHEN 'Contraindicated' THEN 1
                    WHEN 'Major' THEN 2
                    ELSE 3
                END
                LIMIT 5
                """,
                (single, single),
            ).fetchall()
            results.extend(DrugInteraction(*row) for row in rows)
    return results


def interactions_to_citations(interactions: list[DrugInteraction]) -> list[CitationItem]:
    """Convert SQLite DrugInteraction records into verifiable CitationItem objects."""
    citations: list[CitationItem] = []
    for idx, item in enumerate(interactions, start=1):
        pair_title = f"{item.drug_a.title()} + {item.drug_b.title()} ({item.severity})"
        snippet = (
            f"Severity: {item.severity}. Mechanism: {item.mechanism}. "
            f"Effect: {item.clinical_effect} Management: {item.management}"
        )
        citations.append(
            CitationItem(
                id=f"DrugDB-{idx}",
                label="[DrugDB]",
                source_type="drug_db",
                title=pair_title,
                snippet=snippet,
                metadata={
                    "drug_a": item.drug_a,
                    "drug_b": item.drug_b,
                    "severity": item.severity,
                },
            )
        )
    return citations

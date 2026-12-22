"""Deterministic synthetic-fixture verification suite for medical-rag-qa.

Extracts pure-Python definitions directly from ``medical_rag_pipeline.ipynb``
via AST inspection (without modifying the historical notebook or its saved
outputs) and verifies:
  - Configuration defaults and invariants
  - Privacy / sanitization guards (no MIMIC-III de-id markers or secrets)
  - Mathematical consistency between README metrics and saved notebook outputs
  - Preprocessing, section detection, and sliding-window chunking
  - Hybrid Retrieval Reciprocal Rank Fusion (RRF) mathematics
  - Abstention / NO_ANSWER post-processing rules
  - Evaluation metrics (EM, Token F1, Numeric Fuzzy Match, Clinical F1, Hallucination Proxy)
  - Admission-level (HADM_ID) vs patient-level (SUBJECT_ID) split leakage guard
  - Adaptive Query Router feature extraction and routing dispatch

Runs completely offline on CPU with tiny synthetic fixtures (no GPU, no MIMIC-III).
"""

from __future__ import annotations

import ast
import json
import math
import re
import string
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "medical_rag_pipeline.ipynb"
README_PATH = REPO_ROOT / "README.md"


# ---------------------------------------------------------------------------
# Helpers to load notebook cells and selectively exec pure-Python definitions
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def notebook() -> dict:
    assert NOTEBOOK_PATH.exists(), f"Notebook not found: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _exec_ast_nodes(
    source: str,
    target_names: set[str],
    namespace: dict,
) -> dict:
    """Compile and execute only selected top-level AST nodes from a cell."""
    tree = ast.parse(source)
    selected: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in target_names:
            selected.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & target_names:
                selected.append(node)
    mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, "<medical_rag_pipeline.ipynb>", "exec"), namespace)
    return namespace


def _find_cell_source(nb: dict, marker: str) -> str:
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if marker in src:
            return src
    raise AssertionError(f"Could not find code cell containing marker: {marker!r}")


# ---------------------------------------------------------------------------
# 1. Config Validation
# ---------------------------------------------------------------------------


def test_config_defaults_and_invariants(notebook: dict) -> None:
    src = _find_cell_source(notebook, "class Config:")
    ns: dict = {"dataclass": dataclass}
    _exec_ast_nodes(src, {"Config"}, ns)
    cfg = ns["Config"]()

    assert cfg.seed == 42
    assert cfg.base_llm == "BioMistral/BioMistral-7B"
    assert cfg.dense_encoder == "pritamdeka/S-PubMedBert-MS-MARCO"
    assert cfg.chunk_size == 512
    assert cfg.chunk_overlap == 100
    assert 0 < cfg.chunk_overlap < cfg.chunk_size
    assert cfg.top_k == 5
    assert cfg.no_answer_token == "NO_ANSWER"
    assert cfg.adapter_dir.endswith("/biomistral_lora")
    assert cfg.ft_ckpt_dir.endswith("/biomistral_ft")


# ---------------------------------------------------------------------------
# 2. Security, Privacy & MIMIC-III Sanitization Guards
# ---------------------------------------------------------------------------


def test_notebook_outputs_contain_no_mimic_deid_markers_or_raw_ids(notebook: dict) -> None:
    deid_re = re.compile(r"\[\*\*.*?\*\*\]")
    hadm_re = re.compile(r"HADM_ID[:=]\s*\d{5,}")
    subj_re = re.compile(r"SUBJECT_ID[:=]\s*\d{3,}")

    for idx, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") != "code":
            continue
        output_text = ""
        for out in cell.get("outputs", []):
            if "text" in out:
                output_text += "".join(out["text"])
            if "data" in out and "text/plain" in out["data"]:
                output_text += "".join(out["data"]["text/plain"])
        assert not deid_re.search(output_text), f"Cell {idx} output contains MIMIC de-id bracket"
        assert not hadm_re.search(output_text), f"Cell {idx} output contains raw HADM_ID"
        assert not subj_re.search(output_text), f"Cell {idx} output contains raw SUBJECT_ID"


def test_no_hardcoded_secrets_in_tracked_text_files() -> None:
    secret_patterns = {
        "hf_token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
        "github_pat": re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
        "openai_key": re.compile(r"sk-[A-Za-z0-9]{20,}"),
        "aws_key": re.compile(r"AKIA[0-9A-Z]{16}"),
        "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    }
    for path in REPO_ROOT.rglob("*"):
        if ".git" in path.parts or path.is_dir() or path.suffix in {".png", ".pdf"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for name, pattern in secret_patterns.items():
            assert not pattern.search(text), f"Potential {name} found in {path.relative_to(REPO_ROOT)}"


# ---------------------------------------------------------------------------
# 3. Historical Metric Mathematical Consistency
# ---------------------------------------------------------------------------


def test_documented_metrics_match_hallucination_proxy_identity() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    # Parse markdown table rows for S1..S5
    row_re = re.compile(
        r"^\|\s*\*\*(S[1-5])\*\*[^|]*\|\s*\**([0-9.]+)\**\s*\|\s*\**([0-9.]+)\**\s*\|"
        r"\s*\**([0-9.]+)\**\s*\|\s*\**([0-9.]+)\**\s*\|\s*\**([0-9.]+)\**\s*\|",
        re.MULTILINE,
    )
    matches = row_re.findall(readme)
    assert len(matches) == 5, f"Expected 5 system rows (S1-S5) in README, found {len(matches)}"

    n_total = 306
    n_no_answer = 107
    for sys_id, em, f1, rouge, hall, na_acc in matches:
        expected_hall = (1.0 - float(na_acc)) * (n_no_answer / n_total)
        assert math.isclose(float(hall), expected_hall, abs_tol=0.002), (
            f"{sys_id}: documented Hallucination Proxy {hall} != "
            f"(1 - {na_acc}) * ({n_no_answer}/{n_total}) = {expected_hall:.4f}"
        )
        assert 0.0 <= float(em) <= float(f1) + 0.005


# ---------------------------------------------------------------------------
# 4. Preprocessing, Section Detection, and Chunking
# ---------------------------------------------------------------------------


def test_clean_note_detect_section_and_chunk_text(notebook: dict) -> None:
    src = _find_cell_source(notebook, "def clean_note(")
    ns: dict = {
        "re": re,
        "unicodedata": unicodedata,
        "List": List,
        "Dict": Dict,
        "Optional": Optional,
        "cfg": type("Cfg", (), {"chunk_size": 512, "chunk_overlap": 100})(),
        "sent_tokenize": lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()],
    }
    _exec_ast_nodes(
        src,
        {"SECTION_HEADERS", "_SECTION_PATTERN", "clean_note", "detect_section", "chunk_text"},
        ns,
    )

    cleaned = ns["clean_note"]("  Blood   pressure:\t120/80 mmHg.\r\n\r\n\r\nHeart rate 72 bpm.  ")
    assert "  " not in cleaned
    assert "120/80 mmHg" in cleaned
    assert ns["detect_section"]("CHIEF COMPLAINT: Shortness of breath.") == "chief complaint"

    synthetic_note = (
        "CHIEF COMPLAINT: Shortness of breath.\n"
        "MEDICATIONS: Lisinopril 10 mg daily. Metoprolol 25 mg twice daily.\n"
        + " ".join(f"Clinical observation sentence {i} with stable vitals." for i in range(80))
    )
    chunks = ns["chunk_text"](synthetic_note, size=120, overlap=30)
    assert len(chunks) >= 2
    assert all(isinstance(c, dict) and len(c["text"].strip()) > 0 for c in chunks)
    # Adjacent chunks should share overlapping words
    first_words = set(chunks[0]["text"].split()[-25:])
    second_words = set(chunks[1]["text"].split()[:40])
    assert len(first_words & second_words) > 0


# ---------------------------------------------------------------------------
# 5. Hybrid Retrieval (RRF) Math & Flexible Matching
# ---------------------------------------------------------------------------


class _StubRetriever:
    def __init__(self, results_by_hadm: Dict[int, List[Dict]]) -> None:
        self._results = results_by_hadm
        self.last_top_k: Optional[int] = None

    def retrieve(self, query: str, hadm_id: int, top_k: int = 5) -> List[Dict]:
        self.last_top_k = top_k
        return self._results.get(hadm_id, [])[:top_k]


def test_hybrid_retriever_rrf_math_and_weights(notebook: dict) -> None:
    src = _find_cell_source(notebook, "class HybridRetriever:")
    ns: dict = {
        "List": List,
        "Dict": Dict,
        "Optional": Optional,
        "Tuple": Tuple,
        "defaultdict": defaultdict,
        "string": string,
        "re": re,
        "cfg": type("Cfg", (), {"top_k": 5})(),
    }
    _exec_ast_nodes(src, {"HybridRetriever", "normalize_text", "flexible_match"}, ns)
    HybridRetriever = ns["HybridRetriever"]

    bm25_stub = _StubRetriever({
        9001: [
            {"chunk_id": "c1", "text": "EF 35% on echo.", "hadm_id": 9001},
            {"chunk_id": "c2", "text": "Sodium 138 mEq/L.", "hadm_id": 9001},
        ]
    })
    dense_stub = _StubRetriever({
        9001: [
            {"chunk_id": "c2", "text": "Sodium 138 mEq/L.", "hadm_id": 9001},
            {"chunk_id": "c3", "text": "Started cefepime IV.", "hadm_id": 9001},
        ]
    })

    hybrid = HybridRetriever(bm25_stub, dense_stub, k=60, w_bm25=0.6, w_dense=0.4)
    results = hybrid.retrieve("What was the ejection fraction?", hadm_id=9001, top_k=2)

    # Verify 3x oversampling
    assert bm25_stub.last_top_k == 6
    assert dense_stub.last_top_k == 6
    assert len(results) == 2

    # Expected exact RRF scores:
    # c2 appears in both: 0.6/(60+2) + 0.4/(60+1)
    # c1 appears only in bm25 rank 1: 0.6/(60+1)
    # c3 appears only in dense rank 2: 0.4/(60+2)
    expected_c2 = 0.6 / 62 + 0.4 / 61
    expected_c1 = 0.6 / 61
    assert results[0]["chunk_id"] == "c2"
    assert math.isclose(results[0]["score"], expected_c2, rel_tol=1e-9)
    assert results[0]["bm25_rank"] == 2
    assert results[0]["dense_rank"] == 1
    assert results[0]["retriever"] == "hybrid_rrf"

    assert results[1]["chunk_id"] == "c1"
    assert math.isclose(results[1]["score"], expected_c1, rel_tol=1e-9)
    assert results[1]["bm25_rank"] == 1
    assert results[1]["dense_rank"] is None

    # Flexible matching checks
    flexible_match = ns["flexible_match"]
    assert flexible_match("35%", "Ejection fraction of 35 percent on echocardiogram")
    assert flexible_match("Cefepime 2g IV", "Patient started on cefepime 2g iv q8h")
    assert not flexible_match("Vancomycin 1g", "Patient discharged home in stable condition")


# ---------------------------------------------------------------------------
# 6. Abstention & Post-Processing
# ---------------------------------------------------------------------------


def test_postprocess_abstention_and_cleanup(notebook: dict) -> None:
    src = _find_cell_source(notebook, "def postprocess(")
    ns: dict = {"re": re}
    _exec_ast_nodes(
        src,
        {"NO_ANSWER_TOKEN", "_NA_PATTERNS", "_STRIP_PREFIXES", "postprocess"},
        ns,
    )
    postprocess = ns["postprocess"]

    assert postprocess("") == "NO_ANSWER"
    assert postprocess("   ") == "NO_ANSWER"
    assert postprocess("NO_ANSWER") == "NO_ANSWER"
    assert postprocess("no answer") == "NO_ANSWER"
    assert postprocess("This is not mentioned in the clinical notes.") == "NO_ANSWER"
    assert postprocess("Cannot determine from the provided text.") == "NO_ANSWER"
    assert postprocess("The notes do not contain allergy details.") == "NO_ANSWER"

    assert postprocess("Based on the clinical notes, EF is 35%.") == "EF is 35%."
    assert (
        postprocess("Answer: Lisinopril 10 mg daily\n\nDisclaimer: consult a physician.")
        == "Lisinopril 10 mg daily"
    )


# ---------------------------------------------------------------------------
# 7. Evaluation Metrics & Hallucination Proxy
# ---------------------------------------------------------------------------


def _synthetic_rouge_l(pred: str, gt: str) -> float:
    """Lightweight LCS-based ROUGE-L F1 stub (avoids HF evaluate download)."""
    if pred == "NO_ANSWER" or gt == "NO_ANSWER":
        return float(pred == gt)
    a, b = pred.lower().split(), gt.lower().split()
    if not a or not b:
        return 0.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, wa in enumerate(a, 1):
        for j, wb in enumerate(b, 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if wa == wb else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def test_evaluation_metrics_and_hallucination_proxy(notebook: dict) -> None:
    src = _find_cell_source(notebook, "def evaluate_system(")
    ns: dict = {
        "re": re,
        "string": string,
        "np": np,
        "pd": pd,
        "Counter": Counter,
        "NO_ANSWER_TOKEN": "NO_ANSWER",
        "rouge_l": _synthetic_rouge_l,
    }
    _exec_ast_nodes(
        src,
        {
            "normalize",
            "em_score",
            "token_f1",
            "numeric_fuzzy_match",
            "clinical_f1",
            "evaluate_system",
        },
        ns,
    )

    assert ns["em_score"]("The 35%!", "35") == 1.0
    assert math.isclose(ns["token_f1"]("cefepime 2g iv", "cefepime 2g"), 0.8, rel_tol=1e-9)
    assert ns["numeric_fuzzy_match"]("130/80", "BP 130/80 mmHg") >= 0.75
    assert ns["clinical_f1"]("NO_ANSWER", "NO_ANSWER") == 1.0
    assert ns["clinical_f1"]("35%", "NO_ANSWER") == 0.0

    # Synthetic 4-row evaluation: 2 answerable (1 exact, 1 false abstention),
    # 2 unanswerable (1 correct abstention, 1 hallucination)
    df_res = pd.DataFrame([
        {"predicted": "35%", "ground_truth": "35%"},
        {"predicted": "NO_ANSWER", "ground_truth": "Lisinopril 10 mg"},
        {"predicted": "NO_ANSWER", "ground_truth": "NO_ANSWER"},
        {"predicted": "Penicillin", "ground_truth": "NO_ANSWER"},
    ])
    metrics = ns["evaluate_system"](df_res)

    assert metrics["N"] == 4
    assert metrics["N_answerable"] == 2
    assert metrics["N_no_answer"] == 2
    assert math.isclose(metrics["EM"], 0.5)
    assert math.isclose(metrics["No-Answer Accuracy"], 0.5)
    assert math.isclose(metrics["False Abstention Rate"], 0.5)
    # Hallucination Rate is normalized over N (4): 1 / 4 = 0.25 == (1 - 0.5) * (2 / 4)
    assert math.isclose(metrics["Hallucination Rate"], 0.25)


# ---------------------------------------------------------------------------
# 8. Split Integrity: HADM_ID vs SUBJECT_ID Leakage Guard
# ---------------------------------------------------------------------------


def test_subject_level_leakage_detection_on_multi_admission_patients() -> None:
    """Demonstrates that HADM_ID-only grouping can still leak SUBJECT_IDs across splits."""
    synthetic_records = pd.DataFrame([
        {"SUBJECT_ID": 101, "HADM_ID": 1001, "split_hadm": "train"},
        {"SUBJECT_ID": 101, "HADM_ID": 1002, "split_hadm": "test"},  # same patient, diff HADM
        {"SUBJECT_ID": 102, "HADM_ID": 1003, "split_hadm": "train"},
        {"SUBJECT_ID": 103, "HADM_ID": 1004, "split_hadm": "test"},
    ])

    train_hadms = set(synthetic_records.loc[synthetic_records["split_hadm"] == "train", "HADM_ID"])
    test_hadms = set(synthetic_records.loc[synthetic_records["split_hadm"] == "test", "HADM_ID"])
    assert train_hadms.isdisjoint(test_hadms)  # Admission-level check passes

    train_subjs = set(synthetic_records.loc[synthetic_records["split_hadm"] == "train", "SUBJECT_ID"])
    test_subjs = set(synthetic_records.loc[synthetic_records["split_hadm"] == "test", "SUBJECT_ID"])
    leaked_subjects = train_subjs & test_subjs
    assert leaked_subjects == {101}, "Expected subject-level overlap to be detected"

    # Verify patient-grouped split eliminates cross-split SUBJECT_ID leakage
    unique_subjs = sorted(synthetic_records["SUBJECT_ID"].unique())
    subj_train = set(unique_subjs[:2])
    subj_test = set(unique_subjs[2:])
    assert subj_train.isdisjoint(subj_test)
    hadm_train_pg = set(synthetic_records.loc[synthetic_records["SUBJECT_ID"].isin(subj_train), "HADM_ID"])
    hadm_test_pg = set(synthetic_records.loc[synthetic_records["SUBJECT_ID"].isin(subj_test), "HADM_ID"])
    assert hadm_train_pg.isdisjoint(hadm_test_pg)


# ---------------------------------------------------------------------------
# 9. Adaptive Query Router
# ---------------------------------------------------------------------------


def test_adaptive_query_router_features_and_dispatch(notebook: dict) -> None:
    src = _find_cell_source(notebook, "class AdaptiveQueryRouter:")
    ns: dict = {"re": re, "Dict": Dict, "List": List, "Tuple": Tuple}
    _exec_ast_nodes(
        src,
        {
            "MEDICAL_ACRONYMS",
            "DRUG_KEYWORDS",
            "UNIT_PATTERNS",
            "SEMANTIC_INDICATORS",
            "LEXICAL_INDICATORS",
            "extract_query_features",
            "classify_query_routing",
            "AdaptiveQueryRouter",
        },
        ns,
    )

    feats_lex = ns["extract_query_features"]("What was the WBC and Hgb value in mg/dL?")
    assert set(feats_lex.keys()) == {
        "numeric_density",
        "acronym_score",
        "drug_score",
        "unit_score",
        "lexical_score",
        "semantic_score",
        "length_score",
    }
    assert feats_lex["acronym_score"] > 0.0
    assert feats_lex["unit_score"] > 0.0
    assert all(0.0 <= v <= 1.0 for v in feats_lex.values())

    route_sem, conf_sem, _ = ns["classify_query_routing"]("Why was the patient admitted to the hospital?")
    assert route_sem in {"dense", "hybrid"}
    assert 0.0 <= conf_sem <= 1.0

    bm25_stub = _StubRetriever({1: [{"chunk_id": "b1", "text": "WBC 12.1", "hadm_id": 1}]})
    dense_stub = _StubRetriever({1: [{"chunk_id": "d1", "text": "Admitted for dyspnea", "hadm_id": 1}]})
    hybrid_stub = _StubRetriever({1: [{"chunk_id": "h1", "text": "Combined note", "hadm_id": 1}]})

    router = ns["AdaptiveQueryRouter"](bm25_stub, dense_stub, hybrid_stub)
    chunks = router.retrieve("Why was the patient admitted?", hadm_id=1, top_k=3)
    assert len(chunks) == 1
    assert len(router.routing_log) == 1
    assert router.routing_log[0]["route"] in {"bm25", "dense", "hybrid"}
    assert 0.0 <= router.routing_log[0]["confidence"] <= 1.0

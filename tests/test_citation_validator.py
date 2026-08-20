from __future__ import annotations

from enterpriserag.gate import gated_answer, validate_claims
from enterpriserag.generate import EvidenceSentence, extract_evidence
from enterpriserag.graph_store import DocHit
from enterpriserag.plan import QueryPlan
from enterpriserag.schema import ABSTAIN_MESSAGE, AblationConfig, AblationMode, Intent


class _NoopLlm:
    def complete(self, system: str, user: str) -> str:
        return ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        return []


def _document(source_id: str, text: str, score: float = 1.0) -> DocHit:
    return DocHit(
        vertex=1,
        source_id=source_id,
        title="Remote work policy",
        source_type="confluence",
        timestamp=1,
        authority=90,
        text=text,
        score=score,
    )


def test_extract_evidence_preserves_sentence_source_ids() -> None:
    evidence = extract_evidence(
        _NoopLlm(),
        [
            _document(
                "dsid_policy",
                "Employees may work remotely three days each week. Manager approval is required.",
            )
        ],
        [],
    )

    assert evidence == [
        EvidenceSentence(
            text="Employees may work remotely three days each week.",
            source_id="dsid_policy",
        ),
        EvidenceSentence(
            text="Manager approval is required.",
            source_id="dsid_policy",
        ),
    ]


def test_validator_accepts_supported_paraphrase_and_filters_unused_sources() -> None:
    evidence = [
        EvidenceSentence(
            text="Employees may work remotely three days each week.",
            source_id="dsid_policy",
        ),
        EvidenceSentence(
            text="The office cafeteria serves breakfast.",
            source_id="dsid_cafe",
        ),
    ]

    validation = validate_claims(
        "Staff can work from home three days a week [dsid_policy].",
        evidence,
    )

    assert validation.supported
    assert validation.document_ids == ["dsid_policy"]


def test_validator_rejects_unsupported_material_claim() -> None:
    evidence = [
        EvidenceSentence(
            text="Employees may work remotely three days each week.",
            source_id="dsid_policy",
        )
    ]

    validation = validate_claims(
        "Staff can work from home three days a week [dsid_policy], "
        "and receive a free lunch.",
        evidence,
    )

    assert not validation.supported
    assert validation.document_ids == []
    assert validation.unsupported_claims == ["receive a free lunch."]


def test_validator_rejects_unknown_source_attribution() -> None:
    evidence = [
        EvidenceSentence(
            text="Employees may work remotely three days each week.",
            source_id="dsid_policy",
        )
    ]

    validation = validate_claims(
        "Employees may work remotely three days each week [dsid_unknown].",
        evidence,
    )

    assert not validation.supported
    assert validation.document_ids == []


def test_gate_abstains_and_emits_no_ids_when_any_claim_is_unsupported() -> None:
    document = _document(
        "dsid_policy",
        "Employees may work remotely three days each week.",
    )
    evidence = [
        EvidenceSentence(
            text="Employees may work remotely three days each week.",
            source_id="dsid_policy",
        )
    ]
    plan = QueryPlan(intent=Intent.BASIC, question="What is the remote work policy?")

    answer, _, abstained, document_ids = gated_answer(
        plan,
        "Employees may work remotely three days each week [dsid_policy]. "
        "The company also pays a monthly internet stipend.",
        [document],
        1,
        [],
        evidence,
    )

    assert abstained
    assert answer == ABSTAIN_MESSAGE
    assert document_ids == []


def test_citation_disabled_preserves_pre_validator_document_ids() -> None:
    document = _document(
        "dsid_policy",
        "Employees may work remotely three days each week.",
    )
    plan = QueryPlan(intent=Intent.BASIC, question="What is the remote work policy?")

    answer, _, abstained, document_ids = gated_answer(
        plan,
        "Employees may work remotely three days each week. The company also pays a stipend.",
        [document],
        1,
        [],
        [],
        ablation=AblationConfig(AblationMode.BASELINE),
    )

    assert not abstained
    assert "stipend" in answer
    assert document_ids == ["dsid_policy"]

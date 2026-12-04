from pathlib import Path


def evaluate_result(result, evidence):
    evidence_ids = {
        item["chunk_id"]
        for item in evidence
    }

    citation_ids = {
        item["chunk_id"]
        for item in result["citations"]
    }

    citation_sources_exist = all(
        Path(item["source"]).exists()
        for item in result["citations"]
    )

    citations_match_evidence = (
        citation_ids <= evidence_ids
    )

    return {
        "is_refusal": result["behavior"] == "refuse",
        "evidence_count": len(evidence),
        "citation_count": len(result["citations"]),
        "citations_match_evidence": citations_match_evidence,
        "citation_sources_exist": citation_sources_exist,
        "citations_valid": (
            citations_match_evidence
            and citation_sources_exist
        ),
    }
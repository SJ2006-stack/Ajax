from __future__ import annotations

from enterpriserag.adjudicate import adjudicate
from enterpriserag.graph_store import DocHit, MemoryGraph, MemoryNode, MemoryRel
from enterpriserag.schema import Intent


def test_conflict_keeps_higher_authority() -> None:
    graph = MemoryGraph()
    graph.nodes[1] = MemoryNode(labels={"Document"}, properties={"source_id": "dsid_slack_delay", "source_type": "slack"})
    graph.nodes[2] = MemoryNode(labels={"Document"}, properties={"source_id": "dsid_jira_track", "source_type": "jira"})
    graph.nodes[10] = MemoryNode(
        labels={"Fact"},
        properties={"text": "Project Phoenix is delayed", "polarity": "true", "topic_key": "project-phoenix"},
    )
    graph.nodes[11] = MemoryNode(
        labels={"Fact"},
        properties={"text": "Project Phoenix is on track", "polarity": "true", "topic_key": "project-phoenix"},
    )
    graph.rels.append(
        MemoryRel("STATES", 1, 10, 100, {"timestamp": 1, "confidence": 0.7, "authority": 10, "source": "slack"})
    )
    graph.rels.append(
        MemoryRel("STATES", 2, 11, 101, {"timestamp": 2, "confidence": 0.7, "authority": 80, "source": "jira"})
    )
    slack = DocHit(1, "dsid_slack_delay", "s", "slack", 1, 10, "delayed")
    jira = DocHit(2, "dsid_jira_track", "j", "jira", 2, 80, "on track")
    kept, trusted = adjudicate(graph, [slack, jira], Intent.CONFLICTING)
    assert trusted[0].source_id == "dsid_jira_track"
    assert [doc.source_id for doc in kept] == ["dsid_jira_track"]

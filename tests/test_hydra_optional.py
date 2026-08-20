from __future__ import annotations

import os

import pytest

from enterpriserag.cypher import authored_docs_query, expand_project_query, ss_paths_query
from enterpriserag.hydra_client import HydraClient


def test_hydra_roundtrip_optional() -> None:
    token = os.environ.get("HYDRA_AUTH_TOKEN", "")
    uri = os.environ.get("HYDRA_BOLT_URI", "bolt://127.0.0.1:7687")
    if not token:
        pytest.skip("HYDRA_AUTH_TOKEN not set")
    client = HydraClient(uri=uri, token=token)
    try:
        client.upsert_vertices.__doc__
        rows = client.run(authored_docs_query(), id=1)
        assert isinstance(rows, list)
        assert "BELONGS_TO" in expand_project_query()
        assert "algo.SSpaths" in ss_paths_query("BELONGS_TO")
    finally:
        client.close()

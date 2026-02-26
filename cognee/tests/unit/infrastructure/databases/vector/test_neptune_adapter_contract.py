from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("botocore")

from cognee.infrastructure.databases.hybrid.neptune_analytics.NeptuneAnalyticsAdapter import (
    NeptuneAnalyticsAdapter,
)


def _create_neptune_adapter_with_response(query_response):
    adapter = NeptuneAnalyticsAdapter.__new__(NeptuneAnalyticsAdapter)
    adapter.embedding_engine = AsyncMock()
    adapter.embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2]])
    adapter._client = MagicMock()
    adapter._client.query = MagicMock(return_value=query_response)
    return adapter


@pytest.mark.asyncio
async def test_search_without_payload_uses_lightweight_id_return():
    node_id = str(uuid4())
    adapter = _create_neptune_adapter_with_response([{"node_id": node_id, "score": 0.4}])

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2],
        limit=5,
        include_payload=False,
        with_vector=False,
    )

    query_string = adapter._client.query.call_args.args[0]
    assert "RETURN node.`~id` as node_id, score" in query_string
    assert "RETURN node as payload, score" not in query_string
    assert len(results) == 1
    assert str(results[0].id) == node_id
    assert results[0].payload is None
    assert results[0].vector is None


@pytest.mark.asyncio
async def test_search_with_vector_maps_vector_in_result():
    node_id = str(uuid4())
    returned_vector = [0.9, 0.8]
    adapter = _create_neptune_adapter_with_response(
        [{"node_id": node_id, "score": 0.3, "embedding": returned_vector}]
    )

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2],
        limit=5,
        include_payload=False,
        with_vector=True,
    )

    query_string = adapter._client.query.call_args.args[0]
    assert "RETURN node.`~id` as node_id, score, embedding" in query_string
    assert len(results) == 1
    assert str(results[0].id) == node_id
    assert results[0].payload is None
    assert results[0].vector == returned_vector


@pytest.mark.asyncio
async def test_search_with_payload_preserves_payload_return():
    node_id = str(uuid4())
    adapter = _create_neptune_adapter_with_response(
        [
            {
                "payload": {
                    "~id": node_id,
                    "~properties": {"text": "hello"},
                },
                "score": 0.2,
            }
        ]
    )

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2],
        limit=5,
        include_payload=True,
        with_vector=False,
    )

    query_string = adapter._client.query.call_args.args[0]
    assert "RETURN node as payload, score" in query_string
    assert len(results) == 1
    assert str(results[0].id) == node_id
    assert results[0].payload == {"text": "hello"}
    assert results[0].vector is None

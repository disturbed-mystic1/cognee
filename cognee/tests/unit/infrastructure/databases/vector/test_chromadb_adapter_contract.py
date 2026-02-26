from uuid import uuid4
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("chromadb")

from cognee.infrastructure.databases.vector.chromadb.ChromaDBAdapter import ChromaDBAdapter


def _create_adapter() -> ChromaDBAdapter:
    embedding_engine = AsyncMock()
    embedding_engine.embed_text = AsyncMock(return_value=[[0.1, 0.2]])
    return ChromaDBAdapter(url="http://localhost:3002", api_key="test-token", embedding_engine=embedding_engine)


@pytest.mark.asyncio
async def test_search_without_payload_requests_only_distances():
    adapter = _create_adapter()
    collection = AsyncMock()

    node_1 = str(uuid4())
    node_2 = str(uuid4())
    collection.query = AsyncMock(
        return_value={
            "ids": [[node_1, node_2]],
            "distances": [[0.2, 0.4]],
        }
    )
    adapter.get_collection = AsyncMock(return_value=collection)

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2],
        limit=2,
        include_payload=False,
    )

    collection.query.assert_awaited_once_with(
        query_embeddings=[[0.1, 0.2]],
        include=["distances"],
        n_results=2,
    )
    assert len(results) == 2
    assert all(result.payload is None for result in results)


@pytest.mark.asyncio
async def test_search_with_vector_returns_vectors():
    adapter = _create_adapter()
    collection = AsyncMock()

    node_id = str(uuid4())
    returned_vector = [0.9, 0.8]
    collection.query = AsyncMock(
        return_value={
            "ids": [[node_id]],
            "distances": [[0.1]],
            "embeddings": [[returned_vector]],
        }
    )
    adapter.get_collection = AsyncMock(return_value=collection)

    results = await adapter.search(
        collection_name="Entity_name",
        query_vector=[0.1, 0.2],
        limit=1,
        include_payload=False,
        with_vector=True,
    )

    collection.query.assert_awaited_once_with(
        query_embeddings=[[0.1, 0.2]],
        include=["distances", "embeddings"],
        n_results=1,
    )
    assert len(results) == 1
    assert results[0].payload is None
    assert results[0].vector == returned_vector


@pytest.mark.asyncio
async def test_batch_search_with_vectors_sets_vector_field_directly():
    adapter = _create_adapter()
    adapter.embed_data = AsyncMock(return_value=[[0.1, 0.2], [0.3, 0.4]])

    collection = AsyncMock()
    node_1 = str(uuid4())
    node_2 = str(uuid4())
    vector_1 = [0.9, 0.8]
    vector_2 = [0.7, 0.6]
    collection.query = AsyncMock(
        return_value={
            "ids": [[node_1], [node_2]],
            "distances": [[0.1], [0.2]],
            "embeddings": [[vector_1], [vector_2]],
        }
    )
    adapter.get_collection = AsyncMock(return_value=collection)

    results = await adapter.batch_search(
        collection_name="Entity_name",
        query_texts=["query one", "query two"],
        limit=1,
        with_vectors=True,
        include_payload=False,
    )

    collection.query.assert_awaited_once_with(
        query_embeddings=[[0.1, 0.2], [0.3, 0.4]],
        include=["distances", "embeddings"],
        n_results=1,
    )
    assert len(results) == 2
    assert results[0][0].payload is None
    assert results[1][0].payload is None
    assert results[0][0].vector == vector_1
    assert results[1][0].vector == vector_2

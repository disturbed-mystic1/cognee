from uuid import uuid4

from cognee.infrastructure.databases.vector.models.ScoredResult import ScoredResult


def test_scored_result_accepts_vector():
    result = ScoredResult(
        id=uuid4(),
        score=0.42,
        payload={"text": "hello"},
        vector=[0.1, 0.2, 0.3],
    )

    assert result.payload == {"text": "hello"}
    assert result.vector == [0.1, 0.2, 0.3]


def test_scored_result_vector_defaults_to_none():
    result = ScoredResult(id=uuid4(), score=0.42)

    assert result.payload is None
    assert result.vector is None

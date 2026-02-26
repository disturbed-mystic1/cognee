from typing import Any, Dict, Optional
from uuid import UUID
from pydantic import BaseModel


class ScoredResult(BaseModel):
    """
    Represents the result of a scoring operation with an identification and associated data.

    Attributes:

    - id (UUID): Unique identifier for the scored result.
    - score (float): The score associated with the result, where a lower score indicates a
    better outcome.
    - payload (Optional[Dict[str, Any]]): Additional information related to the score, stored as
    key-value pairs in a dictionary.
    - vector (Optional[list[float]]): The embedding vector associated with the result when
    requested by the caller.
    """

    id: UUID
    score: float  # Lower score is better
    payload: Optional[Dict[str, Any]] = None
    vector: Optional[list[float]] = None

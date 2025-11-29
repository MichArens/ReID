from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime


class EmbeddingModel(BaseModel):
    id: str
    person_id: str
    timestamp: float
    embedding: List[float]  # 512-dimensional vector
    created_at: Optional[datetime] = None


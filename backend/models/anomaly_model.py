from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class AnomalyModel(BaseModel):
    id: str
    person_id: str
    video_id: str
    timestamp: float
    description: str
    created_at: Optional[datetime] = None


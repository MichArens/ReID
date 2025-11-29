from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class AppearanceModel(BaseModel):
    id: str
    person_id: str
    video_id: str
    start_ts: float
    end_ts: float
    created_at: Optional[datetime] = None


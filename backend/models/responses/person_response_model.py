from pydantic import BaseModel
from typing import List


class AppearanceResponse(BaseModel):
    """Simplified appearance for API response"""
    video_id: str
    start_ts: float
    end_ts: float


class PersonResponse(BaseModel):
    person_id: str
    appearances: List[AppearanceResponse]

from pydantic import BaseModel

class Appearance(BaseModel):
    id: str
    video_id: str
    start_ts: float
    end_ts: float
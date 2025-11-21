from pydantic import BaseModel

class AnomalityResponse(BaseModel):
    video_id: str
    timestamp: float
    type: str
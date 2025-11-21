from pydantic import BaseModel
from enums.video_process_status_enum import VideoProcessStatus

class VideoStatusResponse(BaseModel):
    video_id: str
    status: VideoProcessStatus
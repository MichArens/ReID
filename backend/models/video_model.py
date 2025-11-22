import datetime
from pydantic import BaseModel
from enums.video_process_status_enum import VideoProcessStatus


class VideoModel(BaseModel):
    id: str
    name: str
    path: str
    status: VideoProcessStatus
    created_at: datetime.datetime
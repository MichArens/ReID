from pydantic import BaseModel
from typing import Optional
from datetime import datetime
from enums.video_process_status_enum import VideoProcessStatus


class VideoModel(BaseModel):
    id: str
    file_path: str
    original_filename: Optional[str] = None
    status: VideoProcessStatus = VideoProcessStatus.PROCESSING
    created_at: Optional[datetime] = None


import os
import uuid
from fastapi import UploadFile
import filetype

def is_file_video(file_content: bytes) -> bool:
    kind = filetype.guess(file_content)
    if kind is None or kind.mime.split('/')[0] != 'video':
        return False
    return True

def save_video(file_content: bytes) -> tuple[str, str]:
    video_id = str(uuid.uuid4())
    # Create videos directory if it doesn't exist
    videos_dir = "videos"
    os.makedirs(videos_dir, exist_ok=True)
    
    # Save the file with the video_id as filename
    file_path = os.path.join(videos_dir, f"{video_id}.mp4")
    
    # Write the file to disk
    with open(file_path, "wb") as buffer:
        buffer.write(file_content)
    return video_id, file_path
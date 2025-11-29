import os
import uuid
import subprocess
from typing import Optional, Tuple
from fastapi import UploadFile
import filetype
import cv2
import numpy as np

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

def save_anomaly_images(person_id: str, video_id: str, frame_number: int,
                       prev_crop: Optional[np.ndarray], curr_crop: np.ndarray) -> Tuple[Optional[str], str]:
    """
    Save before and after person crops when an anomaly is detected.
    Returns tuple of (before_path, after_path) or (None, after_path) if no previous crop.
    """
    # Create anomaly_images directory if it doesn't exist
    anomaly_dir = "anomaly_images"
    os.makedirs(anomaly_dir, exist_ok=True)
    
    # Create filename base with person_id (short), video_id (short), and frame number
    person_short = person_id[:8]
    video_short = video_id[:8]
    base_filename = f"{person_short}_{video_short}_frame{frame_number}"
    
    # Save "after" image (current crop)
    after_filename = f"{base_filename}_after.png"
    after_path = os.path.join(anomaly_dir, after_filename)
    cv2.imwrite(after_path, curr_crop)
    
    # Save "before" image (previous crop) if available
    before_path = None
    if prev_crop is not None:
        before_filename = f"{base_filename}_before.png"
        before_path = os.path.join(anomaly_dir, before_filename)
        cv2.imwrite(before_path, prev_crop)
    
    return (before_path, after_path)

def get_output_video_path(video_id: str) -> str:
    """
    Get the file path for an output video with visualizations.
    Creates the output directory if it doesn't exist.
    
    Args:
        video_id: UUID of the video
        
    Returns:
        Full path to save the output video
    """
    output_dir = "output_videos"
    os.makedirs(output_dir, exist_ok=True)
    
    filename = f"{video_id}_tracked.mp4"
    return os.path.join(output_dir, filename)
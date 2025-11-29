"""
Mini Re-ID Service - FastAPI REST API
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import List
from contextlib import asynccontextmanager
from multiprocessing import Queue
from collections import defaultdict
import uvicorn
import datetime

from enums.video_process_status_enum import VideoProcessStatus
from models.responses.anomality_response_model import AnomalityResponse
from models.responses.videos_response_model import VideosResponse
from models.responses.person_response_model import PersonResponse, AppearanceResponse
from models.video_model import VideoModel
from utils.file_utils import is_file_video, save_video
from worker import Worker
from services.db_service import db_service

video_queue = Queue()
worker = Worker(video_queue)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Connect to database
    await db_service.connect()
    # Start worker
    worker.start()
    yield
    # Cleanup
    worker.stop()
    await db_service.disconnect()


app = FastAPI(title="Mini Re-ID Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}


@app.post("/videos", response_model=VideosResponse, status_code=202)
async def post_video(file: UploadFile = File(...)):
    """Upload a new video and enqueue it for processing. Returns a new video_id."""
    content = await file.read()
    
    if not is_file_video(content):
        raise HTTPException(status_code=400, detail="File must be a video")
    
    video_id, file_path = save_video(content)
    
    # Save video metadata to database
    video_model = VideoModel(
        id=video_id,
        file_path=file_path,
        original_filename=file.filename or "unknown.mp4",
        status=VideoProcessStatus.PROCESSING,
        created_at=datetime.datetime.utcnow()
    )
    
    await db_service.execute(
        """
        INSERT INTO videos (id, file_path, original_filename, status, created_at)
        VALUES ($1, $2, $3, $4, $5)
        """,
        video_model.id,
        video_model.file_path,
        video_model.original_filename,
        video_model.status.value,
        video_model.created_at
    )
    
    # Add to processing queue (video_id, file_path)
    video_queue.put((video_id, file_path))
    
    return VideosResponse(video_id=video_id)


@app.get("/videos/{video_id}/status", response_model=VideoModel)
async def get_video_status(video_id: str):
    """Get the status of a video"""
    row = await db_service.fetch_one(
        """
        SELECT id, file_path, original_filename, status, created_at
        FROM videos
        WHERE id = $1
        """,
        video_id
    )
    
    if not row:
        raise HTTPException(status_code=404, detail="Video not found")
    
    return VideoModel(
        id=str(row['id']),
        file_path=row['file_path'],
        original_filename=row['original_filename'],
        status=VideoProcessStatus(row['status']),
        created_at=row['created_at']
    )


@app.get("/persons", response_model=List[PersonResponse])
async def get_persons():
    """
    Return a JSON list where each element contains:
    person_id and appearances (all {video_id, start_ts, end_ts} segments where that person is visible).
    """
    rows = await db_service.get_persons_with_appearances()
    
    # Group appearances by person_id
    persons_dict: dict[str, list[AppearanceResponse]] = defaultdict(list)
    
    for row in rows:
        person_id = str(row['person_id'])
        if row['video_id'] is not None:
            persons_dict[person_id].append(AppearanceResponse(
                video_id=str(row['video_id']),
                start_ts=row['start_ts'],
                end_ts=row['end_ts']
            ))
        elif person_id not in persons_dict:
            # Person exists but has no appearances yet
            persons_dict[person_id] = []
    
    # Build response
    return [
        PersonResponse(person_id=person_id, appearances=appearances)
        for person_id, appearances in persons_dict.items()
    ]


@app.get("/persons/{person_id}/anomalies", response_model=List[AnomalityResponse])
async def get_person_anomalies(person_id: str):
    """Return the appearance-change (anomaly) events detected for that specific person."""
    # First check if person exists
    person = await db_service.fetch_one(
        "SELECT id FROM persons WHERE id = $1",
        person_id
    )
    
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    
    rows = await db_service.get_anomalies_by_person(person_id)
    
    return [
        AnomalityResponse(
            video_id=str(row['video_id']),
            timestamp=row['timestamp'],
            type=row['type']
        )
        for row in rows
    ]


if __name__ == "__main__":
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=8001, 
        reload=False,
        reload_excludes=[
            "videos",
            "logs",
            "*.mp4",
            "*.log",
            "*.pt"
        ]
    )

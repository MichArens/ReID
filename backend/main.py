from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import List
from contextlib import asynccontextmanager
from multiprocessing import Queue
import uvicorn
import datetime

from enums.video_process_status_enum import VideoProcessStatus
from models.responses.anomality_response_model import AnomalityResponse
from models.responses.videos_response_model import VideosResponse
from models.responses.person_response_model import PersonResponse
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

app = FastAPI(title="Simple API", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/videos/upload", response_model=VideosResponse, status_code=202)
async def post_video(file: UploadFile = File(...)):
    """Upload and store a video file"""
    content = await file.read()
    
    if not is_file_video(content):
        raise HTTPException(status_code=400, detail="File must be a video")
    
    video_id, file_path = save_video(content)
    
    # Save video metadata to database
    video_model = VideoModel(
        id=video_id,
        name=file.filename or "unknown.mp4",
        path=file_path,
        status=VideoProcessStatus.PROCESSING,
        created_at=datetime.datetime.utcnow()
    )
    
    await db_service.execute(
        """
        INSERT INTO videos (id, name, path, status, created_at)
        VALUES ($1, $2, $3, $4, $5)
        """,
        video_model.id,
        video_model.name,
        video_model.path,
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
        SELECT id, name, path, status, created_at
        FROM videos
        WHERE id = $1
        """,
        video_id
    )
    
    if not row:
        raise HTTPException(status_code=404, detail="Video not found")
    
    return VideoModel(
        id=str(row['id']),  # Convert UUID to string
        name=row['name'],
        path=row['path'],
        status=VideoProcessStatus(row['status']),
        created_at=row['created_at']
    )

@app.get("/persons", response_model=List[PersonResponse])
def get_persons():
    pass

@app.get("/persons/{person_id}/anomalies", response_model=List[AnomalityResponse])
def get_person_anomalies(person_id: str):
    pass

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


from fastapi import FastAPI, File, UploadFile, HTTPException
from typing import List
from contextlib import asynccontextmanager
from multiprocessing import JoinableQueue
import uvicorn

from enums.video_process_status_enum import VideoProcessStatus
from models.responses.anomality_response_model import AnomalityResponse
from models.responses.videos_response_model import VideosResponse
from models.responses.person_response_model import PersonResponse
from models.responses.videos_status_response import VideoStatusResponse
from utils.file_utils import is_file_video, save_video
from worker import Worker

video_queue = JoinableQueue()
worker = Worker(video_queue)

@asynccontextmanager
async def lifespan(app: FastAPI):
    worker.start()
    yield
    worker.stop()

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
    
    video_queue.put(file_path)
    
    return VideosResponse(video_id=video_id)

@app.get("/videos/{video_id}/status", response_model=VideoStatusResponse)
def get_video_status(video_id: str):
    """Get the status of a video"""
    return VideoStatusResponse(video_id=video_id, status=VideoProcessStatus.PROCESSING)

@app.get("/persons", response_model=List[PersonResponse])
def get_persons():
    pass

@app.get("/persons/{person_id}/anomalies", response_model=List[AnomalityResponse])
def get_person_anomalies(person_id: str):
    pass

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


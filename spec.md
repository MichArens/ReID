# Project: Person Re-ID Mini-Service (Fixed Spec)

## 1. Overview

A REST micro-service to ingest videos, track individuals across clips while maintaining stable IDs (Re-ID), and detect appearance anomalies (e.g., adding/removing a bag)1111. The system is containerized and hardware-agnostic.

## 2. System Architecture

- **API Service (FastAPI)**: Handles uploads, serves metadata, and streams visualization.
- **Task Queue (Redis)**: Decouples upload from heavy processing2.
- **Worker Service**: Performs the heavy lifting (YOLO, Re-ID, VLM) consuming jobs from Redis.
- **Data Layer**:
  - **SQLite**: Metadata, temporal segments, and anomaly logs.
  - **ChromaDB**: Vector storage for Face Embeddings (ID anchoring).
  - **File System**: Raw videos and processed visualizations.

## 3. Tech Stack & Technical Choices

| Component | Technology | Justification |
|-----------|------------|---------------|
| Containerization | Docker Compose | Orchestrates API, Worker, and Redis for one-command startup. |
| Device logic | Torch (Dynamic) | Auto-detects cuda (NVIDIA), mps (Mac Silicon), or cpu. |
| Detection | YOLOv8n | Fast, accurate person detection (Class 0). |
| Re-ID (Face) | InsightFace (buffalo_l) | Primary ID anchor. Robust to clothing changes. |
| Appearance | CLIP (ViT-B-32) | Generates body embeddings to measure visual drift (anomalies). |
| Describer | Qwen2-VL-2B-Instruct | (Conditional) Generates text descriptions of anomalies if GPU is present. |

## 4. Database Schema

### 4.1 Relational (SQLite)

**videos**
- `video_id` (PK): UUID.
- `status`: queued, processing, completed, failed.

**persons**
- `person_id` (PK): UUID (stable across videos)3.

**appearances**
- `id` (PK), `person_id` (FK), `video_id` (FK).
- `start_ts` (FLOAT), `end_ts` (FLOAT).

**anomalies**
- `id` (PK), `person_id` (FK), `video_id` (FK).
- `timestamp` (FLOAT)4.
- `type` (TEXT): Default to "object_change" (matches PDF requirement)5.
- `description` (TEXT): AI-generated explanation (e.g., "Person picked up a bag").

### 4.2 Vector (ChromaDB)

**Collection face_identities**: Stores 512-dim Face Embeddings + person_id.

## 5. API Specification

### 5.1 Core Endpoints (Mandatory)

**POST /videos**

- **Action**: Saves file, creates DB entry, enqueues job.
- **Response**: `{"video_id": "uuid", "status": "queued"}`66.

**GET /persons**

- **Action**: Aggregates appearance windows.
- **Response**: JSON
```json
[
  {
    "person_id": "pid_1",
    "appearances": [
      {"video_id": "vid_1", "start_ts": 2.0, "end_ts": 5.4},
      {"video_id": "vid_2", "start_ts": 1.3, "end_ts": 16.9}
    ]
  }
]
```
77777777.

**GET /persons/{person_id}/anomalies**

- **Action**: Returns detected changes.
- **Response**: JSON
```json
[
  {
    "video_id": "vid_1",
    "timestamp": 12.4,
    "type": "object_change",
    "description": "Person is now holding a red bag"
  }
]
```
8888.

### 5.2 Bonus Endpoint (Visualization)

**GET /videos/{video_id}/visualize**

- **Action**: Returns a processed video file (or stream).
- **Content**: Original video with bounding boxes, person_id labels, and "ANOMALY DETECTED" flashing text overlay9.

## 6. Worker Logic & Algorithm

**Function**: `process_video(video_id)`

### A. Startup & Device Check

- **Detect Hardware**: `device = "cuda" if cuda else "mps" if mps else "cpu"`.
- **Load Models**: Move YOLO, InsightFace, and CLIP to device.
- **Constraint**: If `device == "cpu"`, disable Qwen2-VL (or use strictly for major anomalies) to prevent timeouts.

### B. Frame Processing Loop

1. **Detection**: YOLOv8 detects persons.
2. **Tracking (ByteTrack/IOU)**: Associate current boxes with immediate previous frame boxes to maintain temporary tracklets.
3. **ID Resolution (Every N frames or on high-quality face)**:
   - Extract Face. Generate Embedding.
   - Query ChromaDB (threshold < 0.6).
   - Match: Assign existing person_id.
   - No Match: Create new person_id, store Face in ChromaDB.
   - Fallback: If back is turned, rely on ByteTrack tracklet ID.
4. **Anomaly Detection**:
   - Extract Body Crop -> CLIP Embedding.
   - Compare with person_id's "Rolling Average Baseline".
   - If Distance > 0.3 (Threshold):
     - Log Anomaly (timestamp, type="object_change").
     - VLM Step: If GPU available, prompt Qwen2-VL: "Describe what changed in appearance." Save to description.
   - Update Baseline to current embedding (to avoid repeated firing).
5. **Visualization (Bonus)**:
   - Draw BBox + ID on frame using OpenCV.
   - Write processed frames to `processed_{video_id}.mp4`.

## 7. Deployment Configuration

**docker-compose.yml**

Must define three services:

- **redis**: Standard image.
- **api**: Exposes port 8000. Mounts `./uploads` and `./data`.
- **worker**: Scaling factor 1. Mounts `./uploads` and `./data`. Depends on redis.

**Environment Variables**:

- `ENABLE_VLM`: true (default) or false (for CPU-only setups).
- `CHROMA_PATH`: ./data/chroma_db.

## 8. Verification Plan

**The Girl (Video 1 & 2)**:

- Check: Single person_id across both clips.
- Check: anomalies list is empty []10.

**The Male (Video 1 & 2)**:

- Check: Single person_id across both clips.
- Check: anomalies list contains entries corresponding to bag pickup/drop events11.

**Technical Sanity**:

- Run `docker-compose up`.
- Ensure logs show "Using Device: CUDA/MPS/CPU" correctly.

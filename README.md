# Person Re-Identification Service

A video analytics service that tracks and re-identifies persons across multiple videos, detects appearance changes (anomalies), and stores results in a PostgreSQL database with vector similarity search capabilities.

## Key Features

- **Cross-Video Person Tracking** - Identify the same person across different video uploads using deep learning embeddings
- **Real-Time Anomaly Detection** - Detect when a person picks up, drops, or changes items they're carrying
- **Persistent Gallery** - Store person embeddings in PostgreSQL with pgvector for fast similarity matching
- **Background Processing** - Async video processing with a dedicated worker process
- **Annotated Output Videos** - Generate videos with bounding boxes, person IDs, and item detections

---

## Tech Stack

| Technology | Purpose | Why Chosen |
|------------|---------|------------|
| **FastAPI** | REST API | Async-native, automatic OpenAPI docs, excellent type hints support, high performance |
| **PostgreSQL + pgvector** | Database + Vector Search | Native 512-dim vector similarity operations, HNSW index for fast nearest-neighbor queries |
| **PyTorch + CUDA** | Deep Learning Framework | GPU acceleration for inference, industry standard, extensive ecosystem |
| **Ultralytics YOLO** | Object Detection | YOLO11n-pose for person detection + keypoints, YOLOv8-WorldV2 for open-vocabulary object detection |
| **torchreid (OSNet-AIN)** | ReID Embeddings | State-of-the-art person re-identification model, robust to occlusions, 512-dimensional features |
| **BotSort** | Multi-Object Tracking | Robust tracking with built-in re-ID association, handles occlusions well |
| **OpenCV** | Video Processing | Industry standard for video I/O and image manipulation |
| **asyncpg** | Database Driver | High-performance async PostgreSQL driver, native pgvector support |
| **Docker Compose** | Infrastructure | Easy PostgreSQL + pgAdmin setup, reproducible development environment |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FastAPI Server                                  │
│                                                                             │
│   POST /videos ──────► Video Queue ──────► Worker Process                   │
│   GET /videos/{id}/status                       │                           │
│   GET /persons                                  │                           │
│   GET /persons/{id}/anomalies                   ▼                           │
│                                          ┌─────────────┐                    │
│                                          │ ReID Service│                    │
│                                          └─────────────┘                    │
│                                                 │                           │
│                                                 ▼                           │
│                                          ┌─────────────┐                    │
│                                          │  PostgreSQL │                    │
│                                          │  + pgvector │                    │
│                                          └─────────────┘                    │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Request Flow

1. **Video Upload** - Client uploads video via `POST /videos`
2. **Queue Processing** - Video is saved to disk and added to processing queue
3. **Worker Pickup** - Background worker picks up video from queue
4. **ReID Processing** - ReIDService processes video frame-by-frame
5. **Database Storage** - Results (persons, appearances, anomalies, embeddings) saved to PostgreSQL
6. **Status Updates** - Client can poll `GET /videos/{id}/status` for completion

---

## ReID Service Detection Pipeline

```
Video Frame
    │
    ▼
┌─────────────────────────────────────────────────┐
│  YOLO11n-Pose Detection                         │
│  • Detect persons with bounding boxes           │
│  • Extract 17 keypoints (wrists for item det)   │
│  • Filter by minimum bounding box size (15px)   │
└─────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────┐
│  BotSort Multi-Object Tracking                  │
│  • Assign persistent track IDs to detections    │
│  • Track stability check (5 frames minimum)     │
│  • Handle occlusions and re-appearances         │
└─────────────────────────────────────────────────┘
    │
    ├──────────────────────────────┐
    ▼                              ▼
┌────────────────────────┐   ┌────────────────────────┐
│  Feature Extraction    │   │  Object Detection      │
│  (OSNet-AIN)           │   │  (YOLOv8-WorldV2)      │
│                        │   │                        │
│  • Extract 512-dim     │   │  • Detect handheld     │
│    embedding from crop │   │    items (bags, phones,│
│  • Horizontal flip     │   │    bottles, etc.)      │
│    augmentation        │   │  • Check proximity to  │
│  • Random erasing      │   │    wrist keypoints     │
│    for robustness      │   │  • Assign to nearest   │
└────────────────────────┘   │    person              │
    │                        └────────────────────────┘
    │                                    │
    ▼                                    ▼
┌────────────────────────┐   ┌────────────────────────┐
│  Gallery Manager       │   │  Person State Manager  │
│                        │   │                        │
│  • Search existing     │   │  • Track holding state │
│    gallery for match   │   │  • Store item metadata │
│  • Cosine similarity   │   │    (color, size)       │
│    threshold: 0.65     │   │  • Detect anomalies:   │
│  • Coexistence check   │   │    - started_holding   │
│    (same frame = diff  │   │    - stopped_holding   │
│    person)             │   │    - returned_without  │
│  • Create new person   │   │    - different_item    │
│    if no match found   │   │                        │
└────────────────────────┘   └────────────────────────┘
    │                                    │
    └──────────────┬─────────────────────┘
                   ▼
           ┌───────────────┐
           │   Database    │
           │               │
           │  • persons    │
           │  • embeddings │
           │  • appearances│
           │  • anomalies  │
           └───────────────┘
```

### Anomaly Detection Events

| Event Type | Severity | Description |
|------------|----------|-------------|
| `person_entered` | INFO | Person became stable in frame (tracked for 5+ frames) |
| `person_left` | INFO | Person left the frame |
| `started_holding` | INFO | Person picked up an item |
| `stopped_holding` | INFO | Person put down an item |
| `returned_without_item` | ANOMALY | Person returned but no longer has their item |
| `returned_with_different_item` | WARNING | Person returned with a different item (color/size changed) |
| `returned_with_same_item` | INFO | Person returned with the same item |

---

## Project Structure

```
deepface/
├── backend/
│   ├── main.py                      # FastAPI application entry point
│   ├── worker.py                    # Background video processing worker
│   ├── requirements.txt             # Python dependencies
│   │
│   ├── services/
│   │   ├── db_service.py            # Async database operations (asyncpg)
│   │   └── reid/
│   │       ├── reid_service.py      # Main ReID orchestrator
│   │       ├── feature_extractor.py # OSNet-AIN embedding extraction
│   │       ├── gallery_manager.py   # Person gallery matching
│   │       ├── person_state_manager.py # State tracking & anomalies
│   │       ├── constants.py         # Configuration values
│   │       └── utils.py             # Helper functions
│   │
│   ├── models/
│   │   ├── video_model.py           # Video metadata model
│   │   ├── person_model.py          # Person model
│   │   ├── anomaly_model.py         # Anomaly model
│   │   ├── reid/
│   │   │   ├── person_state.py      # Person state dataclass
│   │   │   ├── item_metadata.py     # Held item metadata
│   │   │   ├── anomaly.py           # Anomaly event structures
│   │   │   └── constants.py         # Model constants
│   │   └── responses/               # API response models
│   │
│   ├── enums/
│   │   └── video_process_status_enum.py
│   │
│   ├── utils/
│   │   └── file_utils.py            # File handling utilities
│   │
│   ├── videos/                      # Uploaded & output videos
│   └── logs/                        # Per-video processing logs
│
├── database/
│   └── init.sql                     # PostgreSQL schema with pgvector
│
└── docker-compose.yml               # PostgreSQL + pgAdmin setup
```

### Key Files Explained

#### API Layer

| File | Description |
|------|-------------|
| `backend/main.py` | FastAPI application with endpoints for video upload, status checking, person listing, and anomaly retrieval. Manages lifecycle of worker and database connection. |
| `backend/worker.py` | Background worker process that consumes videos from a multiprocessing queue. Initializes ReIDService and processes each video asynchronously. |

#### ReID Service Core

| File | Description |
|------|-------------|
| `services/reid/reid_service.py` | **Main orchestrator**. Loads ML models (YOLO, OSNet), processes video frames, coordinates detection/tracking/matching/anomaly detection, and saves results to database. |
| `services/reid/feature_extractor.py` | Wraps OSNet-AIN model from torchreid. Extracts normalized 512-dimensional embeddings from person crops. Supports augmentation (flip, random erasing). |
| `services/reid/gallery_manager.py` | Manages the person gallery for re-identification. Handles track-to-person assignment, cosine similarity matching, coexistence conflict detection, and gallery updates. |
| `services/reid/person_state_manager.py` | Tracks per-person state across frames. Detects state transitions (holding/not holding items) and generates anomaly events. Handles occlusion-aware item tracking. |

#### Database

| File | Description |
|------|-------------|
| `services/db_service.py` | Async database service using asyncpg connection pool. Provides methods for CRUD operations on videos, persons, appearances, anomalies, and embeddings. |
| `database/init.sql` | PostgreSQL schema. Creates tables for videos, persons, appearances, anomalies, and embedding_gallery. Enables pgvector extension with HNSW index for fast similarity search. |

---

## Setup Instructions

### Prerequisites

- **Docker** and **Docker Compose** - For PostgreSQL database
- **Python 3.10+** - For backend service
- **CUDA 12.8+** (optional) - For GPU acceleration (highly recommended)
- **NVIDIA GPU** (optional) - RTX series or equivalent for real-time processing

### 1. Database Setup

Start PostgreSQL with pgvector and pgAdmin:

```bash
docker-compose up -d
```

This will start:
- **PostgreSQL** on port `5432` with pgvector extension
- **pgAdmin** on port `5050` (access at http://localhost:5050)

Default credentials:
- PostgreSQL: `admin` / `password123`
- pgAdmin: `user@example.com` / `password123`

### 2. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies (with CUDA 12.8 support)
pip install -r requirements.txt
```

### 3. Download YOLO Models

The models will be automatically downloaded on first run, or you can pre-download them:

```bash
# These will be downloaded to the backend/ directory
# - yolo11n-pose.pt (pose estimation)
# - yolov8l-worldv2.pt (open-vocabulary object detection)
```

### 4. Run the Server

```bash
cd backend
python main.py
```

The server will start on `http://localhost:8001`

### 5. Verify Installation

```bash
# Health check
curl http://localhost:8001/health

# Should return: {"status": "healthy"}
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_PORT` | `5432` | PostgreSQL port |
| `DB_USER` | `admin` | Database username |
| `DB_PASSWORD` | `password123` | Database password |
| `DB_NAME` | `vector_db` | Database name |

---

## API Reference

### Upload Video

```http
POST /videos
Content-Type: multipart/form-data

file: <video_file>
```

**Response** (202 Accepted):
```json
{
  "video_id": "f400b1f9-6eea-4bad-97e9-db21e38de64e"
}
```

### Check Video Status

```http
GET /videos/{video_id}/status
```

**Response**:
```json
{
  "id": "f400b1f9-6eea-4bad-97e9-db21e38de64e",
  "file_path": "videos/f400b1f9-6eea-4bad-97e9-db21e38de64e.mp4",
  "original_filename": "surveillance.mp4",
  "status": "completed",
  "created_at": "2024-01-15T10:30:00Z"
}
```

Status values: `processing`, `completed`, `failed`

### List All Persons

```http
GET /persons
```

**Response**:
```json
[
  {
    "person_id": "abc12345-...",
    "appearances": [
      {
        "video_id": "f400b1f9-...",
        "start_ts": 2.5,
        "end_ts": 15.3
      }
    ]
  }
]
```

### Get Person Anomalies

```http
GET /persons/{person_id}/anomalies
```

**Response**:
```json
[
  {
    "video_id": "f400b1f9-...",
    "timestamp": 8.2,
    "type": "stopped_holding"
  }
]
```

---

## Configuration Constants

Key tuning parameters in `backend/services/reid/constants.py`:

| Constant | Value | Description |
|----------|-------|-------------|
| `CONF_THRESHOLD` | 0.6 | Minimum confidence for person detection |
| `SIMILARITY_THRESH` | 0.65 | Cosine similarity threshold for person matching |
| `MIN_TRACK_FRAMES` | 5 | Frames before track is considered stable |
| `MAX_GALLERY_SIZE` | 100 | Maximum embeddings per person in gallery |
| `GALLERY_FREQ` | 10 | Add new embedding every N frames |
| `START_HOLDING_CONF` | 0.35 | Confidence to start holding state |
| `MAINTAIN_HOLDING_CONF` | 0.10 | Confidence to maintain holding state |
| `STOP_HOLDING_FRAMES` | 20 | Frames without item to stop holding |

---

## Database Schema

```sql
-- Enable pgvector for 512-dim embeddings
CREATE EXTENSION IF NOT EXISTS vector;

-- Videos table
CREATE TABLE videos (
    id UUID PRIMARY KEY,
    file_path TEXT NOT NULL,
    original_filename TEXT,
    output_path TEXT,
    status video_status NOT NULL DEFAULT 'processing',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Persons table (cross-video identity)
CREATE TABLE persons (
    id UUID PRIMARY KEY,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Appearances (when a person was seen in a video)
CREATE TABLE appearances (
    id UUID PRIMARY KEY,
    person_id UUID REFERENCES persons(id),
    video_id UUID REFERENCES videos(id),
    start_ts FLOAT NOT NULL,
    end_ts FLOAT NOT NULL
);

-- Anomalies (appearance change events)
CREATE TABLE anomalies (
    id UUID PRIMARY KEY,
    person_id UUID REFERENCES persons(id),
    video_id UUID REFERENCES videos(id),
    timestamp FLOAT NOT NULL,
    type TEXT NOT NULL
);

-- Embedding gallery (for re-identification)
CREATE TABLE embedding_gallery (
    id UUID PRIMARY KEY,
    person_id UUID REFERENCES persons(id),
    timestamp FLOAT NOT NULL,
    embedding vector(512) NOT NULL  -- pgvector type
);

-- HNSW index for fast similarity search
CREATE INDEX ON embedding_gallery USING hnsw (embedding vector_cosine_ops);
```

---

## Processing Logs

Each video generates a dedicated log file at `backend/logs/{video_id}.log` containing:

- Frame processing progress
- Person detections and matches
- Object detections near wrists
- Anomaly events
- Final statistics

Example log output:
```
10:30:15 | INFO | PROCESSING VIDEO: f400b1f9-...
10:30:15 | INFO | Video info: 1920x1080, 30fps, 450 frames
10:30:16 | INFO | Frame 50: Person abc12345... first appearance (new)
10:30:17 | INFO | [started_holding] Person abc12345...
10:30:25 | WARNING | [returned_without_item] Person abc12345...
10:30:30 | INFO | VIDEO PROCESSING COMPLETE
```

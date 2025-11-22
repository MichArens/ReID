# Person Re-ID Mini-Service - Simplified Spec

## Overview

A simplified REST micro-service to ingest videos, detect and track persons, and maintain stable person IDs across multiple videos using face-based Re-ID. This spec focuses on incremental, achievable milestones.

## Current Implementation State

**What We Have:**
- FastAPI service with video upload endpoint (`POST /videos/upload`)
- Multiprocessing worker queue (`worker.py`) for async processing
- Response models for persons, anomalies, and videos
- Basic file handling utilities (video validation, storage)
- Stub endpoints for `/persons` and `/persons/{person_id}/anomalies`
- Status checking endpoint (`GET /videos/{video_id}/status`)

**What's Missing:**
- Database layer (SQLite for metadata, ChromaDB for embeddings)
- ML models integration (YOLO, InsightFace)
- Actual video processing logic
- Cross-video person Re-ID implementation

---

## Architecture (Simplified)

```
┌─────────────┐
│   FastAPI   │ ← HTTP requests
│   (main.py) │
└──────┬──────┘
       │
       ├─→ SQLite (videos, persons, appearances)
       │
       ├─→ ChromaDB (face embeddings)
       │
       └─→ JoinableQueue
              │
              ↓
       ┌─────────────┐
       │   Worker    │
       │ (worker.py) │
       └─────────────┘
```

**Components:**
- **FastAPI Service**: Handles video uploads, serves metadata
- **Multiprocessing Worker**: Processes videos asynchronously (NO Redis needed)
- **SQLite Database**: Stores videos, persons, appearances, anomalies
- **ChromaDB**: Vector storage for face embeddings (Re-ID)
- **File System**: Raw video storage in `videos/` directory

---

## Implementation Phases

### Phase 1: Database Setup + Basic Detection

**Goals:**
- Set up SQLite schema
- Set up ChromaDB collection
- Integrate YOLO for person detection
- Update video status tracking

**Tasks:**
1. Create SQLite database with tables (videos, persons, appearances, anomalies)
2. Initialize ChromaDB collection for face embeddings
3. Add database utility functions (CRUD operations)
4. Integrate YOLOv8n person detection in worker
5. Update video status: queued → processing → completed/failed
6. Detect PyTorch device (cuda/mps/cpu) for hardware-agnostic operation

**Deliverables:**
- Working person detection in videos
- Database populated with video metadata
- Processing status properly tracked

### Phase 2: Cross-Video Re-ID

**Goals:**
- Implement face-based Re-ID
- Maintain stable person IDs across videos
- Track appearance windows

**Tasks:**
1. Integrate InsightFace (buffalo_l model) for face embeddings
2. Extract face crops from YOLO detections
3. Generate 512-dim face embeddings
4. Query ChromaDB for similar faces (threshold < 0.6)
5. Assign existing person_id if match found, create new if not
6. Track appearance windows (start_ts, end_ts) in database
7. Implement `/persons` endpoint to return all persons with appearances
8. Implement `/persons/{person_id}/anomalies` endpoint (return empty list for now)

**Deliverables:**
- Same person recognized across multiple videos
- Stable person_id maintained
- API endpoints returning real data

### Phase 3: Basic Anomaly Detection (Deferred/Optional)

**Goals:**
- Detect appearance changes using CLIP
- Log anomalies to database

**Tasks:**
1. Integrate CLIP (ViT-B-32) for body appearance embeddings
2. Maintain rolling average baseline per person
3. Compare current embedding to baseline
4. Log anomaly if distance > threshold
5. Update anomaly endpoint to return logged anomalies

**Note:** VLM descriptions (Qwen2-VL) are skipped to keep things simple.

---

## API Specification

### Existing Endpoints

#### `POST /videos/upload`
**Action:** Upload a video file for processing

**Request:**
- Content-Type: multipart/form-data
- Body: video file

**Response:**
```json
{
  "video_id": "uuid-string"
}
```
- Status: 202 Accepted

#### `GET /videos/{video_id}/status`
**Action:** Check video processing status

**Response:**
```json
{
  "video_id": "uuid-string",
  "status": "queued" | "processing" | "completed" | "failed"
}
```

### To Implement

#### `GET /persons`
**Action:** List all detected persons with their appearance windows

**Response:**
```json
[
  {
    "person_id": "pid_1",
    "appearances": [
      {
        "video_id": "vid_1",
        "start_ts": 2.0,
        "end_ts": 5.4
      },
      {
        "video_id": "vid_2",
        "start_ts": 1.3,
        "end_ts": 16.9
      }
    ]
  }
]
```

#### `GET /persons/{person_id}/anomalies`
**Action:** Get appearance anomalies for a specific person

**Response:**
```json
[
  {
    "video_id": "vid_1",
    "timestamp": 12.4,
    "type": "object_change"
  }
]
```
**Note:** Returns empty list in Phase 1-2

---

## Database Schema

### SQLite Tables

**videos**
```sql
CREATE TABLE videos (
    video_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,  -- queued, processing, completed, failed
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**persons**
```sql
CREATE TABLE persons (
    person_id TEXT PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

**appearances**
```sql
CREATE TABLE appearances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    start_ts REAL NOT NULL,
    end_ts REAL NOT NULL,
    FOREIGN KEY (person_id) REFERENCES persons(person_id),
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);
```

**anomalies**
```sql
CREATE TABLE anomalies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    timestamp REAL NOT NULL,
    type TEXT NOT NULL DEFAULT 'object_change',
    FOREIGN KEY (person_id) REFERENCES persons(person_id),
    FOREIGN KEY (video_id) REFERENCES videos(video_id)
);
```

### ChromaDB Collection

**Collection:** `face_identities`
- **Embeddings:** 512-dimensional vectors from InsightFace
- **Metadata:** `{"person_id": "uuid", "video_id": "uuid", "timestamp": float}`
- **IDs:** Unique identifier for each face embedding

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| API Framework | FastAPI | REST API server |
| Task Queue | Python multiprocessing.JoinableQueue | Async video processing |
| Metadata DB | SQLite | Store videos, persons, appearances |
| Vector DB | ChromaDB | Face embedding storage & similarity search |
| Person Detection | YOLOv8n (ultralytics) | Detect person bounding boxes |
| Face Re-ID | InsightFace (buffalo_l) | Generate face embeddings |
| Video Processing | OpenCV (cv2) | Read frames, draw visualizations |
| Device Management | PyTorch | Auto-detect cuda/mps/cpu |
| Anomaly Detection | CLIP (Phase 3) | Appearance change detection |

**Dependencies to Add:**
```
torch
torchvision
ultralytics
insightface
opencv-python
chromadb
onnxruntime  # for InsightFace
```

---

## Worker Processing Logic

### Phase 1-2 Implementation

```python
def process_video(video_path: str, video_id: str):
    """
    Process a video file:
    1. Detect persons with YOLO
    2. Extract faces and generate embeddings
    3. Match against ChromaDB to get/create person_id
    4. Track appearance windows
    """
    
    # Update status to "processing"
    update_video_status(video_id, "processing")
    
    try:
        # Load models (once at worker startup)
        # - YOLO model
        # - InsightFace model
        # - Device detection (cuda/mps/cpu)
        
        # Open video with OpenCV
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Track state
        active_persons = {}  # tracklet_id -> person_id mapping
        appearance_windows = {}  # person_id -> (start_ts, last_seen_ts)
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = frame_idx / fps
            
            # 1. Run YOLO detection (class 0 = person)
            results = yolo_model(frame)
            person_boxes = [box for box in results if box.class_id == 0]
            
            # 2. Simple tracking (IOU matching with previous frame)
            # Or use ByteTrack if available
            tracked_persons = track_persons(person_boxes)
            
            # 3. For each detected person
            for track_id, bbox in tracked_persons:
                # Extract face crop from bbox
                face_crop = extract_face(frame, bbox)
                
                if face_crop is not None:
                    # 4. Generate face embedding with InsightFace
                    embedding = insightface_model.get_embedding(face_crop)
                    
                    # 5. Query ChromaDB for similar faces
                    results = chroma_collection.query(
                        query_embeddings=[embedding],
                        n_results=1
                    )
                    
                    # 6. Match or create person_id
                    if results and results['distances'][0][0] < 0.6:
                        # Match found
                        person_id = results['metadatas'][0][0]['person_id']
                    else:
                        # New person
                        person_id = str(uuid.uuid4())
                        create_person(person_id)
                        
                        # Store embedding in ChromaDB
                        chroma_collection.add(
                            embeddings=[embedding],
                            metadatas=[{
                                "person_id": person_id,
                                "video_id": video_id,
                                "timestamp": timestamp
                            }],
                            ids=[f"{person_id}_{timestamp}"]
                        )
                    
                    # 7. Update appearance tracking
                    active_persons[track_id] = person_id
                    
                    if person_id not in appearance_windows:
                        appearance_windows[person_id] = (timestamp, timestamp)
                    else:
                        start_ts, _ = appearance_windows[person_id]
                        appearance_windows[person_id] = (start_ts, timestamp)
            
            frame_idx += 1
        
        # 8. Save appearance windows to database
        for person_id, (start_ts, end_ts) in appearance_windows.items():
            create_appearance(person_id, video_id, start_ts, end_ts)
        
        # 9. Update status to "completed"
        update_video_status(video_id, "completed")
        
    except Exception as e:
        # Handle errors
        print(f"Error processing video {video_id}: {e}")
        update_video_status(video_id, "failed")
```

---

## Deferred Features

These features are intentionally postponed to keep initial implementation simple:

1. **Docker/Docker Compose**: Run locally first, containerize later
2. **Redis/Celery**: Use Python multiprocessing for now
3. **VLM Descriptions**: Skip Qwen2-VL, just log anomaly type
4. **Visualization Endpoint**: No video output with bounding boxes yet
5. **Advanced Anomaly Detection**: Basic CLIP comparison only, no sophisticated logic
6. **Object Tracking Library**: Use simple IOU matching instead of ByteTrack initially

---

## Testing Plan

### Test Videos
Use existing test videos in `backend/`:
- `access_control_part_1.mp4`
- `access_control_part_2.mp4`

### Phase 1 Tests
1. Upload video via `POST /videos/upload`
2. Check status transitions: queued → processing → completed
3. Verify SQLite database populated with video metadata
4. Verify YOLO detects persons in frames

### Phase 2 Tests
1. Upload `access_control_part_1.mp4`
2. Upload `access_control_part_2.mp4`
3. Call `GET /persons` endpoint
4. Verify:
   - Same persons have consistent `person_id` across both videos
   - Appearance windows show correct timestamps
   - Different persons have different `person_id` values
5. Call `GET /persons/{person_id}/anomalies`
6. Verify: Returns empty list (Phase 2 has no anomaly detection)

### Expected Results
- **The Girl**: Should have single `person_id` across both videos, no appearance changes
- **The Male**: Should have single `person_id` across both videos (anomaly detection in Phase 3)

---

## File Structure

```
deepface/
├── backend/
│   ├── main.py                    # FastAPI app
│   ├── worker.py                  # Multiprocessing worker
│   ├── requirements.txt           # Python dependencies
│   ├── database/
│   │   ├── db.py                  # SQLite connection & CRUD
│   │   └── chroma_db.py           # ChromaDB setup & queries
│   ├── models/
│   │   ├── appearence_model.py    # Existing
│   │   └── responses/             # API response models
│   ├── utils/
│   │   ├── file_utils.py          # Existing
│   │   └── video_processor.py     # YOLO + InsightFace logic
│   ├── enums/
│   │   └── video_process_status_enum.py
│   ├── videos/                    # Uploaded videos
│   └── data/
│       ├── deepface.db            # SQLite database
│       └── chroma_db/             # ChromaDB storage
├── spec.md                        # Original complex spec
└── simple_spec.md                 # This simplified spec
```

---

## Next Steps

1. **Install Dependencies**: Add ML libraries to `requirements.txt`
2. **Setup Database Layer**: Create `database/db.py` and `database/chroma_db.py`
3. **Integrate Models**: Add YOLO and InsightFace to worker
4. **Implement Processing**: Complete `worker._process_video()` method
5. **Wire Up Endpoints**: Implement `/persons` and `/persons/{id}/anomalies`
6. **Test**: Run with test videos and verify Re-ID works

---

## Success Criteria

**Phase 1 Complete When:**
- Videos can be uploaded and processed
- YOLO detects persons in frames
- Video status tracked correctly in database

**Phase 2 Complete When:**
- Same person gets same `person_id` across multiple videos
- `/persons` endpoint returns accurate appearance data
- Face-based Re-ID working reliably

**Phase 3 Complete When:**
- Appearance changes detected using CLIP
- Anomalies logged to database
- `/persons/{id}/anomalies` returns real anomaly data


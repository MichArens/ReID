"""
ReID Service - Main orchestrator for person re-identification
"""
import os
import uuid
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional
import logging

from ultralytics import YOLO

from services.db_service import DatabaseService
from services.reid.feature_extractor import FeatureExtractor
from services.reid.gallery_manager import GalleryManager
from services.reid.person_state_manager import PersonStateManager
from services.reid.utils import find_objects_near_wrists, draw_annotations
from services.reid.constants import (
    DEVICE, CONF_THRESHOLD, HAND_OBJECT_CONF,
    HANDHELD_COCO_CLASSES, KP_CONF_THRESH
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

LOGS_DIR = "logs"


@dataclass
class VideoMeta:
    """Video metadata container."""
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float


@dataclass
class FrameStats:
    """Statistics accumulated during frame processing."""
    total_detections: int = 0
    total_objects: int = 0
    persons_seen: set = None
    
    def __post_init__(self):
        if self.persons_seen is None:
            self.persons_seen = set()


def setup_video_logger(video_id: str) -> logging.FileHandler:
    """Setup a file handler for logging video processing to a dedicated file."""
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_file = os.path.join(LOGS_DIR, f"{video_id}.log")
    
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S'
    ))
    
    return file_handler


class ReIDService:
    """
    Person Re-Identification Service.
    
    Processes videos to:
    1. Track and identify persons across frames and videos
    2. Detect appearance changes (anomalies) like holding/losing objects
    3. Save results to database
    """
    
    def __init__(self, db: DatabaseService):
        self.db = db
        self._initialized = False
        self.pose_model: Optional[YOLO] = None
        self.object_model: Optional[YOLO] = None
        self.extractor: Optional[FeatureExtractor] = None
        self.gallery_manager: Optional[GalleryManager] = None
        logger.info("ReIDService created (models not yet loaded)")
    
    def _ensure_initialized(self) -> None:
        """Lazy initialization of ML models."""
        if self._initialized:
            return
        
        logger.info(f"=== Initializing ReID Service on {DEVICE} ===")
        
        logger.info("Loading YOLO Pose Model (yolo11n-pose.pt)...")
        self.pose_model = YOLO("yolo11n-pose.pt")
        self.pose_model.to(DEVICE)
        logger.info("Pose model loaded")
        
        logger.info("Loading YOLO Object Detection Model (yolov8l-worldv2.pt)...")
        self.object_model = YOLO("yolov8l-worldv2.pt")
        self.object_model.to(DEVICE)
        logger.info("Object detection model loaded")
        
        logger.info("Loading Feature Extractor (OSNet-AIN)...")
        self.extractor = FeatureExtractor()
        logger.info("Feature extractor loaded")
        
        self.gallery_manager = GalleryManager(self.extractor)
        logger.info("Gallery manager initialized")
        
        self._initialized = True
        logger.info("=== ReID Service initialization complete ===")
    
    async def _load_gallery_from_db(self) -> None:
        """Load existing gallery embeddings from database."""
        logger.info("Loading gallery embeddings from database...")
        try:
            rows = await self.db.load_gallery_embeddings()
            embeddings_data = [(str(row['person_id']), row['embedding']) for row in rows]
            self.gallery_manager.load_from_db(embeddings_data)
            logger.info(f"Loaded {len(embeddings_data)} embeddings from DB")
        except Exception as e:
            logger.warning(f"Could not load gallery from DB: {e}")
            import traceback
            traceback.print_exc()
    
    async def _create_person(self) -> str:
        """Create a new person in the database and return UUID."""
        return await self.db.create_person()
    
    # -------------------------------------------------------------------------
    # Video I/O
    # -------------------------------------------------------------------------
    
    def _open_video(self, video_path: str) -> tuple[Optional[cv2.VideoCapture], Optional[VideoMeta]]:
        """Open video file and extract metadata."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Could not open video: {video_path}")
            return None, None
        
        meta = VideoMeta(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
            total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            duration_sec=0.0
        )
        meta.duration_sec = meta.total_frames / meta.fps
        
        logger.info(f"Video info:")
        logger.info(f"  Resolution: {meta.width}x{meta.height}")
        logger.info(f"  FPS: {meta.fps}")
        logger.info(f"  Frames: {meta.total_frames}")
        logger.info(f"  Duration: {meta.duration_sec:.1f}s")
        
        return cap, meta
    
    def _setup_writer(
        self,
        video_path: str,
        video_id: str,
        meta: VideoMeta
    ) -> tuple[Optional[cv2.VideoWriter], Optional[str]]:
        """Create video writer with codec fallback."""
        output_dir = os.path.dirname(video_path)
        output_filename = f"output_{video_id}.mp4"
        output_path = os.path.join(output_dir, output_filename)
        logger.info(f"Output video will be saved to: {output_path}")
        
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, meta.fps, (meta.width, meta.height))
        if not out.isOpened():
            logger.warning("avc1 codec failed, falling back to mp4v")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, meta.fps, (meta.width, meta.height))
        
        return out, output_path
    
    # -------------------------------------------------------------------------
    # Detection
    # -------------------------------------------------------------------------
    
    def _detect_persons(self, frame: np.ndarray) -> tuple[list, bool]:
        """
        Run pose detection and filter valid detections.
        
        Returns:
            (valid_detections, has_detections) where valid_detections is list of
            (index, box, track_id, keypoints) tuples
        """
        results = self.pose_model.track(
            frame, persist=True, conf=CONF_THRESHOLD, verbose=False, tracker="botsort.yaml"
        )
        
        if results[0].boxes.id is None:
            return [], False
        
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)
        keypoints_data = results[0].keypoints.data.cpu().numpy()
        
        MIN_BOX_SIZE = 15
        valid_detections = [
            (i, boxes[i], track_ids[i], keypoints_data[i])
            for i in range(len(boxes))
            if boxes[i][2] - boxes[i][0] >= MIN_BOX_SIZE and boxes[i][3] - boxes[i][1] >= MIN_BOX_SIZE
        ]
        
        return valid_detections, True
    
    def _detect_objects(self, frame: np.ndarray, frame_num: int) -> list:
        """
        Run object detection and filter handheld items.
        
        Returns:
            List of (box, class_id, class_name, confidence) tuples
        """
        obj_results = self.object_model.predict(frame, conf=HAND_OBJECT_CONF, verbose=False)
        detected_objects = [
            (obj.xyxy[0].cpu().numpy().astype(int), int(obj.cls[0]),
             HANDHELD_COCO_CLASSES[int(obj.cls[0])], float(obj.conf[0]))
            for obj in (obj_results[0].boxes or [])
            if int(obj.cls[0]) in HANDHELD_COCO_CLASSES
        ]
        
        should_log = detected_objects and frame_num % 50 == 0
        if should_log:
            obj_names = [obj[2] for obj in detected_objects]
            logger.debug(f"Frame {frame_num}: Detected objects: {obj_names}")
        
        return detected_objects
    
    # -------------------------------------------------------------------------
    # Frame Processing
    # -------------------------------------------------------------------------
    
    def _process_frame(
        self,
        frame: np.ndarray,
        frame_num: int,
        state_manager: PersonStateManager,
        pending_person_ids: set[str],
        stats: FrameStats,
        save_output: bool
    ) -> Optional[np.ndarray]:
        """
        Process a single frame: detect persons/objects, update states, draw annotations.
        
        Returns:
            Annotated frame if save_output is True, else None
        """
        valid_detections, has_detections = self._detect_persons(frame)
        if not has_detections:
            return frame.copy() if save_output else None
        
        stats.total_detections += len(valid_detections)
        
        current_person_ids: set[str] = set()
        for i, box, tid, kpts in valid_detections:
            if tid in self.gallery_manager.active_tracks:
                current_person_ids.add(self.gallery_manager.active_tracks[tid])
        
        detected_objects = self._detect_objects(frame, frame_num)
        stats.total_objects += len(detected_objects)
        
        annotated_frame = frame.copy() if save_output else None
        wrist_positions: list[tuple[str, str, int, int]] = []
        person_boxes: dict[str, tuple[int, int, int, int]] = {}
        person_heights: list[float] = []
        
        for i, box, tid, kpts in valid_detections:
            result = self._process_person_detection(
                frame, box, tid, kpts, frame_num,
                current_person_ids, pending_person_ids, stats,
                annotated_frame
            )
            if result is None:
                continue
            
            person_id, bbox_height, wrists = result
            person_boxes[person_id] = tuple(box)
            person_heights.append(bbox_height)
            wrist_positions.extend(wrists)
        
        max_distance = np.mean(person_heights) * 0.6 if person_heights else 150
        person_detections = find_objects_near_wrists(detected_objects, wrist_positions, max_distance)
        
        if person_detections:
            for pid, (conf, _) in person_detections.items():
                logger.debug(f"Frame {frame_num}: Person {pid[:8]}... has item nearby (conf={conf:.0%})")
        
        for person_id, box in person_boxes.items():
            bbox_height = float(box[3] - box[1])
            item_detection = person_detections.get(person_id)
            
            state = state_manager.update_person(
                person_id=person_id,
                bbox_height=bbox_height,
                item_detection=item_detection,
                frame=frame,
                frame_num=frame_num
            )
            
            if annotated_frame is not None:
                is_from_db = person_id in self.gallery_manager.from_db_ids
                draw_annotations(annotated_frame, person_id, box, is_from_db, state, item_detection)
        
        state_manager.mark_absent_persons(current_person_ids, frame_num)
        state_manager.check_missing_items(current_person_ids, frame_num)
        self.gallery_manager.register_coexistence(current_person_ids)
        
        return annotated_frame
    
    def _process_person_detection(
        self,
        frame: np.ndarray,
        box: np.ndarray,
        tid: int,
        kpts: np.ndarray,
        frame_num: int,
        current_person_ids: set[str],
        pending_person_ids: set[str],
        stats: FrameStats,
        annotated_frame: Optional[np.ndarray]
    ) -> Optional[tuple[str, float, list]]:
        """
        Process a single person detection.
        
        Returns:
            (person_id, bbox_height, wrist_positions) or None if unstable track
        """
        x1, y1, x2, y2 = box
        crop = frame[y1:y2, x1:x2]
        bbox_height = float(y2 - y1)
        
        def create_person_sync():
            new_id = str(uuid.uuid4())
            pending_person_ids.add(new_id)
            logger.info(f"  NEW PERSON created: {new_id[:8]}... (track_id={tid})")
            return new_id
        
        person_id, score, is_from_db = self.gallery_manager.get_person_id(
            tid, crop, current_person_ids, create_person_sync
        )
        
        is_unstable_track = person_id is None
        if is_unstable_track:
            if annotated_frame is not None:
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                cv2.putText(annotated_frame, "...", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
            return None
        
        is_first_appearance = person_id not in stats.persons_seen
        if is_first_appearance:
            stats.persons_seen.add(person_id)
            source = "from DB" if is_from_db else "new"
            logger.info(f"Frame {frame_num}: Person {person_id[:8]}... first appearance ({source})")
        
        current_person_ids.add(person_id)
        
        wrists = []
        left_wrist, right_wrist = kpts[9], kpts[10]
        if left_wrist[2] > KP_CONF_THRESH:
            wrists.append((person_id, 'L', int(left_wrist[0]), int(left_wrist[1])))
            if annotated_frame is not None:
                cv2.circle(annotated_frame, (int(left_wrist[0]), int(left_wrist[1])), 8, (0, 255, 0), -1)
        if right_wrist[2] > KP_CONF_THRESH:
            wrists.append((person_id, 'R', int(right_wrist[0]), int(right_wrist[1])))
            if annotated_frame is not None:
                cv2.circle(annotated_frame, (int(right_wrist[0]), int(right_wrist[1])), 8, (0, 255, 255), -1)
        
        return person_id, bbox_height, wrists
    
    # -------------------------------------------------------------------------
    # Main Processing
    # -------------------------------------------------------------------------
    
    async def process_video(
        self,
        video_path: str,
        video_id: str,
        save_output_video: bool = True
    ) -> Optional[str]:
        """
        Process a video for person re-identification.
        
        Args:
            video_path: Path to the video file
            video_id: UUID of the video in the database
            save_output_video: Whether to save annotated output video
            
        Returns:
            Path to output video if save_output_video is True, else None
        """
        file_handler = setup_video_logger(video_id)
        logger.addHandler(file_handler)
        
        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"PROCESSING VIDEO: {video_id}")
        logger.info(f"Path: {video_path}")
        logger.info(f"{'='*60}")
        
        self._ensure_initialized()
        await self._load_gallery_from_db()
        
        try:
            return await self._run_processing(video_path, video_id, save_output_video)
        except Exception as e:
            logger.error(f"Error processing video: {e}")
            raise
        finally:
            logger.removeHandler(file_handler)
            file_handler.close()
    
    async def _run_processing(
        self,
        video_path: str,
        video_id: str,
        save_output_video: bool
    ) -> Optional[str]:
        """Main video processing loop."""
        cap, meta = self._open_video(video_path)
        if cap is None:
            return None
        
        state_manager = PersonStateManager(fps=meta.fps)
        
        out, output_path = None, None
        if save_output_video:
            out, output_path = self._setup_writer(video_path, video_id, meta)
        
        pending_person_ids: set[str] = set()
        stats = FrameStats()
        
        logger.info(f"")
        logger.info(f"--- Starting frame processing ---")
        
        frame_num = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            
            frame_num += 1
            
            annotated = self._process_frame(
                frame, frame_num, state_manager,
                pending_person_ids, stats, save_output_video
            )
            
            if out and annotated is not None:
                out.write(annotated)
            elif out:
                out.write(frame)
            
            should_log_progress = frame_num % 100 == 0
            if should_log_progress:
                pct = (frame_num / meta.total_frames) * 100
                logger.info(f"Progress: {frame_num}/{meta.total_frames} frames ({pct:.0f}%) | Persons seen: {len(stats.persons_seen)}")
        
        cap.release()
        if out:
            out.release()
        
        self._log_processing_stats(frame_num, stats, pending_person_ids)
        await self._save_results(video_id, state_manager, pending_person_ids)
        self._log_anomalies(state_manager)
        
        logger.info(f"")
        logger.info(f"{'='*60}")
        logger.info(f"VIDEO PROCESSING COMPLETE: {video_id}")
        logger.info(f"Log saved to: {os.path.join(LOGS_DIR, f'{video_id}.log')}")
        logger.info(f"{'='*60}")
        
        return output_path
    
    def _log_processing_stats(
        self,
        frame_num: int,
        stats: FrameStats,
        pending_person_ids: set[str]
    ) -> None:
        """Log frame processing statistics."""
        logger.info(f"")
        logger.info(f"--- Frame processing complete ---")
        logger.info(f"Stats:")
        logger.info(f"  Total frames processed: {frame_num}")
        logger.info(f"  Total person detections: {stats.total_detections}")
        logger.info(f"  Total objects detected: {stats.total_objects}")
        logger.info(f"  Unique persons seen: {len(stats.persons_seen)}")
        logger.info(f"  New persons created: {len(pending_person_ids)}")
    
    def _log_anomalies(self, state_manager: PersonStateManager) -> None:
        """Log anomalies summary."""
        anomalies = state_manager.anomalies
        if anomalies:
            logger.info(f"")
            logger.info(f"Anomalies detected ({len(anomalies)}):")
            for a in anomalies:
                logger.info(f"  [{a.event_type}] Person {a.person_id[:8]}... at {a.timestamp:.1f}s (frame {a.frame_number})")
        else:
            logger.info(f"No anomalies detected")
    
    # -------------------------------------------------------------------------
    # Database Operations
    # -------------------------------------------------------------------------
    
    async def _save_results(
        self,
        video_id: str,
        state_manager: PersonStateManager,
        pending_person_ids: set[str]
    ) -> None:
        """Save processing results to database."""
        logger.info(f"")
        logger.info(f"--- Saving results to database ---")
        
        await self._save_persons(pending_person_ids)
        await self._save_appearances(video_id, state_manager)
        await self._save_anomalies(video_id, state_manager)
        await self._save_embeddings()
        
        logger.info(f"--- Database save complete ---")
    
    async def _save_persons(self, pending_person_ids: set[str]) -> None:
        """Insert new persons to database."""
        logger.info(f"Creating {len(pending_person_ids)} new persons...")
        created_count = 0
        for person_id in pending_person_ids:
            try:
                await self.db.create_person_by_id(person_id)
                created_count += 1
            except Exception as e:
                logger.error(f"Failed to create person {person_id}: {e}")
        logger.info(f"  Created {created_count} persons")
    
    async def _save_appearances(
        self,
        video_id: str,
        state_manager: PersonStateManager
    ) -> None:
        """Insert appearance records to database."""
        appearances = state_manager.get_appearances()
        logger.info(f"Saving {len(appearances)} appearances...")
        saved_count = 0
        for person_id, (start_ts, end_ts) in appearances.items():
            try:
                await self.db.insert_appearance(person_id, video_id, start_ts, end_ts)
                saved_count += 1
                logger.debug(f"  Appearance: {person_id[:8]}... [{start_ts:.1f}s - {end_ts:.1f}s]")
            except Exception as e:
                logger.error(f"Failed to save appearance for {person_id}: {e}")
        logger.info(f"  Saved {saved_count} appearances")
    
    async def _save_anomalies(
        self,
        video_id: str,
        state_manager: PersonStateManager
    ) -> None:
        """Insert anomaly records to database."""
        anomalies = state_manager.get_item_anomalies()
        logger.info(f"Saving {len(anomalies)} anomalies...")
        saved_count = 0
        for anomaly in anomalies:
            try:
                await self.db.insert_anomaly(
                    anomaly.person_id,
                    video_id,
                    anomaly.timestamp,
                    anomaly.event_type
                )
                saved_count += 1
            except Exception as e:
                logger.error(f"Failed to save anomaly: {e}")
        logger.info(f"  Saved {saved_count} anomalies")
    
    async def _save_embeddings(self) -> None:
        """Save new gallery embeddings to database."""
        new_embeddings = self.gallery_manager.get_new_embeddings()
        logger.info(f"Saving {len(new_embeddings)} gallery embeddings...")
        saved_count = 0
        timestamp_placeholder = 0.0
        for person_id, embedding in new_embeddings:
            try:
                await self.db.save_gallery_embedding(
                    person_id,
                    timestamp_placeholder,
                    embedding.tolist()
                )
                saved_count += 1
            except Exception as e:
                logger.error(f"Failed to save embedding for {person_id}: {e}")
        logger.info(f"  Saved {saved_count} embeddings")
        
        self.gallery_manager.clear_pending()

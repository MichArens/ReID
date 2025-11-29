"""
ReID Utilities - Helper functions for re-identification
"""
import cv2
import numpy as np
from typing import Optional

from models.reid.item_metadata import ItemMetadata
from models.reid.person_state import PersonState
from services.reid.constants import ITEM_COLOR_BINS


def get_box_center(box: np.ndarray) -> tuple[float, float]:
    """Get center point of bounding box."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def euclidean_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Calculate Euclidean distance between two points."""
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def find_objects_near_wrists(
    objects: list[tuple[np.ndarray, int, str, float]],
    wrist_positions: list[tuple[str, str, int, int]],
    max_distance: float
) -> dict[str, tuple[float, np.ndarray]]:
    """
    Find objects near wrists and return best detection per person.
    Each object is assigned to the CLOSEST wrist only.
    
    Args:
        objects: List of (box, class_id, class_name, confidence)
        wrist_positions: List of (person_id, wrist_type, x, y)
        max_distance: Maximum distance to consider object near wrist
    
    Returns:
        Dict mapping person_id -> (confidence, box)
    """
    person_detections: dict[str, tuple[float, np.ndarray]] = {}
    
    for box, cls_id, cls_name, conf in objects:
        obj_center = get_box_center(box)
        
        closest_dist = float('inf')
        closest_person_id: Optional[str] = None
        
        for person_id, wrist_type, wx, wy in wrist_positions:
            dist = euclidean_distance(obj_center, (wx, wy))
            is_closer = dist < closest_dist and dist < max_distance
            if is_closer:
                closest_dist = dist
                closest_person_id = person_id
        
        if closest_person_id is not None:
            is_higher_confidence = closest_person_id not in person_detections or conf > person_detections[closest_person_id][0]
            if is_higher_confidence:
                person_detections[closest_person_id] = (conf, box)
    
    return person_detections


def extract_item_metadata(frame: np.ndarray, box: np.ndarray, person_height: float) -> Optional[ItemMetadata]:
    """Extract metadata from an item bounding box."""
    x1, y1, x2, y2 = map(int, box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [ITEM_COLOR_BINS, ITEM_COLOR_BINS], [0, 180, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    
    item_height = y2 - y1
    item_width = x2 - x1
    
    return ItemMetadata(
        color_hist=hist,
        rel_height=item_height / person_height if person_height > 0 else 0,
        aspect_ratio=item_width / item_height if item_height > 0 else 1
    )


def draw_annotations(
    frame: np.ndarray,
    person_id: str,
    box: tuple[int, int, int, int],
    is_from_db: bool,
    state: PersonState,
    item_detection: Optional[tuple[float, np.ndarray]]
) -> None:
    """Draw bounding boxes and labels on frame."""
    x1, y1, x2, y2 = box
    id_hash = hash(person_id) % 1000
    color = ((id_hash * 50) % 255, (id_hash * 100) % 255, (id_hash * 200) % 255)
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    short_id = person_id[:8] if len(person_id) > 8 else person_id
    label = f"ID {short_id}" + (" (db)" if is_from_db else "")
    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    if state.is_holding and item_detection:
        conf, item_box = item_detection
        ox1, oy1, ox2, oy2 = map(int, item_box)
        cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 255, 0), 2)
        cv2.putText(frame, f"P{short_id}: item {conf:.0%}", (ox1, oy1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    elif state.is_holding:
        cv2.putText(frame, "[item]", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)

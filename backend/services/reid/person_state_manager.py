"""
Person State Manager - Tracks person states and detects anomalies
"""
import cv2
import numpy as np
from typing import Optional
import logging

from models.reid.item_metadata import ItemMetadata
from models.reid.person_state import PersonState, MIN_TRACK_FRAMES
from models.reid.anomaly import Anomaly, EventSeverity, DEFAULT_EVENT_CONFIG
from services.reid.utils import extract_item_metadata
from services.reid.constants import (
    START_HOLDING_CONF, MAINTAIN_HOLDING_CONF, STOP_HOLDING_FRAMES,
    LEFT_FRAME_FRAMES, SHARP_HEIGHT_DROP_THRESHOLD
)

logger = logging.getLogger(__name__)


class PersonStateManager:
    """
    Manages person states and detects anomalies during state transitions.
    Tracks holding state, person presence, and items for comparison.
    """
    
    def __init__(self, fps: float = 30.0, event_config: dict[str, EventSeverity] | None = None):
        self.states: dict[str, PersonState] = {}
        self.last_seen_items: dict[str, tuple[ItemMetadata, float]] = {}
        self.anomalies: list[Anomaly] = []
        self.event_config = event_config or DEFAULT_EVENT_CONFIG
        self.fps = fps
    
    def _add_event(self, frame_num: int, person_id: str, event_type: str) -> None:
        """Record an event/anomaly."""
        severity = self.event_config.get(event_type, EventSeverity.INFO)
        timestamp = frame_num / self.fps
        anomaly = Anomaly(
            timestamp=timestamp,
            frame_number=frame_num,
            person_id=person_id,
            event_type=event_type,
            severity=severity
        )
        self.anomalies.append(anomaly)
        
        short_id = person_id[:8] if len(person_id) > 8 else person_id
        log_msg = f"[{event_type}] Person {short_id}"
        if severity in (EventSeverity.ANOMALY, EventSeverity.WARNING):
            logger.warning(log_msg)
        else:
            logger.info(log_msg)
    
    def get_or_create_state(self, person_id: str, current_ts: float) -> PersonState:
        """Get existing state or create a new one."""
        if person_id not in self.states:
            self.states[person_id] = PersonState(
                person_id=person_id,
                first_seen_ts=current_ts,
                last_seen_ts=current_ts
            )
        return self.states[person_id]
    
    def update_person(
        self,
        person_id: str,
        bbox_height: float,
        item_detection: Optional[tuple[float, np.ndarray]],
        frame: np.ndarray,
        frame_num: int
    ) -> PersonState:
        """
        Update person state and detect anomalies.
        
        Args:
            person_id: UUID of the person
            bbox_height: Current bounding box height
            item_detection: Optional (confidence, box) if item detected near person
            frame: Current video frame (for extracting item metadata)
            frame_num: Current frame number
            
        Returns:
            Updated PersonState
        """
        current_ts = frame_num / self.fps
        state = self.get_or_create_state(person_id, current_ts)
        was_stable = state.is_stable
        
        state.is_in_frame = True
        state.out_of_frame_count = 0
        state.frames_seen += 1
        state.bbox_height = bbox_height
        state.last_seen_ts = current_ts
        
        just_became_stable = not was_stable and state.is_stable
        if just_became_stable:
            self._add_event(frame_num, person_id, 'person_entered')
        
        if not state.is_stable:
            return state
        
        self._update_item_state(state, item_detection, frame, frame_num)
        return state
    
    def _update_item_state(
        self,
        state: PersonState,
        item_detection: Optional[tuple[float, np.ndarray]],
        frame: np.ndarray,
        frame_num: int
    ) -> None:
        """Handle item holding state transitions."""
        person_id = state.person_id
        conf = item_detection[0] if item_detection else 0.0
        box = item_detection[1] if item_detection else None
        
        is_starting_to_hold = not state.is_holding and conf >= START_HOLDING_CONF and box is not None
        
        if is_starting_to_hold:
            new_item = extract_item_metadata(frame, box, state.bbox_height)
            if new_item:
                state.held_item = new_item
                state.miss_count = 0
                state.prev_height = state.bbox_height
                
                had_item_before_leaving = person_id in self.last_seen_items
                if had_item_before_leaving:
                    old_item, old_height = self.last_seen_items[person_id]
                    height_ratio = state.bbox_height / old_height if old_height > 0 else 1.0
                    is_same, _ = old_item.compare_to(new_item, height_ratio)
                    
                    if is_same:
                        self._add_event(frame_num, person_id, 'returned_with_same_item')
                    else:
                        self._add_event(frame_num, person_id, 'returned_with_different_item')
                    del self.last_seen_items[person_id]
                else:
                    self._add_event(frame_num, person_id, 'started_holding')
        
        elif state.is_holding:
            is_still_holding = conf >= MAINTAIN_HOLDING_CONF
            
            if is_still_holding:
                state.miss_count = 0
                is_clearly_visible = state.prev_height == 0 or state.bbox_height >= state.prev_height * 0.85
                if is_clearly_visible:
                    state.prev_height = state.bbox_height
            else:
                baseline = state.prev_height if state.prev_height > 0 else state.bbox_height
                height_ratio = state.bbox_height / baseline if baseline > 0 else 1.0
                is_likely_occluded = height_ratio < (1 - SHARP_HEIGHT_DROP_THRESHOLD)
                
                if not is_likely_occluded:
                    state.miss_count += 1
                    should_stop_holding = state.miss_count >= STOP_HOLDING_FRAMES
                    if should_stop_holding:
                        self._add_event(frame_num, person_id, 'stopped_holding')
                        state.held_item = None
                        state.miss_count = 0
                        state.prev_height = 0.0
    
    def mark_absent_persons(self, visible_ids: set[str], frame_num: int) -> None:
        """Mark persons not in visible_ids as potentially out of frame."""
        for person_id, state in list(self.states.items()):
            if person_id in visible_ids:
                continue
            
            state.out_of_frame_count += 1
            
            has_left_frame = state.out_of_frame_count >= LEFT_FRAME_FRAMES and state.is_in_frame
            if has_left_frame:
                state.is_in_frame = False
                
                if state.is_stable:
                    if state.is_holding and state.held_item:
                        height = state.prev_height if state.prev_height > 0 else state.bbox_height
                        self.last_seen_items[person_id] = (state.held_item, height)
                    self._add_event(frame_num, person_id, 'person_left')
                
                state.miss_count = 0
    
    def check_missing_items(self, visible_ids: set[str], frame_num: int) -> None:
        """Check if any returned person is missing their item."""
        for person_id in visible_ids:
            had_item_when_left = person_id in self.last_seen_items
            if not had_item_when_left:
                continue
            
            state = self.states.get(person_id)
            if not state or not state.is_stable:
                continue
            
            if state.is_holding:
                continue
            
            old_item, old_height = self.last_seen_items[person_id]
            height_ratio = state.bbox_height / old_height if old_height > 0 else 1.0
            is_partially_occluded = height_ratio < (1 - SHARP_HEIGHT_DROP_THRESHOLD)
            
            if is_partially_occluded:
                continue
            
            self._add_event(frame_num, person_id, 'returned_without_item')
            del self.last_seen_items[person_id]
    
    def get_item_anomalies(self) -> list[Anomaly]:
        """Get anomalies related to item state changes."""
        object_change_types = {
            'returned_without_item',
            'returned_with_different_item',
            'stopped_holding',
            'started_holding'
        }
        return [a for a in self.anomalies if a.event_type in object_change_types]
    
    def get_appearances(self) -> dict[str, tuple[float, float]]:
        """Get appearance time ranges for all tracked persons."""
        return {
            person_id: (state.first_seen_ts, state.last_seen_ts)
            for person_id, state in self.states.items()
            if state.is_stable
        }

"""
Person State - Current state of a tracked person
"""
from dataclasses import dataclass
from typing import Optional
from models.reid.item_metadata import ItemMetadata
from models.reid.constants import MIN_TRACK_FRAMES


@dataclass
class PersonState:
    """Current state of a tracked person."""
    person_id: str  # UUID string
    is_in_frame: bool = False
    held_item: Optional[ItemMetadata] = None
    frames_seen: int = 0
    bbox_height: float = 0.0
    prev_height: float = 0.0  # Baseline height for occlusion detection
    miss_count: int = 0
    out_of_frame_count: int = 0
    first_seen_ts: float = 0.0  # Timestamp when first seen in current video
    last_seen_ts: float = 0.0   # Timestamp when last seen in current video
    
    @property
    def is_stable(self) -> bool:
        """Person has been tracked long enough to be reliable."""
        return self.frames_seen >= MIN_TRACK_FRAMES
    
    @property
    def is_holding(self) -> bool:
        """Person is currently holding an item."""
        return self.held_item is not None


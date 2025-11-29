"""
Anomaly - Detected anomaly/event data structures
"""
from dataclasses import dataclass
from enum import Enum


class EventSeverity(Enum):
    """Severity level for events/anomalies."""
    INFO = "info"
    WARNING = "warning"
    ANOMALY = "anomaly"


@dataclass
class Anomaly:
    """Represents a detected anomaly/event."""
    timestamp: float
    frame_number: int
    person_id: str  # UUID string
    event_type: str
    severity: EventSeverity


# Default event severity configuration
DEFAULT_EVENT_CONFIG: dict[str, EventSeverity] = {
    'person_entered': EventSeverity.INFO,
    'person_left': EventSeverity.INFO,
    'started_holding': EventSeverity.INFO,
    'stopped_holding': EventSeverity.INFO,
    'returned_without_item': EventSeverity.ANOMALY,
    'returned_with_different_item': EventSeverity.WARNING,
    'returned_with_same_item': EventSeverity.INFO,
}


"""
ReID Constants - Configuration values for person re-identification
"""
import torch

# Import model constants (re-exported for backwards compatibility)
from models.reid.constants import (
    MIN_TRACK_FRAMES,
    ITEM_SIMILARITY_THRESHOLD,
    ITEM_SIZE_TOLERANCE,
    SHARP_HEIGHT_DROP_THRESHOLD
)

# Device configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Detection thresholds
CONF_THRESHOLD = 0.6

# Gallery and matching tuning
SIMILARITY_THRESH = 0.65
MAX_GALLERY_SIZE = 100
GALLERY_FREQ = 10

# Hand object detection thresholds
HAND_OBJECT_CONF = 0.10
START_HOLDING_CONF = 0.35
MAINTAIN_HOLDING_CONF = 0.10
STOP_HOLDING_FRAMES = 20
LEFT_FRAME_FRAMES = 30

# Item metadata tracking
ITEM_COLOR_BINS = 8

# Keypoint confidence threshold
KP_CONF_THRESH = 0.6

# COCO class IDs for handheld items
HANDHELD_COCO_CLASSES: dict[int, str] = {
    24: 'backpack',
    25: 'umbrella',
    26: 'handbag',
    28: 'suitcase',
    39: 'bottle',
    41: 'cup',
    43: 'knife',
    44: 'spoon',
    45: 'bowl',
    67: 'cell phone',
    73: 'book',
    76: 'scissors',
}


"""
Item Metadata - Metadata for handheld items used for comparison
"""
import cv2
import numpy as np
from dataclasses import dataclass

from models.reid.constants import (
    ITEM_SIMILARITY_THRESHOLD,
    ITEM_SIZE_TOLERANCE,
    SHARP_HEIGHT_DROP_THRESHOLD
)


@dataclass
class ItemMetadata:
    """Metadata for a handheld item, used for comparison."""
    color_hist: np.ndarray
    rel_height: float
    aspect_ratio: float
    
    def compare_to(self, other: 'ItemMetadata', height_ratio: float = 1.0) -> tuple[bool, dict]:
        """
        Compare this item to another, returning (is_same, details).
        
        Args:
            other: Another ItemMetadata to compare against
            height_ratio: Ratio of current person height to baseline (for occlusion detection)
            
        Returns:
            Tuple of (is_same_item, comparison_details_dict)
        """
        color_sim = cv2.compareHist(self.color_hist, other.color_hist, cv2.HISTCMP_CORREL)
        
        # If person is partially occluded, only compare color
        if height_ratio < (1 - SHARP_HEIGHT_DROP_THRESHOLD):
            is_same = color_sim >= ITEM_SIMILARITY_THRESHOLD
            reason = 'similar (color only)' if is_same else f"color only (person at {height_ratio:.0%} visibility)"
            return is_same, {'color_sim': color_sim, 'size_diff': -1, 'reason': reason}
        
        size_diff = abs(self.rel_height - other.rel_height) / self.rel_height if self.rel_height > 0 else 1.0
        is_same = color_sim >= ITEM_SIMILARITY_THRESHOLD and size_diff <= ITEM_SIZE_TOLERANCE
        
        reasons = []
        if color_sim < ITEM_SIMILARITY_THRESHOLD:
            reasons.append(f"color changed ({color_sim:.0%} < {ITEM_SIMILARITY_THRESHOLD:.0%})")
        if size_diff > ITEM_SIZE_TOLERANCE:
            reasons.append(f"size changed ({size_diff:.0%} diff > {ITEM_SIZE_TOLERANCE:.0%})")
        
        return is_same, {'color_sim': color_sim, 'size_diff': size_diff, 'reason': ', '.join(reasons) or 'similar'}


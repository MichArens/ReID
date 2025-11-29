"""
Gallery Manager - Person gallery for re-identification
"""
import cv2
import numpy as np
from collections import defaultdict
from scipy.spatial.distance import cosine
from typing import Optional
import logging

from services.reid.feature_extractor import FeatureExtractor
from services.reid.constants import (
    SIMILARITY_THRESH, MAX_GALLERY_SIZE, GALLERY_FREQ, MIN_TRACK_FRAMES
)

logger = logging.getLogger(__name__)

EXPECTED_EMBEDDING_DIM = 512


class GalleryManager:
    """Manages person gallery for re-identification."""
    
    def __init__(self, extractor: FeatureExtractor):
        self.extractor = extractor
        self.gallery: dict[str, list[np.ndarray]] = defaultdict(list)
        self.active_tracks: dict[int, str] = {}
        self.conflict_matrix: set[tuple[str, str]] = set()
        self.track_frame_counts: dict[str, int] = defaultdict(int)
        self.track_stability: dict[int, int] = {}
        self.from_db_ids: set[str] = set()
        self._pending_new_ids: set[str] = set()
    
    def load_from_db(self, embeddings_data: list[tuple[str, np.ndarray]]) -> None:
        """
        Load gallery embeddings from database.
        
        Args:
            embeddings_data: List of (person_id, embedding) tuples
        """
        valid_count = 0
        skipped_count = 0
        
        for person_id, embedding in embeddings_data:
            person_id_str = str(person_id)
            
            emb_array = embedding if isinstance(embedding, np.ndarray) else np.array(embedding)
            
            is_valid_dimension = emb_array.shape == (EXPECTED_EMBEDDING_DIM,)
            if not is_valid_dimension:
                logger.warning(f"Skipping invalid embedding for {person_id_str[:8]}... (shape={emb_array.shape}, expected=({EXPECTED_EMBEDDING_DIM},))")
                skipped_count += 1
                continue
            
            self.gallery[person_id_str].append(emb_array)
            self.from_db_ids.add(person_id_str)
            valid_count += 1
        
        logger.info(f"Loaded {valid_count} valid embeddings for {len(self.from_db_ids)} persons from database")
        if skipped_count > 0:
            logger.warning(f"Skipped {skipped_count} invalid embeddings")
    
    def register_coexistence(self, person_ids: set[str]) -> None:
        """Register that these IDs were seen together (cannot be same person)."""
        ids = sorted(person_ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.conflict_matrix.add((ids[i], ids[j]))
    
    # -------------------------------------------------------------------------
    # Track Stability
    # -------------------------------------------------------------------------
    
    def _is_track_stable(self, tracker_id: int) -> bool:
        """Check if a track has been seen enough frames to be stable."""
        self.track_stability[tracker_id] = self.track_stability.get(tracker_id, 0) + 1
        return self.track_stability[tracker_id] >= MIN_TRACK_FRAMES
    
    # -------------------------------------------------------------------------
    # Gallery Matching
    # -------------------------------------------------------------------------
    
    def _find_match(
        self,
        embedding: np.ndarray,
        visible_ids: set[str]
    ) -> tuple[Optional[str], float]:
        """
        Search gallery for best matching person.
        
        Args:
            embedding: Current person embedding
            visible_ids: IDs currently visible (to exclude)
            
        Returns:
            (best_match_id, best_score) or (None, -1.0) if no match
        """
        best_score, best_match_id = -1.0, None
        
        for person_id, saved_embs in self.gallery.items():
            is_currently_visible = person_id in visible_ids
            if is_currently_visible:
                continue
            
            scores = [1 - cosine(embedding, saved) for saved in saved_embs]
            if scores and max(scores) > best_score:
                best_score = max(scores)
                best_match_id = person_id
        
        return best_match_id, best_score
    
    def _update_gallery(self, person_id: str, crop: np.ndarray, current_emb: np.ndarray) -> None:
        """Add embeddings to gallery periodically."""
        self.track_frame_counts[person_id] += 1
        cnt = self.track_frame_counts[person_id]
        
        should_add_embeddings = cnt == MIN_TRACK_FRAMES or (cnt > MIN_TRACK_FRAMES and cnt % GALLERY_FREQ == 0)
        if should_add_embeddings:
            self.gallery[person_id].append(current_emb)
            self.gallery[person_id].append(self.extractor.get_embedding(cv2.flip(crop, 1)))
            self.gallery[person_id].append(self.extractor.get_embedding(crop, use_erasing=True))
            
            is_gallery_too_large = len(self.gallery[person_id]) > MAX_GALLERY_SIZE
            while is_gallery_too_large and len(self.gallery[person_id]) > 6:
                del self.gallery[person_id][2:5]
                is_gallery_too_large = len(self.gallery[person_id]) > MAX_GALLERY_SIZE
    
    # -------------------------------------------------------------------------
    # Main API
    # -------------------------------------------------------------------------
    
    def get_person_id(
        self,
        tracker_id: int,
        crop: np.ndarray,
        currently_visible_ids: set[str],
        create_person_callback
    ) -> tuple[Optional[str], float, bool]:
        """
        Get or assign person ID for a tracker.
        
        Args:
            tracker_id: YOLO tracker ID
            crop: Person crop image
            currently_visible_ids: Set of person IDs currently visible in frame
            create_person_callback: Function to create new person, returns UUID
            
        Returns:
            (person_id, similarity_score, is_from_db)
            person_id is None if track is not yet stable
        """
        is_already_tracked = tracker_id in self.active_tracks
        if is_already_tracked:
            person_id = self.active_tracks[tracker_id]
            current_emb = self.extractor.get_embedding(crop)
            self._update_gallery(person_id, crop, current_emb)
            return person_id, 0.0, person_id in self.from_db_ids
        
        if not self._is_track_stable(tracker_id):
            return None, 0.0, False
        
        current_emb = self.extractor.get_embedding(crop)
        best_match_id, best_score = self._find_match(current_emb, currently_visible_ids)
        
        found_match = best_score > SIMILARITY_THRESH and best_match_id is not None
        if found_match:
            final_id = best_match_id
            logger.info(f"Track {tracker_id} -> MATCHED Person {final_id[:8]} ({best_score:.0%})")
        else:
            final_id = create_person_callback()
            self._pending_new_ids.add(final_id)
            logger.info(f"Track {tracker_id} -> NEW Person {final_id[:8]}")
        
        self.active_tracks[tracker_id] = final_id
        self._update_gallery(final_id, crop, current_emb)
        return final_id, best_score, final_id in self.from_db_ids
    
    # -------------------------------------------------------------------------
    # Embedding Management
    # -------------------------------------------------------------------------
    
    def get_new_embeddings(self) -> list[tuple[str, np.ndarray]]:
        """Get embeddings for persons not from DB (need to be saved)."""
        result = []
        for person_id in self._pending_new_ids:
            for emb in self.gallery.get(person_id, []):
                result.append((person_id, emb))
        return result
    
    def clear_pending(self) -> None:
        """Clear pending new IDs after saving to DB."""
        self._pending_new_ids.clear()

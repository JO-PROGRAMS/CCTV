#!/usr/bin/env python3
"""
Simplified Person Tracking Module with Basic Facial Features.

This module provides reliable person tracking using simple facial features
for assigning persistent IDs across video frames. Optimized for stability.
"""

import logging
from typing import List, Tuple, Dict, Optional, Any, Set
import cv2
import numpy as np

logger = logging.getLogger(__name__)

class PersonTracker:
    """
    Simple but reliable person identification with persistent IDs.

    Features:
    - Basic face detection using OpenCV Haar cascades
    - Simple grayscale-based tracking for stability
    - Persistent ID assignment that survives people leaving/re-entering frames
    - Global unique person counting
    """

    def __init__(self, similarity_threshold: float = 0.3, max_age: int = 200):
        """
        Initialize the simple person tracker.

        Args:
            similarity_threshold: Similarity threshold for face matching (0.0-1.0)
            max_age: Maximum age in frames before removing inactive tracks
        """
        self.similarity_threshold = similarity_threshold
        self.max_age = max_age
        self.face_cascade = None

        # Core tracking data
        self.tracked_persons = {}  # person_id -> tracking data
        self.global_unique_persons = 0  # Total unique persons ever seen
        self.active_person_ids = set()  # Currently active person IDs
        self.frame_count = 0

        # Initialize face detector
        self._init_face_detector()

        logger.info(f"✅ Simple person tracker initialized (similarity: {similarity_threshold})")

    def _init_face_detector(self):
        """Initialize OpenCV face detector."""
        try:
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            if cv2.os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                if not self.face_cascade.empty():
                    logger.info("✅ Face detector loaded")
                else:
                    self.face_cascade = None
                    logger.warning("⚠️  Face cascade file is empty")
            else:
                self.face_cascade = None
                logger.warning("⚠️  Face cascade file not found")
        except Exception as e:
            self.face_cascade = None
            logger.warning(f"Face detector init failed: {e}")

    def _detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in the image.

        Args:
            image: Input image as numpy array

        Returns:
            List of face bounding boxes: [(x, y, w, h), ...]
        """
        if self.face_cascade is None:
            return []

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )

            return [(x, y, w, h) for (x, y, w, h) in faces]

        except Exception as e:
            logger.debug(f"Face detection failed: {e}")
            return []

    def _extract_simple_embedding(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Extract a simple but reliable face embedding.

        Args:
            image: Full image (BGR format)
            face_bbox: Face bounding box (x, y, w, h)

        Returns:
            Simple embedding vector
        """
        try:
            x, y, w, h = face_bbox

            # Extract face region
            padding = int(min(w, h) * 0.05)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)

            face_region = image[y1:y2, x1:x2]

            if face_region.size == 0:
                return None

            # Convert to grayscale
            if len(face_region.shape) == 3:
                gray_face = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            else:
                gray_face = face_region

            # Resize to small fixed size for consistency
            resized_face = cv2.resize(gray_face, (32, 32), interpolation=cv2.INTER_LINEAR)

            # Simple embedding: just the pixel values
            embedding = resized_face.flatten().astype(np.float32)

            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            return embedding

        except Exception as e:
            logger.debug(f"Simple embedding extraction failed: {e}")
            return None

    def _cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        try:
            return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        except:
            return 0.0

    def _find_matching_person(self, embedding: np.ndarray) -> Optional[int]:
        """
        Find the best matching person ID for the given embedding.

        Args:
            embedding: Face embedding to match

        Returns:
            Person ID if match found, None otherwise
        """
        best_match_id = None
        best_similarity = 0.0

        for person_id, person_data in self.tracked_persons.items():
            stored_embedding = person_data.get('embedding')
            if stored_embedding is None:
                continue

            similarity = self._cosine_similarity(embedding, stored_embedding)

            if similarity >= self.similarity_threshold and similarity > best_similarity:
                best_similarity = similarity
                best_match_id = person_id

        return best_match_id

    def _cleanup_old_tracks(self, current_frame: int):
        """Clean up old tracks."""
        to_remove = []
        for person_id, person_data in self.tracked_persons.items():
            age = current_frame - person_data['last_seen']
            if age > self.max_age:
                to_remove.append(person_id)
                self.active_person_ids.discard(person_id)

        for person_id in to_remove:
            del self.tracked_persons[person_id]

    def assign_person_ids(self, frame: np.ndarray, person_detections: List[Tuple[int, int, int, int, float]]) -> Dict[int, Dict[str, Any]]:
        """
        Assign persistent person IDs using simple face tracking.

        Args:
            frame: Current video frame
            person_detections: List of person bounding boxes: [(x1, y1, x2, y2, conf), ...]

        Returns:
            Dictionary mapping detection index to person data with persistent IDs
        """
        self.frame_count += 1

        # Clean up old tracks
        self._cleanup_old_tracks(self.frame_count)

        # Detect faces
        face_bboxes = self._detect_faces(frame)

        # Reset active IDs
        self.active_person_ids.clear()

        # Simple assignment: match faces to person detections by proximity
        person_assignments = {}

        for i, (x1, y1, x2, y2, conf) in enumerate(person_detections):
            person_bbox = (x1, y1, x2, y2)
            person_center_x = (x1 + x2) // 2
            person_center_y = (y1 + y2) // 2

            # Find closest face
            best_face_bbox = None
            best_distance = float('inf')

            for face_bbox in face_bboxes:
                fx, fy, fw, fh = face_bbox
                face_center_x = fx + fw // 2
                face_center_y = fy + fh // 2

                distance = ((face_center_x - person_center_x) ** 2 +
                           (face_center_y - person_center_y) ** 2) ** 0.5

                # Face should be within person bounding box area
                max_allowed_distance = min(x2 - x1, y2 - y1) * 0.5

                if distance < max_allowed_distance and distance < best_distance:
                    best_distance = distance
                    best_face_bbox = face_bbox

            # Try to find existing person
            person_id = None

            if best_face_bbox is not None:
                embedding = self._extract_simple_embedding(frame, best_face_bbox)
                if embedding is not None:
                    person_id = self._find_matching_person(embedding)

            # Create new person if no match
            if person_id is None:
                self.global_unique_persons += 1
                person_id = self.global_unique_persons
                logger.info(f"🆕 New person detected: person{person_id}")

            # Update tracking data
            if person_id not in self.tracked_persons:
                self.tracked_persons[person_id] = {
                    'embedding': self._extract_simple_embedding(frame, best_face_bbox) if best_face_bbox else None,
                    'bbox': person_bbox,
                    'last_seen': self.frame_count,
                    'first_seen': self.frame_count,
                    'gender': None,
                    'gender_confidence': 0.0,
                    'detection_count': 0
                }

            person_record = self.tracked_persons[person_id]
            person_record['last_seen'] = self.frame_count
            person_record['bbox'] = best_face_bbox or person_bbox
            person_record['detection_count'] += 1

            self.active_person_ids.add(person_id)

            person_assignments[i] = {
                'id': f'person{person_id}',
                'bbox': person_bbox,
                'confidence': conf,
                'face_bbox': best_face_bbox,
                'person_id_num': person_id
            }

        logger.debug(f"👥 Assigned IDs to {len(person_assignments)} detections (total unique: {self.global_unique_persons})")
        return person_assignments

    def get_tracked_persons_info(self) -> Dict[str, Any]:
        """Get information about tracked persons."""
        return {
            'total_active': len(self.active_person_ids),
            'total_unique_ever': self.global_unique_persons,
            'active_person_ids': list(self.active_person_ids),
            'all_person_ids': list(self.tracked_persons.keys()),
            'frame_count': self.frame_count
        }

    def update_person_gender(self, person_id_num: int, gender: str, confidence: float):
        """Update gender information for a person."""
        if person_id_num in self.tracked_persons:
            self.tracked_persons[person_id_num]['gender'] = gender
            self.tracked_persons[person_id_num]['gender_confidence'] = confidence

    def get_person_gender(self, person_id_num: int) -> Tuple[str, float]:
        """Get gender information for a person."""
        if person_id_num in self.tracked_persons:
            person_data = self.tracked_persons[person_id_num]
            return person_data['gender'], person_data['gender_confidence']
        return 'unknown', 0.0



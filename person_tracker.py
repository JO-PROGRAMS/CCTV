#!/usr/bin/env python3
"""
Person Tracking Module with Robust Facial Features.

This module provides reliable person tracking using enhanced facial features
for assigning persistent IDs across video frames, optimized for stability.
"""

import logging
from typing import List, Tuple, Dict, Optional, Any, Set
import cv2
import numpy as np

logger = logging.getLogger(__name__)

class PersonTracker:
    """
    Robust person identification with persistent IDs using facial features.

    Features:
    - Face detection using OpenCV Haar cascades
    - Enhanced embedding extraction with multiple visual features
    - Persistent ID assignment that survives people leaving/re-entering frames
    - Global unique person counting
    - Memory-efficient storage with automatic cleanup
    """

    def __init__(self, face_cascade_path: str = None, similarity_threshold: float = 0.4, max_age: int = 300):
        """
        Initialize the person tracker.

        Args:
            face_cascade_path: Path to Haar cascade file (uses OpenCV default if None)
            similarity_threshold: Cosine similarity threshold for face matching (0.0-1.0)
            max_age: Maximum age in frames before removing inactive tracks (default: 300 = ~10s at 30fps)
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
        self._init_face_detector(face_cascade_path)

        logger.info(f"✅ Person tracker initialized (similarity: {similarity_threshold}, max_age: {max_age})")

    def _init_face_detector(self, cascade_path: str = None):
        """Initialize OpenCV face detector."""
        try:
            if cascade_path is None:
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

            if cv2.os.path.exists(cascade_path):
                self.face_cascade = cv2.CascadeClassifier(cascade_path)
                if self.face_cascade.empty():
                    logger.warning("⚠️  Face cascade file exists but is empty")
                    self.face_cascade = None
                else:
                    logger.info("✅ Face detector loaded")
            else:
                logger.warning("⚠️  Face cascade file not found")
        except Exception as e:
            logger.warning(f"Face detector init failed: {e}")
            self.face_cascade = None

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
                minSize=(30, 30),
                maxSize=(300, 300)
            )

            return [(x, y, w, h) for (x, y, w, h) in faces]

        except Exception as e:
            logger.debug(f"Face detection failed: {e}")
            return []

    def _extract_face_embedding(self, image: np.ndarray, face_bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Extract robust facial embedding using multiple visual features.

        Combines histogram-equalized grayscale with gradient features for reliable matching.

        Args:
            image: Full image (BGR format)
            face_bbox: Face bounding box (x, y, w, h)

        Returns:
            96-dimensional embedding vector
        """
        try:
            x, y, w, h = face_bbox

            # Extract face region with moderate padding
            padding = int(min(w, h) * 0.1)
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

            # Resize to consistent size
            resized_face = cv2.resize(gray_face, (64, 64), interpolation=cv2.INTER_LINEAR)

            # Histogram equalization for lighting consistency
            eq_face = cv2.equalizeHist(resized_face.astype(np.uint8))

            # Extract multiple feature types for robustness
            features = []

            # 1. Equalized pixel features (64x64 = 4096 features)
            features.extend(eq_face.flatten())

            # 2. Gradient features (simple edge detection)
            sobelx = cv2.Sobel(eq_face, cv2.CV_32F, 1, 0, ksize=3)
            sobely = cv2.Sobel(eq_face, cv2.CV_32F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
            grad_small = cv2.resize(gradient_magnitude.astype(np.uint8), (32, 32))
            features.extend(grad_small.flatten())  # 32x32 = 1024 features

            # Total: 4096 + 1024 = 5120 features

            # Convert to numpy array and normalize
            embedding = np.array(features, dtype=np.float32)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm  # L2 normalization

            return embedding

        except Exception as e:
            logger.debug(f"Embedding extraction failed: {e}")
            return None

    def _cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings."""
        try:
            return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        except:
            return 0.0

    def _find_matching_person(self, embedding: np.ndarray) -> Tuple[Optional[int], float]:
        """
        Find the best matching person ID for the given embedding.

        Args:
            embedding: Face embedding to match

        Returns:
            Tuple of (person_id, similarity_score) - person_id is None if no match
        """
        best_match_id = None
        best_similarity = 0.0

        for person_id, person_data in self.tracked_persons.items():
            stored_embedding = person_data['embedding']

            # Skip if no stored embedding
            if stored_embedding is None:
                continue

            similarity = self._cosine_similarity(embedding, stored_embedding)

            # Only consider matches above threshold
            if similarity >= self.similarity_threshold and similarity > best_similarity:
                best_similarity = similarity
                best_match_id = person_id

        return best_match_id, best_similarity

    def _cleanup_old_tracks(self, current_frame: int):
        """
        Clean up tracks that haven't been seen for too long.
        Conservative approach to maintain persistent IDs.
        """
        to_remove = []
        for person_id, person_data in self.tracked_persons.items():
            age = current_frame - person_data['last_seen']
            if age > self.max_age:
                to_remove.append(person_id)
                self.active_person_ids.discard(person_id)
                logger.debug(f"🗑️  Removed inactive track: person{person_id} (age: {age} frames)")

        for person_id in to_remove:
            del self.tracked_persons[person_id]

    def assign_person_ids(self, frame: np.ndarray, person_detections: List[Tuple[int, int, int, int, float]]) -> Dict[int, Dict[str, Any]]:
        """
        Assign persistent person IDs using facial features and maintain global unique count.

        Robust approach that handles face detection failures and maintains ID consistency.

        Args:
            frame: Current video frame
            person_detections: List of person bounding boxes: [(x1, y1, x2, y2, conf), ...]

        Returns:
            Dictionary mapping detection index to person data with persistent IDs
        """
        self.frame_count += 1

        # Clean up old tracks
        self._cleanup_old_tracks(self.frame_count)

        # Detect faces in the frame
        face_bboxes = self._detect_faces(frame)

        # Reset active IDs for this frame
        self.active_person_ids.clear()

        # Create mapping of faces to nearest person detections
        face_assignments = {}  # face_idx -> person_detection_idx

        for face_idx, face_bbox in enumerate(face_bboxes):
            fx, fy, fw, fh = face_bbox
            face_center_x = fx + fw // 2
            face_center_y = fy + fh // 2

            # Find closest person detection
            best_person_idx = None
            best_distance = float('inf')

            for person_idx, (x1, y1, x2, y2, conf) in enumerate(person_detections):
                person_center_x = (x1 + x2) // 2
                person_center_y = (y1 + y2) // 2

                distance = ((face_center_x - person_center_x) ** 2 +
                           (face_center_y - person_center_y) ** 2) ** 0.5

                # Face should be within reasonable distance of person center
                max_distance = min(x2 - x1, y2 - y1) * 0.6

                if distance < max_distance and distance < best_distance:
                    best_distance = distance
                    best_person_idx = person_idx

            if best_person_idx is not None:
                face_assignments[face_idx] = best_person_idx

        # Assign IDs based on face matches and proximity tracking
        person_assignments = {}

        for i, (x1, y1, x2, y2, conf) in enumerate(person_detections):
            person_bbox = (x1, y1, x2, y2)

            # Find face assigned to this person
            assigned_face_bbox = None
            for face_idx, person_idx in face_assignments.items():
                if person_idx == i:
                    assigned_face_bbox = face_bboxes[face_idx]
                    break

            person_id = None
            embedding = None

            if assigned_face_bbox is not None:
                # Extract embedding from assigned face
                embedding = self._extract_face_embedding(frame, assigned_face_bbox)

                if embedding is not None:
                    matching_id, similarity = self._find_matching_person(embedding)

                    if matching_id is not None:
                        person_id = matching_id
                        logger.debug(f"Matched existing person{person_id} (similarity: {similarity:.2f})")
                    else:
                        # Check proximity to recently seen persons (spatial fallback)
                        person_center_x = (x1 + x2) // 2
                        person_center_y = (y1 + y2) // 2

                        for pid, data in self.tracked_persons.items():
                            if self.frame_count - data['last_seen'] <= 3:  # Very recent
                                last_bbox = data['bbox']
                                if len(last_bbox) == 4:
                                    last_center_x = (last_bbox[0] + last_bbox[2]) // 2
                                    last_center_y = (last_bbox[1] + last_bbox[3]) // 2

                                    distance = ((last_center_x - person_center_x) ** 2 +
                                               (last_center_y - person_center_y) ** 2) ** 0.5

                                    if distance < 80:  # Very close
                                        person_id = pid
                                        logger.debug(f"Reassigned person{person_id} by proximity")
                                        break

            # Create new person if no match found
            if person_id is None:
                self.global_unique_persons += 1
                person_id = self.global_unique_persons

                logger.info(f"🆕 New person detected: person{person_id}")

            # Update or create person record
            if person_id not in self.tracked_persons:
                self.tracked_persons[person_id] = {
                    'embedding': embedding,
                    'bbox': person_bbox,
                    'last_seen': self.frame_count,
                    'first_seen': self.frame_count,
                    'gender': None,
                    'gender_confidence': 0.0,
                    'detection_count': 0
                }

            # Update existing record
            person_record = self.tracked_persons[person_id]
            person_record['last_seen'] = self.frame_count
            person_record['bbox'] = assigned_face_bbox or person_bbox
            person_record['detection_count'] += 1

            # Update embedding if we have a new one
            if embedding is not None:
                person_record['embedding'] = embedding

            # Mark as active
            self.active_person_ids.add(person_id)

            person_assignments[i] = {
                'id': f'person{person_id}',
                'bbox': person_bbox,
                'confidence': conf,
                'face_bbox': assigned_face_bbox,
                'person_id_num': person_id
            }

        logger.debug(f"👥 Assigned IDs to {len(person_assignments)} detections (active: {len(self.active_person_ids)}, total unique: {self.global_unique_persons})")
        return person_assignments

    def get_tracked_persons_info(self) -> Dict[str, Any]:
        """Get comprehensive information about tracked persons."""
        return {
            'total_active': len(self.active_person_ids),
            'total_unique_ever': self.global_unique_persons,
            'active_person_ids': list(self.active_person_ids),
            'all_person_ids': list(self.tracked_persons.keys()),
            'frame_count': self.frame_count
        }

    def update_person_gender(self, person_id_num: int, gender: str, confidence: float):
        """
        Update the gender information for a tracked person.

        Args:
            person_id_num: Numeric person ID (not the string "person1")
            gender: Gender prediction ('male', 'female', 'unknown')
            confidence: Confidence score
        """
        if person_id_num in self.tracked_persons:
            self.tracked_persons[person_id_num]['gender'] = gender
            self.tracked_persons[person_id_num]['gender_confidence'] = confidence
            logger.debug(f"Updated person{person_id_num} gender: {gender} ({confidence:.2f})")

    def get_person_gender(self, person_id_num: int) -> Tuple[str, float]:
        """
        Get the stored gender information for a person.

        Args:
            person_id_num: Numeric person ID

        Returns:
            Tuple of (gender, confidence)
        """
        if person_id_num in self.tracked_persons:
            person_data = self.tracked_persons[person_id_num]
            return person_data['gender'], person_data['gender_confidence']
        return 'unknown', 0.0
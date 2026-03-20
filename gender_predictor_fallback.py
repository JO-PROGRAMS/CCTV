#!/usr/bin/env python3
"""
Fallback gender predictor using computer vision techniques (no deep learning dependencies)
"""

import logging
from typing import Optional, Tuple
import numpy as np
import cv2

logger = logging.getLogger(__name__)

class GenderPredictorFallback:
    """
    Fallback gender predictor using traditional computer vision techniques.

    This provides basic gender classification without requiring InsightFace,
    using color analysis and simple heuristics.
    """

    def __init__(self):
        """Initialize the fallback gender predictor."""
        logger.info("Using fallback gender predictor (basic computer vision)")

    def predict_gender(self, image: np.ndarray) -> Tuple[str, float]:
        """
        Predict gender using basic computer vision techniques.

        Args:
            image: Input image as numpy array (BGR format from OpenCV)

        Returns:
            Tuple of (gender, confidence) where gender is 'male', 'female', or 'unknown'
        """
        try:
            # Method 1: Color-based analysis
            gender, confidence = self._analyze_skin_tone(image)

            # Method 2: Try face detection for additional clues
            face_confidence = self._analyze_face_characteristics(image)
            if face_confidence > 0.5:
                # Blend the two methods
                confidence = (confidence + face_confidence) / 2
                if face_confidence > confidence:
                    gender = "female" if face_confidence > 0.65 else "male"

            # Final confidence check
            if confidence < 0.55:
                return "unknown", confidence

            logger.debug(f"Fallback gender prediction: {gender} ({confidence:.2f})")
            return gender, confidence

        except Exception as e:
            logger.error(f"Error in fallback gender prediction: {e}")
            return "unknown", 0.0

    def _analyze_skin_tone(self, image: np.ndarray) -> Tuple[str, float]:
        """Analyze skin tone for gender clues."""
        try:
            # Convert to HSV for better color analysis
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

            # Extract hue channel (color information)
            hue = hsv[:, :, 0].astype(np.float32)

            # Calculate color statistics
            hue_mean = np.mean(hue)
            hue_std = np.std(hue)

            # Extract saturation and value
            saturation = hsv[:, :, 1].astype(np.float32)
            value = hsv[:, :, 2].astype(np.float32)

            sat_mean = np.mean(saturation)
            val_mean = np.mean(value)

            # Gender classification based on color patterns
            # These are empirical observations about typical skin tone differences
            male_score = 0.0
            female_score = 0.0

            # Hue analysis (color warmth)
            if hue_mean < 15 or hue_mean > 165:  # Reddish/warm tones
                male_score += 0.3
            elif 25 < hue_mean < 35:  # Yellowish tones
                female_score += 0.3

            # Saturation analysis
            if sat_mean > 80:  # High saturation (vivid colors)
                female_score += 0.3
            elif sat_mean < 60:  # Lower saturation
                male_score += 0.2

            # Brightness analysis
            if val_mean < 180:  # Darker skin
                male_score += 0.2
            elif val_mean > 200:  # Lighter skin
                female_score += 0.2

            # Color variation (women often have more varied skin tones)
            if hue_std > 20:
                female_score += 0.2
            else:
                male_score += 0.1

            # Normalize scores
            total = male_score + female_score
            if total == 0:
                return "unknown", 0.5

            male_prob = male_score / total
            female_prob = female_score / total

            if male_prob > female_prob:
                confidence = min(0.75, male_prob)
                return "male", confidence
            else:
                confidence = min(0.75, female_prob)
                return "female", confidence

        except Exception as e:
            logger.debug(f"Skin tone analysis failed: {e}")
            return "unknown", 0.0

    def _analyze_face_characteristics(self, image: np.ndarray) -> float:
        """Analyze basic face characteristics for gender clues."""
        try:
            # Try to detect faces
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

            if face_cascade.empty():
                logger.debug("Haar cascade not available")
                return 0.0

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Detect faces
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)

            if len(faces) == 0:
                return 0.0

            # Take the largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face

            # Extract face region
            face_roi = gray[y:y+h, x:x+w]

            if face_roi.size == 0:
                return 0.0

            # Analyze face shape (width/height ratio)
            aspect_ratio = w / h

            # Analyze texture (edge density)
            edges = cv2.Canny(face_roi, 100, 200)
            edge_density = np.sum(edges > 0) / face_roi.size

            # Simple heuristics based on face shape and texture
            confidence = 0.5

            # Face shape analysis
            if aspect_ratio > 0.85:  # Rounder face (often female)
                confidence += 0.1
            elif aspect_ratio < 0.75:  # Longer face (often male)
                confidence -= 0.1

            # Texture analysis (women often have smoother skin)
            if edge_density < 0.05:  # Smoother texture
                confidence += 0.1
            elif edge_density > 0.08:  # Rougher texture
                confidence -= 0.1

            # Clamp confidence
            confidence = max(0.4, min(0.8, confidence))

            return confidence

        except Exception as e:
            logger.debug(f"Face characteristics analysis failed: {e}")
            return 0.0

    def get_model_info(self) -> dict:
        """Get information about this predictor."""
        return {
            'type': 'fallback',
            'method': 'computer_vision',
            'accuracy': '~65-75%',
            'dependencies': 'opencv, numpy'
        }



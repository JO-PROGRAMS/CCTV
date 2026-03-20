#!/usr/bin/env python3
"""
Person Detection Module using YOLOv8.

This module provides efficient person detection using Ultralytics YOLOv8.
Optimized for real-time processing with configurable confidence thresholds.
"""

import logging
from typing import List, Tuple, Optional
import cv2
import numpy as np

logger = logging.getLogger(__name__)

class PersonDetector:
    """
    YOLOv8-based person detector for real-time processing.

    Features:
    - Lightweight YOLOv8n model for fast inference
    - Configurable confidence thresholds
    - Memory-efficient processing
    - Bounding box filtering for person class only
    """

    def __init__(self, model_path: str = 'yolov8n.pt', conf_threshold: float = 0.5, device: str = 'auto'):
        """
        Initialize the person detector.

        Args:
            model_path: Path to YOLOv8 model (will download if not exists)
            conf_threshold: Detection confidence threshold (0.0-1.0)
            device: Computing device ('auto', 'cpu', 'cuda')
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = device
        self.model = None

        # Initialize YOLO model
        self._load_model()

        logger.info(f"✅ Person detector initialized with YOLOv8 (conf: {conf_threshold})")

    def _load_model(self):
        """Load YOLOv8 model."""
        try:
            from ultralytics import YOLO

            # Load model (will download if not exists)
            self.model = YOLO(self.model_path)

            # Set device
            if self.device == 'auto':
                # YOLO handles device selection automatically
                pass
            else:
                # Set specific device if requested
                pass

            logger.info(f"🎯 YOLOv8 model loaded: {self.model_path}")

        except ImportError:
            logger.error("❌ Ultralytics YOLO not installed. Install with: pip install ultralytics")
            self.model = None
        except Exception as e:
            logger.error(f"❌ Failed to load YOLO model: {e}")
            self.model = None

    def detect_persons(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect persons in the given frame.

        Args:
            frame: Input frame as numpy array (BGR format)

        Returns:
            List of tuples: (x1, y1, x2, y2, confidence) for each detected person
        """
        if self.model is None:
            logger.warning("⚠️  Model not loaded, returning empty detections")
            return []

        try:
            # Run inference
            results = self.model(frame, conf=self.conf_threshold, classes=[0])  # class 0 = person

            detections = []

            # Extract person detections
            if len(results) > 0:
                result = results[0]

                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes

                    for box in boxes:
                        # Extract coordinates and confidence
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        conf = float(box.conf[0].cpu().numpy())

                        if conf >= self.conf_threshold:
                            detections.append((x1, y1, x2, y2, conf))

            # Sort by confidence (highest first)
            detections.sort(key=lambda x: x[4], reverse=True)

            logger.debug(f"👥 Detected {len(detections)} persons")
            return detections

        except Exception as e:
            logger.error(f"❌ Detection failed: {e}")
            return []

    def get_model_info(self) -> dict:
        """Get information about the detector."""
        return {
            'model_type': 'YOLOv8',
            'model_path': self.model_path,
            'confidence_threshold': self.conf_threshold,
            'device': self.device,
            'target_class': 'person (class 0)'
        }
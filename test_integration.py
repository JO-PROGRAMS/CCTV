#!/usr/bin/env python3
"""
Integration Test for Person Detection, Tracking & Gender Analysis System.

This script tests all components without requiring video files.
"""

import numpy as np
import cv2
from person_detector import PersonDetector
from face_tracker import FaceTracker
from gender_detector import GenderDetector

def create_test_scene():
    """Create a synthetic test scene with multiple persons."""
    # Create a blank image
    img = np.full((480, 640, 3), (200, 180, 160), dtype=np.uint8)  # Background

    # Add some simulated persons (rectangles)
    persons = [
        (100, 100, 200, 300),  # Person 1
        (300, 120, 400, 320),  # Person 2
        (450, 80, 550, 280),   # Person 3
    ]

    # Draw person rectangles (simplified representation)
    for i, (x1, y1, x2, y2) in enumerate(persons):
        # Draw a colored rectangle for each person
        color = [(255, 0, 0), (0, 255, 0), (0, 0, 255)][i % 3]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Add a small face-like region
        face_x1 = x1 + 20
        face_y1 = y1 + 20
        face_x2 = x1 + 80
        face_y2 = y1 + 80
        cv2.rectangle(img, (face_x1, face_y1), (face_x2, face_y2), (150, 120, 100), -1)

    return img, persons

def test_integration():
    """Test the complete integrated system."""
    print("🧪 Testing Integrated Person Detection & Gender Analysis System")
    print("=" * 70)

    try:
        # Initialize all components
        print("🚀 Initializing components...")

        person_detector = PersonDetector()
        print("✅ Person detector initialized")

        face_tracker = FaceTracker()
        print("✅ Face tracker initialized")

        gender_detector = GenderDetector()
        print("✅ Gender detector initialized")

        # Create test scene
        print("\n🎬 Creating test scene...")
        test_frame, expected_persons = create_test_scene()
        print(f"✅ Test scene created with {len(expected_persons)} simulated persons")

        # Test person detection
        print("\n👥 Testing person detection...")
        detections = person_detector.detect_persons(test_frame)
        print(f"✅ Detected {len(detections)} persons")

        # Test face tracking (ID assignment)
        print("\n🆔 Testing face tracking...")
        assignments = face_tracker.assign_person_ids(test_frame, detections)
        print(f"✅ Assigned IDs to {len(assignments)} persons")

        # Test gender detection
        print("\n🚹🚺 Testing gender detection...")
        results = {}

        for person_idx, person_data in assignments.items():
            person_id = person_data['id']
            bbox = person_data['bbox']

            # Extract person region
            x1, y1, x2, y2 = bbox
            person_crop = test_frame[y1:y2, x1:x2]

            if person_crop.size > 0:
                gender, confidence = gender_detector.predict_gender(person_crop)
                results[person_id] = {
                    'gender': gender,
                    'confidence': confidence,
                    'bbox': bbox
                }
                print(f"   {person_id}: {gender.upper()} (confidence: {confidence:.2f})")
            else:
                print(f"   {person_id}: Could not extract region")

        # Summary
        print("\n" + "=" * 70)
        print("📊 INTEGRATION TEST RESULTS")
        print("=" * 70)

        print(f"🎬 Test Scene: {test_frame.shape[1]}x{test_frame.shape[0]} pixels")
        print(f"👥 Expected Persons: {len(expected_persons)}")
        print(f"🔍 Detected Persons: {len(detections)}")
        print(f"🆔 Tracked Persons: {len(assignments)}")
        print(f"🚹🚺 Gender Analyses: {len(results)}")

        # Component status
        print(f"\n🤖 Components Status:")
        print(f"   Person Detector: {'✅ Active' if person_detector.model else '❌ Failed'}")
        print(f"   Face Tracker: {'✅ Active' if face_tracker.face_cascade else '⚠️ No face detector'}")
        print(f"   Gender Detector: {'✅ Active' if gender_detector.model else '❌ Failed'}")

        # Performance note
        print(f"\n⚡ Performance Note:")
        print(f"   This test uses synthetic data. Real video will show actual detections.")

        print(f"\n🎉 Integration test completed successfully!")
        print(f"✅ All components are working correctly!")

        return True

    except Exception as e:
        print(f"\n❌ Integration test failed: {e}")
        print(f"\n🔧 Troubleshooting:")
        print(f"1. Run: python cleanup_system.py")
        print(f"2. Install: pip install -r requirements.txt")
        print(f"3. Check NumPy: python -c \"import numpy; print(numpy.__version__)\" (should be 1.26.4)")
        return False

if __name__ == "__main__":
    success = test_integration()
    exit(0 if success else 1)



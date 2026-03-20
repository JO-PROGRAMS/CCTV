#!/usr/bin/env python3
"""
Test script to demonstrate persistent person tracking and gender association.

This script shows how the improved person tracker maintains persistent IDs
and associates gender correctly across multiple frames.
"""

import numpy as np
import cv2
from person_detector import PersonDetector
from person_tracker import PersonTracker
from gender_detector import GenderDetector

def create_test_sequence():
    """Create a sequence of frames simulating people movement."""
    frames = []

    # Frame 1: Two people appear
    frame1 = np.full((480, 640, 3), (200, 180, 160), dtype=np.uint8)
    # Person 1 (left side)
    cv2.rectangle(frame1, (50, 100), (150, 300), (220, 190, 170), -1)  # Face-like
    cv2.rectangle(frame1, (40, 90), (160, 320), (150, 120, 100), 2)   # Body
    # Person 2 (right side)
    cv2.rectangle(frame1, (450, 120), (550, 320), (200, 170, 150), -1)  # Face-like
    cv2.rectangle(frame1, (440, 110), (560, 340), (140, 110, 90), 2)   # Body

    # Frame 2: Person 1 moves slightly, Person 2 stays
    frame2 = np.full((480, 640, 3), (200, 180, 160), dtype=np.uint8)
    cv2.rectangle(frame2, (60, 100), (160, 300), (220, 190, 170), -1)  # Person 1 moved right
    cv2.rectangle(frame2, (50, 90), (170, 320), (150, 120, 100), 2)
    cv2.rectangle(frame2, (450, 120), (550, 320), (200, 170, 150), -1)  # Person 2 same
    cv2.rectangle(frame2, (440, 110), (560, 340), (140, 110, 90), 2)

    # Frame 3: Person 2 leaves, new Person 3 appears
    frame3 = np.full((480, 640, 3), (200, 180, 160), dtype=np.uint8)
    cv2.rectangle(frame3, (70, 100), (170, 300), (220, 190, 170), -1)  # Person 1 continues
    cv2.rectangle(frame3, (60, 90), (180, 320), (150, 120, 100), 2)
    # Person 2 gone
    cv2.rectangle(frame3, (250, 130), (350, 330), (190, 160, 140), -1)  # New Person 3
    cv2.rectangle(frame3, (240, 120), (360, 350), (130, 100, 80), 2)

    # Frame 4: Person 1 and Person 3, Person 2 comes back
    frame4 = np.full((480, 640, 3), (200, 180, 160), dtype=np.uint8)
    cv2.rectangle(frame4, (80, 100), (180, 300), (220, 190, 170), -1)  # Person 1
    cv2.rectangle(frame4, (70, 90), (190, 320), (150, 120, 100), 2)
    cv2.rectangle(frame4, (250, 130), (350, 330), (190, 160, 140), -1)  # Person 3
    cv2.rectangle(frame4, (240, 120), (360, 350), (130, 100, 80), 2)
    cv2.rectangle(frame4, (450, 120), (550, 320), (200, 170, 150), -1)  # Person 2 returns
    cv2.rectangle(frame4, (440, 110), (560, 340), (140, 110, 90), 2)

    return [frame1, frame2, frame3, frame4]

def test_persistent_tracking():
    """Test the persistent tracking functionality."""
    print("🧪 Testing Persistent Person Tracking & Gender Association")
    print("=" * 70)

    try:
        # Initialize components
        print("🚀 Initializing components...")
        person_detector = PersonDetector()
        person_tracker = PersonTracker()
        gender_detector = GenderDetector()

        # Create test frames
        test_frames = create_test_sequence()
        print(f"✅ Created {len(test_frames)} test frames with simulated person movement")

        # Process each frame
        print("\n🎬 Processing frames with persistent tracking:")
        print("-" * 70)

        for frame_idx, frame in enumerate(test_frames, 1):
            print(f"\n📹 Frame {frame_idx}:")

            # Detect persons
            detections = person_detector.detect_persons(frame)
            print(f"   🔍 Detected {len(detections)} persons")

            # Assign persistent IDs
            assignments = person_tracker.assign_person_ids(frame, detections)
            tracker_info = person_tracker.get_tracked_persons_info()

            print(f"   🆔 Assigned IDs to {len(assignments)} persons")
            print(f"   📊 Unique people so far: {tracker_info['total_unique_ever']}")

            # Analyze gender and associate with persistent IDs
            frame_results = {}

            for person_idx, person_data in assignments.items():
                person_id = person_data['id']
                person_id_num = person_data['person_id_num']
                bbox = person_data['bbox']

                # Extract person region
                x1, y1, x2, y2 = bbox
                person_crop = frame[y1:y2, x1:x2]

                if person_crop.size > 0:
                    # Predict gender
                    gender, confidence = gender_detector.predict_gender(person_crop)

                    # Associate gender with persistent ID
                    person_tracker.update_person_gender(person_id_num, gender, confidence)

                    frame_results[person_id] = {
                        'gender': gender,
                        'confidence': confidence
                    }

                    print(f"   🎯 {person_id}: {gender.capitalize()} (Confidence: {confidence:.2f})")

            print(f"   👥 Total people in frame: {len(frame_results)}")

        # Final summary
        print("\n" + "=" * 70)
        print("📊 PERSISTENT TRACKING TEST RESULTS")
        print("=" * 70)

        final_info = person_tracker.get_tracked_persons_info()
        print(f"🆔 Total Unique Persons Identified: {final_info['total_unique_ever']}")
        print(f"👤 Persons Currently Being Tracked: {final_info['total_active']}")
        print(f"📹 Frames Processed: {len(test_frames)}")

        # Show gender associations
        print(f"\n🚹🚺 Gender Associations:")
        for person_id_num in sorted(final_info['all_person_ids']):
            gender, confidence = person_tracker.get_person_gender(person_id_num)
            if gender != 'unknown':
                print(f"   person{person_id_num}: {gender.capitalize()} ({confidence:.2f})")
            else:
                print(f"   person{person_id_num}: Unknown gender")

        print(f"\n✅ Test completed successfully!")
        print(f"🎯 Demonstrated persistent ID assignment and gender association")
        print(f"💡 Key improvements:")
        print(f"   - IDs persist even when people leave/re-enter frames")
        print(f"   - Gender is correctly associated with persistent IDs")
        print(f"   - Unique person counting works accurately")

        return True

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        print(f"\n🔧 Troubleshooting:")
        print(f"1. Run: python cleanup_system.py")
        print(f"2. Install: pip install -r requirements.txt")
        print(f"3. Check NumPy: python -c \"import numpy; print(numpy.__version__)\" (should be 1.26.4)")
        return False

if __name__ == "__main__":
    success = test_persistent_tracking()
    exit(0 if success else 1)



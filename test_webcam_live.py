#!/usr/bin/env python3
"""
Live Webcam Test for Person Detection, Tracking & Gender Analysis System.

This script provides real-time testing using your webcam to verify that
persistent person tracking and gender detection are working correctly.
"""

import cv2
import time
import logging
from person_detector import PersonDetector
from person_tracker import PersonTracker
from gender_detector import GenderDetector

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def test_webcam_live():
    """Run live webcam test for person detection and tracking."""
    print("📹 Live Webcam Test - Person Detection & Gender Analysis")
    print("=" * 60)
    print("This will test the complete system using your webcam.")
    print("Press 'q' to quit, 'c' to clear tracking history.")
    print("Watch the console for persistent ID assignment and gender detection.")
    print("=" * 60)

    try:
        # Initialize components
        print("🚀 Initializing system components...")
        person_detector = PersonDetector()
        person_tracker = PersonTracker()
        gender_detector = GenderDetector()

        print("✅ All components initialized successfully!")
        print("📹 Opening webcam...")

        # Open webcam
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("❌ Cannot open webcam. Please check your camera connection.")
            return False

        print("✅ Webcam opened successfully!")
        print("🎯 Starting live detection and tracking...")
        print("Monitor the console output for person IDs and gender predictions.")
        print("-" * 60)

        frame_count = 0
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame from webcam")
                break

            frame_count += 1

            # Skip frames for performance (process every 3rd frame)
            if frame_count % 3 != 0:
                continue

            # Detect persons
            person_detections = person_detector.detect_persons(frame)

            # Assign persistent IDs
            person_assignments = person_tracker.assign_person_ids(frame, person_detections)

            # Get tracking info
            tracker_info = person_tracker.get_tracked_persons_info()

            # Display frame info
            if person_assignments:
                print(f"\n📹 Frame {frame_count}:")
                print(f"   👥 Detected: {len(person_assignments)} persons")
                print(f"   🆔 Unique so far: {tracker_info['total_unique_ever']}")

                # Analyze gender for each person
                for person_data in person_assignments.values():
                    person_id = person_data['id']
                    person_id_num = person_data['person_id_num']
                    bbox = person_data['bbox']

                    # Extract person region
                    x1, y1, x2, y2 = bbox
                    person_crop = frame[y1:y2, x1:x2]

                    if person_crop.size > 0:
                        # Predict gender
                        gender, confidence = gender_detector.predict_gender(person_crop)

                        # Update gender in tracker
                        person_tracker.update_person_gender(person_id_num, gender, confidence)

                        print(f"   🎯 {person_id}: {gender.capitalize()} (Confidence: {confidence:.2f})")

                        # Draw on frame
                        color = (0, 255, 0) if gender == 'male' else (255, 0, 255) if gender == 'female' else (128, 128, 128)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        label = f"{person_id}: {gender.upper()}"
                        cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                print(f"   📊 Currently active: {len(tracker_info['active_person_ids'])} persons")
            else:
                # Only show "no persons" occasionally to avoid spam
                if frame_count % 30 == 0:
                    print(f"📹 Frame {frame_count}: No persons detected")

            # Display the frame
            cv2.imshow('Person Detection & Gender Analysis - Press Q to quit, C to clear', frame)

            # Handle key presses
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\n⏹️  Stopping webcam test...")
                break
            elif key == ord('c'):
                print("\n🧹 Clearing tracking history...")
                # Reset tracker
                person_tracker = PersonTracker()
                print("✅ Tracking history cleared. Start fresh!")

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

        # Final statistics
        duration = time.time() - start_time
        tracker_info = person_tracker.get_tracked_persons_info()

        print("\n" + "=" * 60)
        print("📊 WEBCAM TEST FINAL REPORT")
        print("=" * 60)
        print(f"⏱️  Test Duration: {duration:.1f} seconds")
        print(f"🎬 Frames Processed: {frame_count // 3}")  # We processed every 3rd frame
        print(f"🆔 Total Unique Persons Detected: {tracker_info['total_unique_ever']}")
        print(f"👤 Persons Active at End: {len(tracker_info['active_person_ids'])}")

        # Gender statistics
        male_count = 0
        female_count = 0
        unknown_count = 0

        for person_id in tracker_info['all_person_ids']:
            gender, _ = person_tracker.get_person_gender(person_id)
            if gender == 'male':
                male_count += 1
            elif gender == 'female':
                female_count += 1
            else:
                unknown_count += 1

        if male_count + female_count > 0:
            print(f"🚹 Males Identified: {male_count}")
            print(f"🚺 Females Identified: {female_count}")
            if unknown_count > 0:
                print(f"❓ Unknown Gender: {unknown_count}")

        print(f"⚡ Average FPS: {frame_count / duration:.1f}")
        print("=" * 60)
        print("✅ Webcam test completed successfully!")
        print("💡 Tip: Try moving in/out of frame to test persistent tracking!")

        return True

    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
        cv2.destroyAllWindows()
        return True
    except Exception as e:
        print(f"\n❌ Webcam test failed: {e}")
        cv2.destroyAllWindows()
        return False

if __name__ == "__main__":
    success = test_webcam_live()
    exit(0 if success else 1)



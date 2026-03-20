#!/usr/bin/env python3
"""
Integrated Person Detection, Tracking, and Gender Classification System.

This program provides a complete pipeline for:
1. Detecting multiple people in video frames using YOLOv8
2. Assigning persistent IDs using facial features/embeddings
3. Classifying gender for each detected person using MobileNetV2

Optimized for Python 3.9 and NumPy 1.26.4 compatibility.
"""

import argparse
import logging
import signal
import sys
import time
import psutil
from datetime import datetime
from typing import Optional, Dict, Any
from collections import defaultdict

import cv2
import numpy as np
from person_detector import PersonDetector
from person_tracker_simple import PersonTracker
from gender_detector import GenderDetector

# Configure logging with timestamps
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Global variables for cleanup
detector = None
person_tracker = None
gender_detector = None
cap = None
is_running = False

# Statistics tracking
stats = {
    'frames_processed': 0,
    'persons_detected_total': 0,
    'unique_persons_tracked': 0,
    'gender_predictions': {'male': 0, 'female': 0, 'unknown': 0},
    'errors': 0,
    'start_time': None,
    'memory_peak': 0,
    'frames_skipped': 0
}

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    logger.info("🛑 Received shutdown signal, cleaning up...")
    cleanup()
    sys.exit(0)

def cleanup():
    """Clean up resources and generate final report."""
    global cap, is_running
    is_running = False

    if cap and hasattr(cap, 'isOpened') and cap.isOpened():
        cap.release()
        logger.info("📹 Video capture released")

    cv2.destroyAllWindows()

    # Generate final report
    generate_final_report()

def generate_final_report():
    """Generate comprehensive final summary report."""
    if stats['frames_processed'] == 0:
        logger.info("📊 No frames were processed")
        return

    duration = time.time() - stats['start_time'] if stats['start_time'] else 0

    logger.info("\n" + "="*80)
    logger.info("📊 FINAL PERSON TRACKING & GENDER DETECTION REPORT")
    logger.info("="*80)

    # Person detection stats with enhanced formatting
    logger.info("📊 DETECTION SUMMARY:")
    logger.info(f"   👥 Total Person Detections: {stats['persons_detected_total']}")
    logger.info(f"   🆔 Total Unique Persons Identified: {stats['unique_persons_tracked']}")
    logger.info(f"   👤 Persons Active at End: {tracker_info['total_active'] if 'tracker_info' in locals() else 0}")

    # Gender statistics with percentages
    logger.info("📊 GENDER ANALYSIS:")
    total_genders = sum(stats['gender_predictions'].values())
    if total_genders > 0:
        male_pct = stats['gender_predictions']['male'] / total_genders * 100
        female_pct = stats['gender_predictions']['female'] / total_genders * 100
        unknown_pct = stats['gender_predictions']['unknown'] / total_genders * 100

        logger.info(f"   🚹 Males Identified: {stats['gender_predictions']['male']} ({male_pct:.1f}%)")
        logger.info(f"   🚺 Females Identified: {stats['gender_predictions']['female']} ({female_pct:.1f}%)")
        if stats['gender_predictions']['unknown'] > 0:
            logger.info(f"   ❓ Unknown Gender: {stats['gender_predictions']['unknown']} ({unknown_pct:.1f}%)")
    else:
        logger.info("   ❓ No gender predictions made")

    # Performance metrics
    logger.info("⚡ PERFORMANCE METRICS:")
    if duration > 0:
        fps_processed = stats['frames_processed'] / duration
        logger.info(f"   🏃 Processing Rate: {fps_processed:.1f} FPS")

    success_rate = (stats['frames_processed'] - stats['errors']) / stats['frames_processed'] * 100 if stats['frames_processed'] > 0 else 0
    logger.info(f"   ✅ Success Rate: {success_rate:.1f}%")

    # System resources
    logger.info("💻 SYSTEM RESOURCES:")
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    logger.info(f"   💾 Peak Memory Usage: {stats['memory_peak']:.1f} MB")
    logger.info(f"   💾 Final Memory Usage: {memory_mb:.1f} MB")

    # Processing summary
    logger.info("🎬 PROCESSING SUMMARY:")
    logger.info(f"   ⏱️  Total Duration: {duration:.2f} seconds")
    logger.info(f"   🎬 Frames Processed: {stats['frames_processed']}")
    logger.info(f"   ⏭️  Frames Skipped: {stats['frames_skipped']}")
    logger.info(f"   ❌ Errors Encountered: {stats['errors']}")

    # Model information
    if detector and gender_detector:
        logger.info("🤖 MODEL INFORMATION:")
        logger.info(f"   👁️  Person Detection: {detector.get_model_info()['model_type']}")
        logger.info(f"   🚹🚺 Gender Analysis: {gender_detector.get_model_info()['model_type']}")
        logger.info(f"   🎯 Face Detection: {'Enabled' if gender_detector.get_model_info()['face_detection'] else 'Disabled'}")

    logger.info("="*80)

def update_memory_stats():
    """Update memory usage statistics."""
    try:
        process = psutil.Process()
        memory_mb = process.memory_info().rss / 1024 / 1024
        stats['memory_peak'] = max(stats['memory_peak'], memory_mb)
    except Exception as e:
        logger.debug(f"Memory monitoring failed: {e}")

def process_video_stream(input_source: str, skip_frames: int = 3, display: bool = False):
    """
    Process video stream with integrated person detection, tracking, and gender classification.

    Args:
        input_source: Path to video file or RTSP URL
        skip_frames: Process every Nth frame for performance
        display: Whether to display video with overlays
    """
    global cap, is_running, detector, face_tracker, gender_detector

    try:
        logger.info(f"🎥 Opening video source: {input_source}")

        # Open video source
        cap = cv2.VideoCapture(input_source)
        if not cap.isOpened():
            logger.error(f"❌ Cannot open video source: {input_source}")
            logger.info("💡 Tips:")
            logger.info("   - Check if the file exists and is readable")
            logger.info("   - For RTSP streams, verify the URL is accessible")
            logger.info("   - Try: python main.py --input /path/to/your/video.mp4")
            return False

        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        logger.info(f"📊 Video Info: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")
        logger.info(f"⚡ Processing every {skip_frames} frames for optimal performance")

        frame_count = 0
        processed_count = 0
        stats['start_time'] = time.time()
        last_timestamp_log = time.time()

        logger.info("▶️  Starting integrated person detection and gender analysis...")
        logger.info("   Press Ctrl+C to stop processing")
        logger.info("-" * 60)

        while is_running:
            ret, frame = cap.read()
            if not ret:
                if total_frames > 0 and frame_count >= total_frames:
                    logger.info("🏁 End of video reached")
                else:
                    logger.warning("⚠️  Failed to read frame")
                    stats['errors'] += 1
                break

            frame_count += 1

            # Skip frames for performance optimization
            if frame_count % skip_frames != 0:
                stats['frames_skipped'] += 1
                continue

            processed_count += 1
            stats['frames_processed'] = processed_count

            # Log video timestamp every second
            current_time = time.time()
            if current_time - last_timestamp_log >= 1.0:
                # Calculate current video timestamp from frame count and FPS
                video_timestamp_seconds = frame_count / fps
                minutes = int(video_timestamp_seconds // 60)
                seconds = video_timestamp_seconds % 60
                logger.info(f"⏰ Video Time: {minutes:02d}:{seconds:05.2f} | Frame: {frame_count} | Processed: {processed_count}")
                last_timestamp_log = current_time

            # Update memory stats
            update_memory_stats()

            try:
                # Step 1: Detect persons in the frame
                person_detections = detector.detect_persons(frame)
                stats['persons_detected_total'] += len(person_detections)

                # Step 2: Assign persistent IDs using face tracking
                person_assignments = person_tracker.assign_person_ids(frame, person_detections)

                # Get current tracking info for unique count
                tracker_info = person_tracker.get_tracked_persons_info()

                # Step 3: Analyze gender for each person and associate with persistent IDs
                frame_results = {}

                for person_idx, person_data in person_assignments.items():
                    person_id = person_data['id']
                    person_id_num = person_data['person_id_num']
                    bbox = person_data['bbox']

                    # Extract person region
                    x1, y1, x2, y2 = bbox
                    person_crop = frame[y1:y2, x1:x2]

                    if person_crop.size > 0:
                        # Check if we already have gender for this person
                        stored_gender, stored_confidence = person_tracker.get_person_gender(person_id_num)

                        if stored_gender and stored_gender != 'unknown':
                            # Use stored gender to maintain consistency
                            gender, confidence = stored_gender, stored_confidence
                            logger.debug(f"Using stored gender for {person_id}: {gender}")
                        else:
                            # Predict gender for new person
                            gender, confidence = gender_detector.predict_gender(person_crop)

                            # Update gender in tracker (persistent association)
                            person_tracker.update_person_gender(person_id_num, gender, confidence)

                        stats['gender_predictions'][gender] += 1

                        frame_results[person_id] = {
                            'gender': gender,
                            'confidence': confidence,
                            'bbox': bbox,
                            'person_id_num': person_id_num
                        }

                        # Draw on frame if display is enabled
                        if display:
                            # Draw bounding box
                            color = (0, 255, 0) if gender == 'male' else (255, 0, 255) if gender == 'female' else (128, 128, 128)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                            # Draw label with persistent ID
                            label = f"{person_id}: {gender.upper()} ({confidence:.2f})"
                            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Calculate video timestamp for this frame
                video_timestamp_seconds = frame_count / fps
                minutes = int(video_timestamp_seconds // 60)
                seconds = video_timestamp_seconds % 60

                # Log frame results with enhanced formatting and timestamp
                logger.info(f"🎬 Frame {processed_count:4d} | Time: {minutes:02d}:{seconds:05.2f}:")

                if frame_results:
                    for person_id, result in frame_results.items():
                        gender_icon = "🚹" if result['gender'] == 'male' else "🚺" if result['gender'] == 'female' else "❓"
                        logger.info(f"   {gender_icon} {person_id:<8s}: {result['gender'].capitalize():<7s} (Confidence: {result['confidence']:.2f})")

                logger.info(f"👥 Total people detected in this frame: {len(frame_results)}")
                logger.info(f"🆔 Unique people identified so far: {tracker_info['total_unique_ever']}")
                logger.info(f"📊 Currently active persons: {len(tracker_info['active_person_ids'])}")
                logger.info("")  # Empty line for readability

                # Log any skipped frames or errors
                if frame_count % skip_frames != 0:
                    logger.debug(f"Frame {frame_count}: Skipped (processing every {skip_frames} frames)")

                # Display frame if requested
                if display:
                    cv2.imshow('Person Detection & Gender Analysis', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                # Progress updates
                if processed_count % 50 == 0:
                    elapsed = time.time() - stats['start_time']
                    logger.info(f"📈 Progress: {processed_count} frames processed in {elapsed:.1f}s")

            except Exception as e:
                stats['errors'] += 1
                logger.error(f"❌ Error processing frame {processed_count}: {e}")

        # Update final tracked persons count
        tracker_info = person_tracker.get_tracked_persons_info()
        stats['unique_persons_tracked'] = tracker_info['total_unique_ever']

        return True

    except Exception as e:
        logger.error(f"❌ Video processing failed: {e}")
        return False

def main():
    """Main function for the integrated person detection and gender analysis system."""
    global detector, person_tracker, gender_detector, is_running

    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    parser = argparse.ArgumentParser(
        description='Integrated Person Detection, Tracking & Gender Analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --input video.mp4
  python main.py --input rtsp://192.168.1.100:554/stream --skip-frames 2
  python main.py --input video.mp4 --display --log-level DEBUG

Performance Tuning:
  --skip-frames 1: Every frame (most accurate, slower)
  --skip-frames 3: Every 3rd frame (balanced, recommended)
  --skip-frames 5: Every 5th frame (fastest, less accurate)

Cleanup Instructions:
  If you encounter NumPy compatibility issues, delete:
  - Any numpy directories in ~/.local/lib/python*/site-packages/
  - Run: pip install "numpy==1.26.4"
        """
    )

    parser.add_argument(
        '--input',
        required=True,
        help='Input video file path or RTSP URL'
    )

    parser.add_argument(
        '--skip-frames',
        type=int,
        default=3,
        help='Process every Nth frame (default: 3, higher = faster)'
    )

    parser.add_argument(
        '--display',
        action='store_true',
        help='Display video with person detection overlays'
    )

    parser.add_argument(
        '--log-level',
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging verbosity level'
    )

    args = parser.parse_args()

    # Set log level
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Validate parameters
    if args.skip_frames < 1:
        logger.error("❌ --skip-frames must be >= 1")
        return 1

    try:
        # Initialize all components
        logger.info("🚀 Initializing Integrated Person Detection & Gender Analysis System...")

        # Person detector (YOLOv8)
        detector = PersonDetector(conf_threshold=0.5)

        # Person tracker for persistent IDs
        person_tracker = PersonTracker()

        # Gender detector (MobileNetV2)
        gender_detector = GenderDetector()

        is_running = True

        # Display system information with clear formatting
        logger.info("✅ System initialized successfully!")
        logger.info("")
        logger.info("🤖 SYSTEM COMPONENTS:")
        logger.info(f"   👁️  Person Detection: {detector.get_model_info()['model_path']} (YOLOv8)")
        logger.info(f"   🆔 Person Tracking: Active (similarity threshold: 0.3)")
        logger.info(f"   🚹🚺 Gender Analysis: {gender_detector.get_model_info()['model_type']} (MobileNetV2)")
        logger.info(f"   🎯 Face Detection: {'Enabled' if gender_detector.get_model_info()['face_detection'] else 'Disabled'}")
        logger.info("")
        logger.info("⚙️  CONFIGURATION:")
        logger.info(f"   ⏭️  Frame Processing: Every {args.skip_frames} frames")
        logger.info(f"   📺 Visual Display: {'Enabled' if args.display else 'Disabled'}")
        logger.info(f"   📝 Log Level: {args.log_level}")
        logger.info("")
        logger.info("🎬 Ready for video processing! Press Ctrl+C to stop.")
        logger.info("=" * 80)

        # Process video stream
        success = process_video_stream(args.input, args.skip_frames, args.display)

        if success:
            logger.info("✅ Processing completed successfully")
        else:
            logger.error("❌ Processing failed")
            return 1

    except KeyboardInterrupt:
        logger.info("⏹️  Processing interrupted by user")
    except Exception as e:
        logger.error(f"💥 Unexpected error: {e}")
        return 1
    finally:
        cleanup()

    return 0

if __name__ == '__main__':
    sys.exit(main())
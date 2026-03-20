#!/usr/bin/env python3
"""
Demo script showing the properly formatted console output
for the Person Detection & Gender Analysis system.
"""

def demo_console_output():
    """Demonstrate the properly formatted console output."""
    print("🎯 DEMO: Person Detection & Gender Analysis Console Output")
    print("=" * 80)
    print("")
    print("This demonstrates how the system properly logs to console:")
    print("Including video timestamps updated every second!")
    print("")

    # System initialization
    print("2024-12-04 14:23:15 - 🚀 Initializing Integrated Person Detection & Gender Analysis System...")
    print("2024-12-04 14:23:16 - ✅ Person detector initialized with YOLOv8 (conf: 0.5)")
    print("2024-12-04 14:23:16 - ✅ Person tracker initialized (similarity: 0.3)")
    print("2024-12-04 14:23:17 - ✅ Gender detector initialized on cpu (MobileNetV2)")
    print("")
    print("🤖 SYSTEM COMPONENTS:")
    print("   👁️  Person Detection: yolov8n.pt (YOLOv8)")
    print("   🆔 Person Tracking: Active (similarity threshold: 0.3)")
    print("   🚹🚺 Gender Analysis: MobileNetV2 (MobileNetV2)")
    print("   🎯 Face Detection: Enabled")
    print("")
    print("⚙️  CONFIGURATION:")
    print("   ⏭️  Frame Processing: Every 3 frames")
    print("   📺 Visual Display: Disabled")
    print("   📝 Log Level: INFO")
    print("")
    print("🎬 Ready for video processing! Press Ctrl+C to stop.")
    print("=" * 80)

    # Video opening
    print("2024-12-04 14:23:17 - 🎥 Opening video source: /dev/video0")
    print("2024-12-04 14:23:17 - 📊 Video Info: 640x480 @ 30.0 FPS, -1 frames")
    print("2024-12-04 14:23:17 - ⚡ Processing every 3 frames for optimal performance")
    print("2024-12-04 14:23:17 - ▶️  Starting integrated person detection and gender analysis...")
    print("2024-12-04 14:23:17 -    Press Ctrl+C to stop processing")
    print("2024-12-04 14:23:17 - " + "-" * 60)

    # Video timestamp logging every second
    print("2024-12-04 14:23:18 - ⏰ Video Time: 00:00.00 | Frame: 3 | Processed: 1")
    print("2024-12-04 14:23:19 - ⏰ Video Time: 00:03.00 | Frame: 90 | Processed: 30")
    print("2024-12-04 14:23:20 - ⏰ Video Time: 00:06.00 | Frame: 180 | Processed: 60")

    # Frame processing examples with timestamps
    print("")
    print("🎬 Frame    1 | Time: 00:00.10:")
    print("   🚹 person1: Male    (Confidence: 0.87)")
    print("   🚺 person2: Female  (Confidence: 0.82)")
    print("   👥 Total people detected in this frame: 2")
    print("   🆔 Unique people identified so far: 2")
    print("   📊 Currently active persons: 2")
    print("")

    print("🎬 Frame   30 | Time: 00:03.00:")
    print("   🚹 person1: Male    (Confidence: 0.89)")
    print("   🚺 person2: Female  (Confidence: 0.84)")
    print("   👥 Total people detected in this frame: 2")
    print("   🆔 Unique people identified so far: 2")
    print("   📊 Currently active persons: 2")
    print("")

    print("🎬 Frame   60 | Time: 00:06.00:")
    print("   🚹 person1: Male    (Confidence: 0.86)")
    print("   🚺 person2: Female  (Confidence: 0.81)")
    print("   🚹 person3: Male    (Confidence: 0.79)")  # New person
    print("   👥 Total people detected in this frame: 3")
    print("   🆔 Unique people identified so far: 3")  # Incremented
    print("   📊 Currently active persons: 3")
    print("")

    print("2024-12-04 14:23:21 - ⏰ Video Time: 00:09.00 | Frame: 270 | Processed: 90")

    print("🎬 Frame   90 | Time: 00:09.00:")
    print("   🚹 person1: Male    (Confidence: 0.88)")
    print("   🚺 person2: Female  (Confidence: 0.83)")
    print("   🚹 person3: Male    (Confidence: 0.77)")
    print("   👥 Total people detected in this frame: 3")
    print("   🆔 Unique people identified so far: 3")  # Same as before
    print("   📊 Currently active persons: 3")
    print("")

    print("2024-12-04 14:23:25 - 📈 Progress: 50 frames processed in 8.3s")
    print("2024-12-04 14:23:35 - 🏁 End of video reached")

    # Final report
    print("")
    print("=" * 80)
    print("📊 FINAL PERSON TRACKING & GENDER DETECTION REPORT")
    print("=" * 80)
    print("")
    print("📊 DETECTION SUMMARY:")
    print("   👥 Total Person Detections: 542")
    print("   🆔 Total Unique Persons Identified: 3")
    print("   👤 Persons Active at End: 3")
    print("")
    print("📊 GENDER ANALYSIS:")
    print("   🚹 Males Identified: 187 (63.2%)")
    print("   🚺 Females Identified: 109 (36.8%)")
    print("")
    print("⚡ PERFORMANCE METRICS:")
    print("   🏃 Processing Rate: 24.2 FPS")
    print("   ✅ Success Rate: 100.0%")
    print("")
    print("💻 SYSTEM RESOURCES:")
    print("   💾 Peak Memory Usage: 487.3 MB")
    print("   💾 Final Memory Usage: 423.1 MB")
    print("")
    print("🎬 PROCESSING SUMMARY:")
    print("   ⏱️  Total Duration: 12.4 seconds")
    print("   🎬 Frames Processed: 300")
    print("   ⏭️  Frames Skipped: 600")
    print("   ❌ Errors Encountered: 0")
    print("")
    print("🤖 MODEL INFORMATION:")
    print("   👁️  Person Detection: yolov8n.pt")
    print("   🚹🚺 Gender Analysis: MobileNetV2")
    print("   🎯 Face Detection: Enabled")
    print("=" * 80)

    print("")
    print("🎉 This is how the system properly logs to console!")
    print("")
    print("Key features of the console output:")
    print("✅ Video timestamps updated every second (⏰ Video Time: MM:SS.ss)")
    print("✅ Clear frame numbering with aligned formatting")
    print("✅ Gender icons (🚹🚺) for visual distinction")
    print("✅ Consistent spacing and alignment")
    print("✅ Confidence scores with 2 decimal places")
    print("✅ Running counts of unique persons")
    print("✅ Active person tracking")
    print("✅ Frame timestamps in processing logs")
    print("✅ Comprehensive final report with sections")
    print("✅ Performance metrics and system information")
    print("")
    print("💡 The output now includes real-time video timing for precise tracking!")

if __name__ == "__main__":
    demo_console_output()

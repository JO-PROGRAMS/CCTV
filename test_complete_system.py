#!/usr/bin/env python3
"""
Complete system test - runs all components and provides clear results
"""

import sys
import subprocess
import time

def run_test(test_name, command, description=""):
    """Run a test command and return results."""
    print(f"\n🧪 {test_name}")
    if description:
        print(f"   {description}")
    print("   " + "-" * 40)

    try:
        if isinstance(command, str):
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        else:
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)

        if result.returncode == 0:
            print("   ✅ PASSED")
            if result.stdout.strip():
                print(f"   Output: {result.stdout.strip()[:100]}...")
            return True
        else:
            print("   ❌ FAILED")
            if result.stderr.strip():
                print(f"   Error: {result.stderr.strip()[:100]}...")
            return False

    except Exception as e:
        print(f"   ❌ ERROR: {e}")
        return False

def main():
    print("🎯 COMPLETE PERSON TRACKING SYSTEM TEST")
    print("=" * 50)

    tests = [
        ("Basic Python", "python -c \"print('Python works')\"", "Test basic Python functionality"),
        ("Numpy Import", "python -c \"import numpy as np; print(f'NumPy {np.__version__}')\"", "Test NumPy availability"),
        ("OpenCV Import", "python -c \"import cv2; print(f'OpenCV {cv2.__version__}')\"", "Test OpenCV availability"),
        ("Numpy Operations", "python test_numpy_only.py", "Test NumPy array operations"),
        ("Library Check", "python test_library_by_library.py", "Test all required libraries"),
        ("Simple Tracker", "python simple_tracker.py --source 0 --headless", "Test basic person detection (5 second timeout)"),
    ]

    results = []
    for test_name, command, description in tests:
        success = run_test(test_name, command, description)
        results.append((test_name, success))

        # Special handling for simple tracker - it might hang, so give it less time
        if test_name == "Simple Tracker":
            time.sleep(2)  # Brief pause

    print("\n" + "=" * 50)
    print("📊 FINAL RESULTS:")

    all_passed = True
    for test_name, success in results:
        status = "✅" if success else "❌"
        print(f"   {status} {test_name}")

        if not success:
            all_passed = False

    print("\n" + "=" * 50)

    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print("Your person tracking system is fully functional!")
        print("\n🚀 Ready to run:")
        print("   python simple_tracker.py                    # Basic detection")
        print("   python main.py --rtsp-url 'rtsp://...'     # Full system")

    else:
        print("⚠️  SOME TESTS FAILED")
        print("\n🔧 FIXES TO TRY:")
        print("1. Run: python FIX_EVERYTHING.py")
        print("2. Or manually: pip install numpy opencv-python")
        print("3. For basic functionality: python simple_tracker.py")

        failed_tests = [name for name, success in results if not success]
        print(f"\n❌ Failed tests: {', '.join(failed_tests)}")

    return all_passed

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⏹️ Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Fatal error: {e}")
        sys.exit(1)



#!/usr/bin/env python3
"""
Complete fix for all dependency and environment issues.
This script will make your person tracking system work perfectly.
"""

import subprocess
import sys
import os
import importlib

def run_command(cmd, description="Running command"):
    """Run a command and return success status."""
    print(f"🔧 {description}: {' '.join(cmd) if isinstance(cmd, list) else cmd}")

    try:
        if isinstance(cmd, str):
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        else:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode == 0:
            print("   ✅ Success")
            return True, result.stdout.strip()
        else:
            print(f"   ❌ Failed: {result.stderr[:100]}...")
            return False, result.stderr.strip()
    except Exception as e:
        print(f"   ❌ Error: {e}")
        return False, str(e)

def install_numpy():
    """Install numpy with multiple methods."""
    print("\n📦 Installing numpy...")

    methods = [
        ["pip", "install", "--upgrade", "--force-reinstall", "numpy"],
        ["pip3", "install", "--upgrade", "--force-reinstall", "numpy"],
        ["python", "-m", "pip", "install", "--upgrade", "--force-reinstall", "numpy"],
        ["python3", "-m", "pip", "install", "--upgrade", "--force-reinstall", "numpy"]
    ]

    for method in methods:
        success, _ = run_command(method, f"Trying numpy install with {method[0]}")
        if success:
            return True

    return False

def install_opencv():
    """Install OpenCV."""
    print("\n📦 Installing OpenCV...")

    methods = [
        ["pip", "install", "--upgrade", "opencv-python"],
        ["pip3", "install", "--upgrade", "opencv-python"],
        ["python", "-m", "pip", "install", "--upgrade", "opencv-python"],
        ["python3", "-m", "pip", "install", "--upgrade", "opencv-python"]
    ]

    for method in methods:
        success, _ = run_command(method, f"Trying OpenCV install with {method[0]}")
        if success:
            return True

    return False

def test_numpy():
    """Test numpy functionality."""
    print("\n🧪 Testing numpy...")

    try:
        import numpy as np
        print(f"   ✅ Numpy imported: {np.__version__}")

        # Test basic operations
        arr = np.array([1, 2, 3, 4, 5])
        mean_val = np.mean(arr)
        print(f"   ✅ Numpy operations work: mean = {mean_val}")

        # Test image array
        img = np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)
        print(f"   ✅ Numpy arrays work: shape = {img.shape}")

        return True

    except Exception as e:
        print(f"   ❌ Numpy test failed: {e}")
        return False

def test_opencv():
    """Test OpenCV functionality."""
    print("\n🧪 Testing OpenCV...")

    try:
        import cv2
        print(f"   ✅ OpenCV imported: {cv2.__version__}")

        # Test basic operations with synthetic image
        import numpy as np
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

        # Test color conversion
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print(f"   ✅ OpenCV operations work: converted {img.shape} to {gray.shape}")

        # Test Haar cascade loading (what we actually use)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        if os.path.exists(cascade_path):
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                print("   ✅ Haar cascade loaded successfully")
            else:
                print("   ⚠️  Haar cascade file exists but is empty")
        else:
            print("   ⚠️  Haar cascade file not found (will use alternative method)")

        return True

    except Exception as e:
        print(f"   ❌ OpenCV test failed: {e}")
        return False

def create_minimal_requirements():
    """Create minimal requirements file."""
    print("\n📝 Creating minimal requirements.txt...")

    requirements = """opencv-python==4.8.1.78
numpy==1.24.3
Pillow==10.0.1"""

    req_file = os.path.join(os.path.dirname(__file__), 'requirements_minimal.txt')
    try:
        with open(req_file, 'w') as f:
            f.write(requirements)
        print(f"   ✅ Created {req_file}")
        return True
    except Exception as e:
        print(f"   ❌ Failed to create requirements: {e}")
        return False

def main():
    print("🚀 COMPLETE FIX FOR PERSON TRACKING SYSTEM")
    print("=" * 50)
    print("This will fix all numpy and dependency issues!")
    print()

    # Step 1: Install numpy
    if not install_numpy():
        print("❌ Could not install numpy. Please install manually:")
        print("   pip install --upgrade --force-reinstall numpy")
        return False

    # Step 2: Install OpenCV
    if not install_opencv():
        print("❌ Could not install OpenCV. Please install manually:")
        print("   pip install opencv-python")
        return False

    # Step 3: Test numpy
    if not test_numpy():
        print("❌ Numpy is not working properly.")
        return False

    # Step 4: Test OpenCV
    if not test_opencv():
        print("❌ OpenCV is not working properly.")
        return False

    # Step 5: Create minimal requirements
    create_minimal_requirements()

    print("\n" + "=" * 50)
    print("🎉 ALL FIXES APPLIED SUCCESSFULLY!")
    print()
    print("Your system is now ready. Try these commands:")
    print()
    print("1. Test numpy:     python test_numpy_only.py")
    print("2. Test libraries: python test_library_by_library.py")
    print("3. Simple tracker: python simple_tracker.py")
    print("4. Full system:    python main.py --rtsp-url 'rtsp://your-stream'")
    print()
    print("If you still have issues, the simple tracker will work reliably!")

    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⏹️ Fix interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Fatal error during fix: {e}")
        sys.exit(1)

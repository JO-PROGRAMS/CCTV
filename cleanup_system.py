#!/usr/bin/env python3
"""
Cleanup script for the Integrated Person Detection & Gender Analysis System.

This script removes conflicting files and old packages that could interfere
with the production system running on Python 3.9 + NumPy 1.26.4.
"""

import os
import shutil
import sys

def cleanup_system():
    """Clean up conflicting files and directories."""

    print("🧹 System Cleanup for Person Detection & Gender Analysis")
    print("=" * 60)

    # Files and directories to remove
    cleanup_targets = [
        # Old model files and caches
        'gender_model.pkl',
        'face_model.onnx',
        'model_weights.pth',
        'dlib_models/',  # face_recognition models

        # Old cache and temp directories
        '__pycache__',
        '*.pyc',
        '.pytest_cache',
        'Ultralytics',  # Old ultralytics config

        # Old database and snapshots
        'person_tracking.db',
        'person_snapshots',

        # Test and diagnostic files
        'test.mp4',
        'test_video.mp4',
        'sample_video.mp4',
        'download_test_video.py',

        # Old scripts
        'FIX_NUMPY_ISSUES.py',
        'FIX_INSIGHTFACE_README.md',
        'diagnose_environment.py',
        'fix_numpy.py',
        'test_insightface.py',
        'test_insightface_safe.py',
        'test_gender_predictor.py',
        'disable_insightface.py',
        'install_insightface.py',
        'install_insightface.sh',
        'troubleshoot_pip.py',
        'quick_install.py',
        'test_basic.py',
        'test_library_by_library.py',
        'test_minimal.py',
        'test_numpy_only.py',
        'test_ultra_simple.py',
        'test_installation.py',
        'test_advanced_gender.py',
        'test_gender_detection.py',
        'test_system.py',
        'test_webcam.py',
        'cleanup_before_run.py',

        # Old person tracking files
        'person_tracker.py',
        'tracker.py',
        'database.py',
        'stream_reader.py',
        'simple_tracker.py',
    ]

    removed_count = 0
    dir_removed_count = 0

    # Remove individual files and directories
    for target in cleanup_targets:
        if os.path.exists(target):
            try:
                if os.path.isfile(target):
                    os.remove(target)
                    print(f"✅ Removed file: {target}")
                    removed_count += 1
                elif os.path.isdir(target):
                    shutil.rmtree(target)
                    print(f"✅ Removed directory: {target}")
                    dir_removed_count += 1
            except Exception as e:
                print(f"⚠️  Could not remove {target}: {e}")

    # Remove any .pyc files recursively
    pyc_count = 0
    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith('.pyc') or file.endswith('.pyo'):
                filepath = os.path.join(root, file)
                try:
                    os.remove(filepath)
                    pyc_count += 1
                except Exception as e:
                    pass  # Silently ignore

    if pyc_count > 0:
        print(f"✅ Removed {pyc_count} Python cache files")

    # Clear potential torch cache
    torch_cache = os.path.expanduser('~/.cache/torch')
    if os.path.exists(torch_cache):
        try:
            shutil.rmtree(torch_cache)
            print("✅ Cleared PyTorch cache")
        except Exception as e:
            print(f"⚠️  Could not clear PyTorch cache: {e}")

    print("\n" + "=" * 60)
    total_removed = removed_count + dir_removed_count
    if total_removed > 0:
        print(f"🧹 Cleanup completed! Removed {removed_count} files and {dir_removed_count} directories.")
    else:
        print("🧹 Cleanup completed! No conflicting files found.")

    print("\n📋 Essential files preserved:")
    essential_files = [
        'main.py',
        'person_detector.py',
        'face_tracker.py',
        'gender_detector.py',
        'requirements.txt',
        'README.md',
        'cleanup_system.py'
    ]

    for file in essential_files:
        if os.path.exists(file):
            print(f"   ✅ {file}")
        else:
            print(f"   ⚠️  Missing: {file}")

    print("\n🚀 System is now clean and ready!")
    print("Next steps:")
    print("1. pip install -r requirements.txt")
    print("2. python main.py --input your_video.mp4")
    print("\n💡 If you get NumPy errors, ensure NumPy 1.26.4 is installed:")
    print("   pip install 'numpy==1.26.4' --force-reinstall")

if __name__ == "__main__":
    cleanup_system()

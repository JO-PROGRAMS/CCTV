#!/usr/bin/env python3
"""
Cleanup script for gender detection system.
Removes conflicting files and prepares for clean installation.
"""

import os
import shutil
import sys

def cleanup_files():
    """Remove files that could conflict with the gender detection system."""

    # Files to remove
    files_to_remove = [
        'person_tracking.db',  # Old database
        'test.mp4',            # Test video
        'gender_model.pkl',    # Old model files
        'requirements_minimal.txt',  # Old requirements
    ]

    # Directories to remove
    dirs_to_remove = [
        '__pycache__',         # Python cache
        'person_snapshots',    # Old snapshots
        '.pytest_cache',       # Test cache
    ]

    print("🧹 Cleaning up conflicting files...")
    print("=" * 50)

    # Remove files
    for filename in files_to_remove:
        if os.path.exists(filename):
            try:
                if os.path.isfile(filename):
                    os.remove(filename)
                    print(f"✅ Removed file: {filename}")
                elif os.path.isdir(filename):
                    shutil.rmtree(filename)
                    print(f"✅ Removed directory: {filename}")
            except Exception as e:
                print(f"⚠️  Could not remove {filename}: {e}")

    # Remove directories
    for dirname in dirs_to_remove:
        if os.path.exists(dirname):
            try:
                shutil.rmtree(dirname)
                print(f"✅ Removed directory: {dirname}")
            except Exception as e:
                print(f"⚠️  Could not remove {dirname}: {e}")

    # Remove any .pyc files
    for root, dirs, files in os.walk('.'):
        for file in files:
            if file.endswith('.pyc'):
                filepath = os.path.join(root, file)
                try:
                    os.remove(filepath)
                    print(f"✅ Removed: {filepath}")
                except Exception as e:
                    print(f"⚠️  Could not remove {filepath}: {e}")

    print("\n" + "=" * 50)
    print("🎉 Cleanup complete!")
    print("\n📁 Current directory contents:")
    try:
        files = os.listdir('.')
        py_files = [f for f in files if f.endswith('.py')]
        other_files = [f for f in files if not f.startswith('.') and not f.endswith('.py')]

        if py_files:
            print("🐍 Python files:")
            for f in py_files:
                print(f"   {f}")

        if other_files:
            print("📄 Other files:")
            for f in other_files:
                print(f"   {f}")

    except Exception as e:
        print(f"Could not list directory: {e}")

    print("\n🚀 Ready for clean installation!")
    print("Run: pip install -r requirements.txt")

if __name__ == "__main__":
    cleanup_files()



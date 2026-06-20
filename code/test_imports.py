import sys

libs = [
    ("ultralytics", "ultralytics"),
    ("pandas", "pandas"),
    ("cv2", "opencv-python"),
    ("transformers", "transformers"),
    ("torch", "torch"),
    ("dotenv", "python-dotenv"),
    ("requests", "requests")
]

failed = False
for lib_name, pkg_name in libs:
    try:
        __import__(lib_name)
        print(f"[✓] {pkg_name} imported successfully.")
    except ImportError as e:
        print(f"[✗] Failed to import {pkg_name}: {e}")
        failed = True

if failed:
    sys.exit(1)
else:
    print("[✓] All imports succeeded!")
    sys.exit(0)

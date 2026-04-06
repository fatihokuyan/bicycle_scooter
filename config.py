from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / r"C:\Users\fatih\OneDrive\Desktop\colab\runs1\runs\detect\train\weights\best.pt"
ALERT_SOUND_PATH = BASE_DIR / r"C:\Users\fatih\Downloads\bip.mp3"

WARNING_DISTANCE = 4.0
CONFIDENCE_THRESHOLD = 0.7
DISTANCE_STABILITY_DELTA = 0.5

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_BRIGHTNESS = 40

# Keep both English and Turkish naming for compatibility with custom datasets.
TARGET_CLASSES = {"bicycle", "scooter", "bisiklet"}

REAL_OBJECT_WIDTH_METERS = 0.5
FOCAL_LENGTH_PIXELS = 700

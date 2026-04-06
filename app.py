import time

import cv2
import streamlit as st

from alert_manager import AlertManager
from config import (
    ALERT_SOUND_PATH,
    CAMERA_BRIGHTNESS,
    CAMERA_HEIGHT,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    MODEL_PATH,
)
from vision_engine import ADASDetector


def initialize_camera() -> cv2.VideoCapture:
    """Initializes camera with project settings."""
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Camera could not be opened. Check device index: {CAMERA_INDEX}"
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, CAMERA_BRIGHTNESS)
    return cap


@st.cache_resource
def get_detector() -> ADASDetector:
    return ADASDetector(model_path=MODEL_PATH)


@st.cache_resource
def get_alert_manager() -> AlertManager:
    return AlertManager(sound_path=ALERT_SOUND_PATH)


def release_camera() -> None:
    camera = st.session_state.get("camera")
    if camera is not None:
        camera.release()
        st.session_state["camera"] = None


def main() -> None:
    st.set_page_config(page_title="ADAS Dashboard", layout="wide")
    st.title("YOLOv8 ADAS Dashboard")

    if "run_camera" not in st.session_state:
        st.session_state["run_camera"] = False
    if "camera" not in st.session_state:
        st.session_state["camera"] = None

    st.sidebar.header("System Status")
    start_clicked = st.sidebar.button("Start Camera")
    stop_clicked = st.sidebar.button("Stop Camera")

    if start_clicked:
        st.session_state["run_camera"] = True
    if stop_clicked:
        st.session_state["run_camera"] = False
        release_camera()

    frame_placeholder = st.empty()

    if not st.session_state["run_camera"]:
        st.info("Camera is stopped. Click 'Start Camera' to begin live detection.")
        st.sidebar.write("Object detected: No")
        st.sidebar.write("Closest distance: -")
        st.sidebar.write("Alert active: No")
        return

    try:
        detector = get_detector()
    except Exception as exc:
        st.error(f"Model initialization failed: {exc}")
        st.session_state["run_camera"] = False
        return

    alert_manager = get_alert_manager()

    if st.session_state["camera"] is None:
        try:
            st.session_state["camera"] = initialize_camera()
        except Exception as exc:
            st.error(f"Camera initialization failed: {exc}")
            st.session_state["run_camera"] = False
            return

    camera = st.session_state["camera"]

    try:
        ok, frame = camera.read()
    except Exception as exc:
        st.error(f"Error while reading from camera: {exc}")
        st.session_state["run_camera"] = False
        release_camera()
        return

    if not ok or frame is None:
        st.error("Frame could not be captured from camera.")
        st.session_state["run_camera"] = False
        release_camera()
        return

    processed_frame, detections = detector.process_frame(frame)
    warning_active = any(item["warning"] for item in detections)

    if warning_active:
        alert_manager.play_beep()

    rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

    detected_text = "Yes" if detections else "No"
    closest_distance = min((item["distance"] for item in detections), default=float("inf"))
    closest_text = f"{closest_distance:.2f} m" if detections else "-"
    alert_text = "Yes" if warning_active else "No"

    st.sidebar.write(f"Object detected: {detected_text}")
    st.sidebar.write(f"Closest distance: {closest_text}")
    st.sidebar.write(f"Alert active: {alert_text}")

    if detections:
        st.sidebar.subheader("Detections")
        for idx, item in enumerate(detections, start=1):
            st.sidebar.write(
                f"{idx}. {item['class_name']} | "
                f"Dist: {item['distance']:.2f} m | "
                f"Conf: {item['confidence']:.2f}"
            )

    time.sleep(0.03)
    st.rerun()


if __name__ == "__main__":
    main()

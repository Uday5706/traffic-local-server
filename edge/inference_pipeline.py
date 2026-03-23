"""
Northern Blades V5.5 — Live Edge Inference Pipeline
=====================================================
The REAL pipeline that connects:
    Camera/Video → YOLOv11m-seg (best.pt) → Geometry Engine → MQTT → Backend

This script replaces the mock `simulator.py` with actual computer
vision inference.  Runs on the Edge node (Jetson Orin Nano in prod,
any GPU-enabled machine for dev).

Usage:
    # Live camera
    python edge/inference_pipeline.py

    # Test video file
    python edge/inference_pipeline.py --source "path/to/traffic_video.mp4"

    # Webcam index
    python edge/inference_pipeline.py --source 0

    # Loopback test image
    python edge/inference_pipeline.py --source "dataset/image.png" --loop

Dependencies:
    pip install ultralytics paho-mqtt numpy opencv-python
"""

import argparse
import json
import time
import os
import sys
import numpy as np
import cv2

# ──────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────

MODEL_PATH = os.environ.get("NB_MODEL_PATH", r"dataset\best.pt")
BROKER = os.environ.get("NB_MQTT_BROKER", "broker.hivemq.com")
PORT = int(os.environ.get("NB_MQTT_PORT", 1883))
TOPIC = "telemetry/edge"

# YOLO inference settings
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
IMGSZ = 640

# Direction assignment — for a fixed camera, you define which Y-range
# of the image corresponds to "incoming" vs. "outgoing" traffic.
# Vehicles with anchor.y > MIDPOINT are incoming (approaching intersection),
# vehicles with anchor.y <= MIDPOINT are outgoing (leaving intersection).
# If set to 0 or None, it will auto-detect from frame height at runtime.
DIRECTION_MIDPOINT_Y = None  # Auto-detect: frame_height // 2

# Lane assignment — which cardinal lane this edge camera watches.
# Each physical camera covers ONE approach lane.  Set this per camera.
LANE = os.environ.get("NB_LANE", "North")

# YOLO class index → Geometry Engine class name mapping.
# The model was trained with these 5 classes (from data.yaml):
#   0: Heavy_Motor
#   1: Light_Motor
#   2: Organic_Object
#   3: Three_Wheeler
#   4: Two_Wheeler
YOLO_TO_ENGINE_CLASS = {
    0: "Heavy_Motor",
    1: "Light_Motor",
    2: "Organic_Object",
    3: "Three_Wheeler",
    4: "Two_Wheeler",
}

# ──────────────────────────────────────────────────────────────────
#  IMPORTS (Lazy — so missing deps give clear error messages)
# ──────────────────────────────────────────────────────────────────

def import_deps():
    """Import heavy dependencies with clear error messages."""
    global YOLO, mqtt

    try:
        from ultralytics import YOLO as _YOLO
        YOLO = _YOLO
    except ImportError:
        print("[FATAL] ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    try:
        import paho.mqtt.client as _mqtt
        mqtt = _mqtt
    except ImportError:
        print("[FATAL] paho-mqtt not installed. Run: pip install paho-mqtt")
        sys.exit(1)


# ──────────────────────────────────────────────────────────────────
#  GEOMETRY ENGINE IMPORT
# ──────────────────────────────────────────────────────────────────

# Add the edge directory to path so we can import geometry_engine
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

from geometry_engine import NorthernBladesGeometryEngine


# ──────────────────────────────────────────────────────────────────
#  MQTT SETUP
# ──────────────────────────────────────────────────────────────────

def create_mqtt_client():
    """Create and connect the MQTT publisher client."""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def on_connect(c, userdata, flags, rc, properties=None):
        if rc == 0:
            print(f"[MQTT] Connected to {BROKER}:{PORT}")
        else:
            print(f"[MQTT] Connection failed: rc={rc}")

    client.on_connect = on_connect

    try:
        client.connect(BROKER, PORT, 60)
        client.loop_start()
    except Exception as e:
        print(f"[MQTT] Warning: Cannot connect to broker: {e}")
        print("[MQTT] Running in LOCAL-ONLY mode (no telemetry publishing)")
        return None

    return client


def publish_telemetry(client, lane, incoming_pct, outgoing_pct,
                      vehicle_count, avg_velocity=0):
    """Publish the computed Fluid Mass to the backend via MQTT."""
    payload = {
        "lane": lane,
        "primary": round(incoming_pct, 2),
        "spill": 0,  # TODO: Multi-ROI spillover detection
        "exit": round(outgoing_pct, 2),
        "velocity": round(avg_velocity, 1),
        "vehicle_count": vehicle_count,
        "edges": {},
        "timestamp": time.time(),
    }

    if client:
        client.publish(TOPIC, json.dumps(payload))

    return payload


# ──────────────────────────────────────────────────────────────────
#  YOLO → GEOMETRY ENGINE BRIDGE
# ──────────────────────────────────────────────────────────────────

def yolo_results_to_detections(result, midpoint_y):
    """
    Convert a single YOLO Results object into the detection format
    expected by geometry_engine.process_detections().

    Returns
    -------
    tuple (incoming_dets, outgoing_dets)
        Each is a list of {"bbox": [x1,y1,x2,y2], "class_id": str}
    """
    incoming = []
    outgoing = []

    if result.boxes is None or len(result.boxes) == 0:
        return incoming, outgoing

    for box in result.boxes:
        cls_idx = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        class_name = YOLO_TO_ENGINE_CLASS.get(cls_idx, "Organic_Object")

        det = {
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "class_id": class_name,
            "confidence": conf,
        }

        # Direction assignment based on anchor Y position
        anchor_y = float(y2)  # Bottom of bbox = tire contact
        if anchor_y > midpoint_y:
            incoming.append(det)
        else:
            outgoing.append(det)

    return incoming, outgoing


# ──────────────────────────────────────────────────────────────────
#  VISUALIZATION (Optional debug overlay)
# ──────────────────────────────────────────────────────────────────

def draw_debug_overlay(frame, result, fluid_mass, fps, lane, midpoint_y):
    """Draw detection boxes and fluid mass stats on the frame."""
    annotated = result.plot(boxes=True, masks=True, conf=True)

    h, w = annotated.shape[:2]

    # Draw lane info and fluid mass on the frame
    info_lines = [
        f"Lane: {lane}",
        f"FPS: {fps:.1f}",
        f"Incoming: {fluid_mass['incoming']['percentage']:.1f}%",
        f"Outgoing: {fluid_mass['outgoing']['percentage']:.1f}%",
        f"Vehicles: {len(result.boxes) if result.boxes else 0}",
    ]

    # Draw semi-transparent background for text
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (280, 30 + 28 * len(info_lines)), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)

    for i, line in enumerate(info_lines):
        cv2.putText(annotated, line, (15, 35 + 28 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Draw direction midpoint line
    cv2.line(annotated, (0, midpoint_y), (w, midpoint_y),
             (255, 255, 0), 1)
    cv2.putText(annotated, "INCOMING v", (w - 160, midpoint_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(annotated, "^ OUTGOING", (w - 160, midpoint_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    return annotated


# ──────────────────────────────────────────────────────────────────
#  MAIN INFERENCE LOOP
# ──────────────────────────────────────────────────────────────────

def run_inference(source, lane, show_debug=True, loop=False):
    """
    Main inference loop.

    Parameters
    ----------
    source : str | int
        Video file path, camera index, or image path.
    lane : str
        Cardinal lane name (North/South/East/West).
    show_debug : bool
        Whether to show the debug visualization window.
    loop : bool
        Whether to loop the source (useful for images/short clips).
    """
    import_deps()

    # ── Load YOLO Model ──────────────────────────────────────────
    print(f"[MODEL] Loading {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)
    print(f"[MODEL] Task: {model.task}")
    print(f"[MODEL] Classes: {model.names}")
    print(f"[MODEL] Ready!")

    # ── Initialize Geometry Engine ────────────────────────────────
    calib_path = os.path.join(os.path.dirname(__file__), "calibration_config.json")
    engine = NorthernBladesGeometryEngine(
        calibration_config_path=calib_path if os.path.exists(calib_path) else None,
    )
    # Set identity homography as default (replace with real calibration)
    engine.set_global_homography(np.eye(3))

    # ── Connect MQTT ─────────────────────────────────────────────
    mqtt_client = create_mqtt_client()

    # ── Open Video Source ─────────────────────────────────────────
    try:
        src = int(source)
    except (ValueError, TypeError):
        src = source

    is_image = isinstance(src, str) and src.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))

    if is_image:
        frame = cv2.imread(src)
        if frame is None:
            print(f"[ERROR] Cannot read image: {src}")
            return
        print(f"[SOURCE] Image: {src} ({frame.shape[1]}×{frame.shape[0]})")
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video source: {src}")
            return
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        print(f"[SOURCE] Video: {src} ({w}×{h} @ {src_fps:.0f} FPS)")

    # ── Auto-detect direction midpoint ─────────────────────────
    global DIRECTION_MIDPOINT_Y
    if DIRECTION_MIDPOINT_Y is None or DIRECTION_MIDPOINT_Y == 0:
        if is_image:
            DIRECTION_MIDPOINT_Y = frame.shape[0] // 2
        else:
            DIRECTION_MIDPOINT_Y = h // 2
    midpoint_y = DIRECTION_MIDPOINT_Y

    print(f"[CONFIG] Lane: {lane}")
    print(f"[CONFIG] Direction midpoint Y: {midpoint_y} (auto-detected)")
    print(f"[CONFIG] MQTT: {BROKER}:{PORT} → topic '{TOPIC}'")
    print(f"\n{'='*60}")
    print(f"  INFERENCE RUNNING — Press 'q' to quit")
    print(f"{'='*60}\n")

    frame_count = 0
    fps = 0
    t_start = time.time()

    while True:
        # ── Read Frame ────────────────────────────────────────────
        if is_image:
            current_frame = frame.copy()
        else:
            ret, current_frame = cap.read()
            if not ret:
                if loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    print("[END] Video source exhausted.")
                    break

        t_frame = time.time()

        # ── Run YOLO Inference ────────────────────────────────────
        results = model(current_frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                        imgsz=IMGSZ, verbose=False)
        result = results[0]

        # ── Convert to Geometry Engine Detections ─────────────────
        incoming_dets, outgoing_dets = yolo_results_to_detections(result, midpoint_y)

        # ── Run Geometry Engine Pipeline ──────────────────────────
        engine.reset_canvases()
        n_incoming = engine.process_detections(incoming_dets, direction="incoming")
        n_outgoing = engine.process_detections(outgoing_dets, direction="outgoing")
        fluid_mass = engine.process_fluid_mass()

        # ── Publish to MQTT ───────────────────────────────────────
        payload = publish_telemetry(
            mqtt_client,
            lane=lane,
            incoming_pct=fluid_mass["incoming"]["percentage"],
            outgoing_pct=fluid_mass["outgoing"]["percentage"],
            vehicle_count=len(incoming_dets) + len(outgoing_dets),
        )

        # ── FPS Calculation ───────────────────────────────────────
        frame_count += 1
        elapsed = time.time() - t_start
        fps = frame_count / elapsed if elapsed > 0 else 0

        # Console output every 30 frames
        if frame_count % 30 == 0:
            print(f"[F{frame_count:05d}] Lane={lane} | "
                  f"In={fluid_mass['incoming']['percentage']:.1f}% "
                  f"({n_incoming} vehicles) | "
                  f"Out={fluid_mass['outgoing']['percentage']:.1f}% "
                  f"({n_outgoing} vehicles) | "
                  f"FPS={fps:.1f}")

        # ── Debug Visualization ───────────────────────────────────
        if show_debug:
            debug_frame = draw_debug_overlay(current_frame, result, fluid_mass, fps, lane, midpoint_y)
            cv2.imshow(f"Northern Blades — {lane} Lane", debug_frame)

            key = cv2.waitKey(1 if not is_image else 0) & 0xFF
            if key == ord('q'):
                print("\n[QUIT] User pressed 'q'.")
                break
            if is_image and not loop:
                break  # Single image, shown once

        # Small sleep for image loop mode to prevent CPU hammering
        if is_image and loop:
            time.sleep(1.0)

    # ── Cleanup ───────────────────────────────────────────────────
    if not is_image:
        cap.release()
    if show_debug:
        cv2.destroyAllWindows()
    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

    print(f"\n[DONE] Processed {frame_count} frames in {elapsed:.1f}s ({fps:.1f} FPS)")


# ──────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Northern Blades — Live Edge Inference")
    parser.add_argument("--source", default="0",
                        help="Video file, camera index, or image path (default: 0 = webcam)")
    parser.add_argument("--lane", default=LANE,
                        help="Cardinal lane this camera watches (North/South/East/West)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless (no debug window)")
    parser.add_argument("--loop", action="store_true",
                        help="Loop the video/image source")
    parser.add_argument("--model", default=MODEL_PATH,
                        help=f"Model path (default: {MODEL_PATH})")
    parser.add_argument("--broker", default=BROKER,
                        help=f"MQTT broker address (default: {BROKER})")
    parser.add_argument("--conf", type=float, default=CONF_THRESHOLD,
                        help=f"Detection confidence threshold (default: {CONF_THRESHOLD})")

    args = parser.parse_args()

    # Override globals with CLI args
    MODEL_PATH = args.model
    BROKER = args.broker
    CONF_THRESHOLD = args.conf

    run_inference(
        source=args.source,
        lane=args.lane,
        show_debug=not args.no_display,
        loop=args.loop,
    )

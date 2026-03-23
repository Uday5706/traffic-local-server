"""
Northern Blades V5.5 — 4-Lane Demo Orchestrator
=================================================
Simulates all 4 intersection cameras by running YOLO inference on
4 different images/videos (one per lane) and publishing each lane's
Fluid Mass to the backend at 1 Hz.

The BACKEND (engine.py) then collects ALL 4 lanes' data and makes
the actual Green Light decision using P = N × T + Veto Matrix.

Architecture:
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Camera North │  │ Camera South │  │ Camera East  │  │ Camera West  │
    │  (image_N)   │  │  (image_S)   │  │  (image_E)   │  │  (image_W)   │
    └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
           │ YOLO              │ YOLO             │ YOLO             │ YOLO
           ▼                   ▼                  ▼                  ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ Geom Engine  │  │ Geom Engine  │  │ Geom Engine  │  │ Geom Engine  │
    │   N = 80%    │  │   N = 15%    │  │   N = 45%    │  │   N = 30%    │
    └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
           └──────────────┬──┴──────────────┬──┘
                          ▼                 ▼
                    MQTT telemetry/edge
                          │
                          ▼
                  ┌───────────────┐
                  │   engine.py   │  ← Collects 4 lanes, calculates P,
                  │   Backend     │     applies Veto Matrix, sets Green
                  └───────────────┘

Usage:
    python edge/four_lane_demo.py

    # With custom images per lane:
    python edge/four_lane_demo.py ^
        --north "dataset/image.png" ^
        --south "dataset/12952_aug_night.jpg" ^
        --east  "dataset/143671_aug_rain.jpg" ^
        --west  "dataset/test_output1.jpg"
"""

import argparse
import json
import time
import os
import sys
import numpy as np
import cv2

# ── Resolve paths ────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from geometry_engine import NorthernBladesGeometryEngine

# ── Defaults ─────────────────────────────────────────────────────
MODEL_PATH = os.path.join(ROOT_DIR, "dataset", "best.pt")
BROKER = "broker.hivemq.com"
PORT = 1883
TOPIC = "telemetry/edge"

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
IMGSZ = 640

# Default images — using the same image for all lanes if not specified.
# Replace with actual per-lane camera images for a real demo.
DEFAULT_IMG = os.path.join(ROOT_DIR, "dataset", "image.png")

YOLO_TO_ENGINE_CLASS = {
    0: "Heavy_Motor",
    1: "Light_Motor",
    2: "Organic_Object",
    3: "Three_Wheeler",
    4: "Two_Wheeler",
}


def process_single_lane(model, engine, frame, lane, midpoint_y, mqtt_client):
    """
    Run the full pipeline for a single lane:
    YOLO → Geometry Engine → Fluid Mass → MQTT Publish

    Returns
    -------
    dict with lane telemetry results
    """
    # 1. Run YOLO inference
    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                    imgsz=IMGSZ, verbose=False)
    result = results[0]

    # 2. Split detections into incoming / outgoing
    incoming_dets = []
    outgoing_dets = []

    if result.boxes is not None:
        for box in result.boxes:
            cls_idx = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            class_name = YOLO_TO_ENGINE_CLASS.get(cls_idx, "Organic_Object")
            det = {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "class_id": class_name,
            }
            anchor_y = float(y2)
            if anchor_y > midpoint_y:
                incoming_dets.append(det)
            else:
                outgoing_dets.append(det)

    # 3. Run Geometry Engine
    engine.reset_canvases()
    n_in = engine.process_detections(incoming_dets, direction="incoming")
    n_out = engine.process_detections(outgoing_dets, direction="outgoing")
    fluid_mass = engine.process_fluid_mass()

    # 4. Publish MQTT telemetry
    payload = {
        "lane": lane,
        "primary": round(fluid_mass["incoming"]["percentage"], 2),
        "spill": 0,
        "exit": round(fluid_mass["outgoing"]["percentage"], 2),
        "velocity": 0,
        "vehicle_count": n_in + n_out,
        "edges": {},
    }

    if mqtt_client:
        mqtt_client.publish(TOPIC, json.dumps(payload))

    return {
        "lane": lane,
        "vehicles_incoming": n_in,
        "vehicles_outgoing": n_out,
        "incoming_pct": fluid_mass["incoming"]["percentage"],
        "outgoing_pct": fluid_mass["outgoing"]["percentage"],
        "total_vehicles": n_in + n_out,
        "yolo_result": result,
    }


def create_dashboard(lane_results, frame_map, decision):
    """
    Create a 2×2 visual dashboard showing all 4 lanes with
    detection overlays and the engine's decision.
    """
    panels = []
    target_size = (480, 360)  # Uniform panel size

    for lane in ["North", "South", "East", "West"]:
        res = lane_results.get(lane)
        if res and res["yolo_result"] is not None:
            annotated = res["yolo_result"].plot(boxes=True, masks=True, conf=True)
        else:
            annotated = frame_map.get(lane, np.zeros((360, 480, 3), dtype=np.uint8))

        # Resize to uniform panel
        annotated = cv2.resize(annotated, target_size)

        # Lane label + stats
        if res:
            label = f"{lane}: {res['total_vehicles']}v | In={res['incoming_pct']:.1f}%"
        else:
            label = f"{lane}: No data"

        # Background bar
        cv2.rectangle(annotated, (0, 0), (target_size[0], 35), (0, 0, 0), -1)
        # Green highlight if this lane has the green light
        color = (0, 255, 0) if decision == lane else (200, 200, 200)
        cv2.putText(annotated, label, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if decision == lane:
            cv2.rectangle(annotated, (0, 0), (target_size[0] - 1, target_size[1] - 1),
                          (0, 255, 0), 3)

        panels.append(annotated)

    # Assemble 2×2 grid
    top_row = np.hstack([panels[0], panels[1]])
    bottom_row = np.hstack([panels[2], panels[3]])
    dashboard = np.vstack([top_row, bottom_row])

    # Decision banner at bottom
    banner_h = 50
    banner = np.zeros((banner_h, dashboard.shape[1], 3), dtype=np.uint8)
    if decision:
        text = f"ENGINE DECISION: GREEN {decision}"
        cv2.putText(banner, text, (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    else:
        cv2.putText(banner, "ENGINE DECISION: ALL RED", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    dashboard = np.vstack([dashboard, banner])
    return dashboard


def run_demo(lane_sources, model_path, broker, show_display=True, cycles=5):
    """
    Main 4-lane demo loop.

    Parameters
    ----------
    lane_sources : dict  {"North": path, "South": path, ...}
    model_path : str
    broker : str
    show_display : bool
    cycles : int  Number of inference cycles to run
    """
    from ultralytics import YOLO
    import paho.mqtt.client as mqtt_lib

    # ── Load YOLO Model ──────────────────────────────────────────
    print(f"[MODEL] Loading {model_path}...")
    model = YOLO(model_path)
    print(f"[MODEL] Task: {model.task} | Classes: {model.names}")

    # ── Initialize 4 Geometry Engines (one per lane) ──────────────
    engines = {}
    for lane in ["North", "South", "East", "West"]:
        eng = NorthernBladesGeometryEngine()
        eng.set_global_homography(np.eye(3))
        engines[lane] = eng

    # ── Load all lane images/frames ───────────────────────────────
    frame_map = {}
    midpoint_map = {}
    for lane, src in lane_sources.items():
        frame = cv2.imread(src)
        if frame is None:
            print(f"[WARN] Cannot read {lane} image: {src} — using black frame")
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_map[lane] = frame
        midpoint_map[lane] = frame.shape[0] // 2
        print(f"[SOURCE] {lane}: {src} ({frame.shape[1]}×{frame.shape[0]}) | midpoint Y={midpoint_map[lane]}")

    # ── Connect MQTT ──────────────────────────────────────────────
    mqtt_client = None
    try:
        mqtt_client = mqtt_lib.Client(mqtt_lib.CallbackAPIVersion.VERSION2)
        mqtt_client.connect(broker, PORT, 60)
        mqtt_client.loop_start()
        print(f"[MQTT] Connected to {broker}:{PORT}")
    except Exception as e:
        print(f"[MQTT] Cannot connect: {e} — running LOCAL mode")

    # ── Also POST to backend directly for reliability ─────────────
    def post_to_backend(all_results):
        """POST all 4 lanes to the sandbox API for instant evaluation."""
        try:
            import urllib.request
            payload = {}
            for lane, res in all_results.items():
                payload[lane] = {
                    "N": round(res["incoming_pct"], 2),
                    "T": 0,   # Wait time managed by the engine's tick loop
                    "exit": round(res["outgoing_pct"], 2),
                }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                "http://localhost:8000/api/override",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=2)
        except Exception as e:
            pass  # Backend might not be running

    def get_backend_decision():
        """Fetch the active green lane from the backend."""
        try:
            import urllib.request
            raw = urllib.request.urlopen("http://localhost:8000/", timeout=2).read().decode()
            state = json.loads(raw)
            return state.get("active_green")
        except Exception:
            return None

    # ── Main Loop ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  4-LANE DEMO — {cycles} cycles")
    print(f"{'='*60}\n")

    for cycle in range(1, cycles + 1):
        t0 = time.time()
        all_results = {}

        print(f"── Cycle {cycle}/{cycles} ──")

        # Process all 4 lanes
        for lane in ["North", "South", "East", "West"]:
            result = process_single_lane(
                model=model,
                engine=engines[lane],
                frame=frame_map[lane],
                lane=lane,
                midpoint_y=midpoint_map[lane],
                mqtt_client=mqtt_client,
            )
            all_results[lane] = result
            print(f"  {lane:6s}: {result['total_vehicles']:3d} vehicles | "
                  f"In={result['incoming_pct']:5.1f}% | Out={result['outgoing_pct']:5.1f}%")

        # Post to backend and get decision
        post_to_backend(all_results)
        time.sleep(0.3)  # Give backend a moment to evaluate
        decision = get_backend_decision()

        elapsed = time.time() - t0
        print(f"  ►► ENGINE DECISION: {'GREEN ' + decision if decision else 'ALL RED'} "
              f"({elapsed:.1f}s)\n")

        # ── Visual Dashboard ──────────────────────────────────────
        if show_display:
            dashboard = create_dashboard(all_results, frame_map, decision)
            cv2.imshow("Northern Blades — 4-Lane Intersection", dashboard)
            key = cv2.waitKey(2000) & 0xFF  # Show for 2s per cycle
            if key == ord('q'):
                print("[QUIT] User pressed 'q'.")
                break

        time.sleep(0.5)

    # ── Cleanup ───────────────────────────────────────────────────
    if show_display:
        cv2.destroyAllWindows()
    if mqtt_client:
        mqtt_client.loop_stop()
        mqtt_client.disconnect()

    print(f"\n{'='*60}")
    print(f"  DEMO COMPLETE — {cycles} cycles processed")
    print(f"{'='*60}")


# ──────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Northern Blades — 4-Lane Intersection Demo",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--north", default=None, help="Image/video for North lane")
    parser.add_argument("--south", default=None, help="Image/video for South lane")
    parser.add_argument("--east",  default=None, help="Image/video for East lane")
    parser.add_argument("--west",  default=None, help="Image/video for West lane")
    parser.add_argument("--model", default=MODEL_PATH, help="YOLO model path")
    parser.add_argument("--broker", default=BROKER, help="MQTT broker address")
    parser.add_argument("--cycles", type=int, default=5, help="Number of inference cycles")
    parser.add_argument("--no-display", action="store_true", help="Run headless")

    args = parser.parse_args()

    # Build lane sources — use provided images or fall back to default
    lane_sources = {
        "North": args.north or DEFAULT_IMG,
        "South": args.south or os.path.join(ROOT_DIR, "dataset", "12952_aug_night.jpg"),
        "East":  args.east  or os.path.join(ROOT_DIR, "dataset", "143671_aug_rain.jpg"),
        "West":  args.west  or os.path.join(ROOT_DIR, "dataset", "162388_aug_night.jpg"),
    }

    run_demo(
        lane_sources=lane_sources,
        model_path=args.model,
        broker=args.broker,
        show_display=not args.no_display,
        cycles=args.cycles,
    )

"""
Northern Blades V6.1 — Full End-to-End Demo
=============================================
Processes 4 video feeds (North/South/East/West) + 1 intersection
image (5th Camera) through YOLO + BEV Homography, sends telemetry
to the V6.1 State Machine engine via REST, and renders a live dashboard.

Key V6.1 Improvements:
  - True BEV Physical Density via geometry_engine.py (inject_footprint)
  - Real-Time Video Sync via cap.grab() loop (no more frozen frames!)
  - Full Pipeline Latency Tracking: YOLO, BEV, Engine timings

Usage:
    python edge/v6_demo.py
    python edge/v6_demo.py --save v6_output.mp4
    python edge/v6_demo.py --no-display --save v6_output.mp4
"""

import argparse
import cv2
import json
import os
import sys
import time
import numpy as np
import requests
import base64

# ── Geometry Engine (BEV Physical Density) ────────────────────────
try:
    from geometry_engine import GeometryEngine
    _GEO_AVAILABLE = True
except ImportError:
    _GEO_AVAILABLE = False
    print("[WARN] geometry_engine.py not found — falling back to naive density")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)

# ── Paths ─────────────────────────────────────────────────────────
TEST_DIR = os.path.join(ROOT_DIR, "testimages")
MODEL_PATH = os.path.join(ROOT_DIR, "dataset", "best.pt")
ROI_CONFIG = os.path.join(SCRIPT_DIR, "roi_config.json")
BACKEND_URL = "http://localhost:8001"

LANE_VIDEOS = {
    "North": os.path.join(TEST_DIR, "north.mp4"),
    "South": os.path.join(TEST_DIR, "south.mp4"),
    "East":  os.path.join(TEST_DIR, "east.mp4"),
    "West":  os.path.join(TEST_DIR, "west.mp4"),
}
BOX_IMAGE = os.path.join(TEST_DIR, "empty_intersection.jpg")

# ── Colors ────────────────────────────────────────────────────────
LANE_COLORS = {
    "North": (0, 200, 255),
    "South": (255, 200, 0),
    "East":  (0, 255, 100),
    "West":  (255, 100, 200),
}
ZONE_COLORS = {"incoming": (0, 255, 0), "outgoing": (0, 165, 255), "exit": (0, 0, 255)}
STATE_COLORS = {
    "IDLE": (128, 128, 128), "BASE_GREEN": (0, 255, 0), "EXTENSION": (0, 200, 100),
    "LOOKAHEAD": (0, 255, 255), "YELLOW": (0, 255, 255),
    "DYNAMIC_RED": (0, 0, 255), "HYSTERESIS": (0, 0, 200),
}

# ══════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════

def load_model():
    from ultralytics import YOLO
    print(f"[MODEL] Loading {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)
    print(f"[MODEL] Loaded | Classes: {list(model.names.values())}")
    return model


def load_rois():
    if os.path.exists(ROI_CONFIG):
        with open(ROI_CONFIG, "r") as f:
            config = json.load(f)
        print(f"[ROI] Loaded {len(config)} lane configs")
        return config
    print("[ROI] No roi_config.json — running without ROI filtering")
    return {}


def point_in_poly(pt, polygon):
    poly = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(poly, (int(pt[0]), int(pt[1])), False) >= 0


# One shared GeometryEngine per process (stateless per-frame use)
_geo_engine = GeometryEngine() if _GEO_AVAILABLE else None
# Use identity matrix — simulation doesn't have real camera calibration yet.
# In production, load from calibration_config.json
if _geo_engine is not None:
    _geo_engine.set_global_homography(np.eye(3))


# Model class → geometry footprint key mapping
CLASS_TO_FOOTPRINT = {
    "Heavy_Motor":    "Heavy_Motor",
    "Light_Motor":    "Light_Motor",
    "Three_Wheeler":  "Three_Wheeler",
    "Two_Wheeler":    "Two_Wheeler",
    "Organic_Object": "Organic_Object",
}


def process_frame(model, frame, lane_name, roi_config, geo=None):
    """Run YOLO on a single lane frame; return stats + annotated image with timings."""
    h, w = frame.shape[:2]
    zones = roi_config.get(lane_name, {}).get("zones", {})

    # ── YOLO Inference (timed) ───────────────────────────────────
    t_yolo_start = time.perf_counter()
    results = model(frame, verbose=False, conf=0.35)
    yolo_ms = (time.perf_counter() - t_yolo_start) * 1000

    detections = results[0].boxes if results else []

    incoming, outgoing, exit_c, total = 0, 0, 0, 0
    annotated = frame.copy()

    # Draw ROI overlays
    for zname, pts in zones.items():
        if pts:
            c = ZONE_COLORS.get(zname, (128, 128, 128))
            poly = np.array(pts, dtype=np.int32)
            ov = annotated.copy()
            cv2.fillPoly(ov, [poly], c)
            cv2.addWeighted(ov, 0.15, annotated, 0.85, 0, annotated)
            cv2.polylines(annotated, [poly], True, c, 2)

    # ── BEV Physical Density (timed) ─────────────────────────────
    t_bev_start = time.perf_counter()

    if geo is not None and _GEO_AVAILABLE:
        # Reset per-frame canvas
        geo.incoming_canvas = np.zeros(geo.canvas_size, dtype=np.uint8)
        geo.outgoing_canvas = np.zeros(geo.canvas_size, dtype=np.uint8)

    in_zone_poly = np.array(zones.get("incoming", []), dtype=np.int32) if "incoming" in zones else None
    exit_zone_poly = np.array(zones.get("exit", []), dtype=np.int32) if "exit" in zones else None

    for det in detections:
        total += 1
        x1, y1, x2, y2 = det.xyxy[0].cpu().numpy()
        cx_px, cy_px = int((x1 + x2) / 2), int(y2)
        conf = float(det.conf[0])
        cls = int(det.cls[0])
        label = model.names.get(cls, "?")
        fp_key = CLASS_TO_FOOTPRINT.get(label, "Light_Motor")

        zone, color = "outside", (100, 100, 100)
        if in_zone_poly is not None and len(in_zone_poly) and point_in_poly((cx_px, cy_px), in_zone_poly):
            zone, incoming, color = "in", incoming + 1, (0, 255, 0)
            if geo is not None:
                anchor = np.array([cx_px, cy_px], dtype=np.float32)
                bev_pt = geo.apply_bev_warp(anchor)
                if bev_pt is not None:
                    geo.inject_footprint(bev_pt, fp_key, canvas="incoming")
        elif "outgoing" in zones and zones["outgoing"] and point_in_poly((cx_px, cy_px), zones["outgoing"]):
            zone, outgoing, color = "out", outgoing + 1, (0, 165, 255)
        elif exit_zone_poly is not None and len(exit_zone_poly) and point_in_poly((cx_px, cy_px), exit_zone_poly):
            zone, exit_c, color = "exit", exit_c + 1, (0, 0, 255)

        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(annotated, f"{label} {conf:.1f}", (int(x1), int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

    # ── True Physical Density Calculation ────────────────────────
    if geo is not None and in_zone_poly is not None and len(in_zone_poly) >= 3:
        # BEV footprint pixel-fill ratio
        zone_area = cv2.contourArea(in_zone_poly) or 1
        filled_pixels = int(np.count_nonzero(geo.incoming_canvas))
        # Scale BEV canvas pixels back to proportion of image ROI area
        canvas_h, canvas_w = geo.canvas_size
        canvas_area = canvas_h * canvas_w
        density = min((filled_pixels / canvas_area) * (canvas_area / zone_area) * 100, 100)
    elif in_zone_poly is not None and len(in_zone_poly) >= 3:
        # Fallback: bounding box pixel-fill ratio against ROI area
        roi_area = cv2.contourArea(in_zone_poly) or 1
        box_areas = 0
        for det in detections:
            x1, y1, x2, y2 = det.xyxy[0].cpu().numpy()
            cx, cy = int((x1 + x2) / 2), int(y2)
            if point_in_poly((cx, cy), in_zone_poly):
                box_areas += int((x2 - x1) * (y2 - y1))
        density = min((box_areas / roi_area) * 100, 100)
    else:
        density = min((total / max((h * w) / 5000, 1)) * 100, 100)

    exit_density = 0
    if exit_zone_poly is not None and len(exit_zone_poly) >= 3:
        ea = cv2.contourArea(exit_zone_poly) or 1
        exit_box_areas = sum(
            int((det.xyxy[0][2] - det.xyxy[0][0]) * (det.xyxy[0][3] - det.xyxy[0][1]))
            for det in detections
            if point_in_poly((int((det.xyxy[0][0] + det.xyxy[0][2]) / 2), int(det.xyxy[0][3])), exit_zone_poly)
        )
        exit_density = min((exit_box_areas / ea) * 100, 100)

    bev_ms = (time.perf_counter() - t_bev_start) * 1000

    # Header with latency
    cv2.rectangle(annotated, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(annotated, f"{lane_name} | {total}v | N={density:.0f}% | ⚡Y:{yolo_ms:.0f}ms B:{bev_ms:.0f}ms",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, LANE_COLORS[lane_name], 1)

    return {"annotated": annotated, "density": density, "exit_density": exit_density,
            "total": total, "incoming": incoming,
            "yolo_ms": yolo_ms, "bev_ms": bev_ms}


def process_frame_from_results(model, frame, lane_name, roi_config, yolo_result, geo=None):
    """Annotate a frame using pre-computed YOLO batch results (no re-inference)."""
    h, w = frame.shape[:2]
    zones = roi_config.get(lane_name, {}).get("zones", {})
    detections = yolo_result.boxes if yolo_result is not None else []

    incoming, outgoing, exit_c, total = 0, 0, 0, 0
    annotated = frame.copy()

    for zname, pts in zones.items():
        if pts:
            c = ZONE_COLORS.get(zname, (128, 128, 128))
            poly = np.array(pts, dtype=np.int32)
            ov = annotated.copy()
            cv2.fillPoly(ov, [poly], c)
            cv2.addWeighted(ov, 0.15, annotated, 0.85, 0, annotated)
            cv2.polylines(annotated, [poly], True, c, 2)

    t_bev_start = time.perf_counter()
    in_zone_poly = np.array(zones.get("incoming", []), dtype=np.int32) if "incoming" in zones else None
    exit_zone_poly = np.array(zones.get("exit", []), dtype=np.int32) if "exit" in zones else None

    if geo is not None and _GEO_AVAILABLE and in_zone_poly is not None:
        geo.incoming_canvas = np.zeros(geo.canvas_size, dtype=np.uint8)

    for det in detections:
        total += 1
        x1, y1, x2, y2 = det.xyxy[0].cpu().numpy()
        cx_px, cy_px = int((x1 + x2) / 2), int(y2)
        cls = int(det.cls[0])
        conf = float(det.conf[0])
        label = model.names.get(cls, "?")
        fp_key = CLASS_TO_FOOTPRINT.get(label, "Light_Motor")

        color = (100, 100, 100)
        if in_zone_poly is not None and len(in_zone_poly) and point_in_poly((cx_px, cy_px), in_zone_poly):
            incoming += 1; color = (0, 255, 0)
            if geo is not None:
                bev_pt = geo.apply_bev_warp(np.array([cx_px, cy_px], dtype=np.float32))
                if bev_pt is not None:
                    geo.inject_footprint(bev_pt, fp_key, canvas="incoming")
        elif "outgoing" in zones and zones["outgoing"] and point_in_poly((cx_px, cy_px), zones["outgoing"]):
            outgoing += 1; color = (0, 165, 255)
        elif exit_zone_poly is not None and len(exit_zone_poly) and point_in_poly((cx_px, cy_px), exit_zone_poly):
            exit_c += 1; color = (0, 0, 255)

        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(annotated, f"{label} {conf:.1f}", (int(x1), int(y1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

    if geo is not None and in_zone_poly is not None and len(in_zone_poly) >= 3:
        zone_area = cv2.contourArea(in_zone_poly) or 1
        filled_pixels = int(np.count_nonzero(geo.incoming_canvas))
        canvas_h, canvas_w = geo.canvas_size
        canvas_area = canvas_h * canvas_w
        density = min((filled_pixels / canvas_area) * (canvas_area / zone_area) * 100, 100)
    elif in_zone_poly is not None and len(in_zone_poly) >= 3:
        roi_area = cv2.contourArea(in_zone_poly) or 1
        box_areas = sum(
            int((det.xyxy[0][2]-det.xyxy[0][0])*(det.xyxy[0][3]-det.xyxy[0][1]))
            for det in detections
            if point_in_poly((int((det.xyxy[0][0]+det.xyxy[0][2])/2), int(det.xyxy[0][3])), in_zone_poly)
        )
        density = min((box_areas / roi_area) * 100, 100)
    else:
        density = min((total / max((h * w) / 5000, 1)) * 100, 100)

    exit_density = 0
    if exit_zone_poly is not None and len(exit_zone_poly) >= 3:
        ea = cv2.contourArea(exit_zone_poly) or 1
        exit_box_areas = sum(
            int((det.xyxy[0][2]-det.xyxy[0][0])*(det.xyxy[0][3]-det.xyxy[0][1]))
            for det in detections
            if point_in_poly((int((det.xyxy[0][0]+det.xyxy[0][2])/2), int(det.xyxy[0][3])), exit_zone_poly)
        )
        exit_density = min((exit_box_areas / ea) * 100, 100)

    bev_ms = (time.perf_counter() - t_bev_start) * 1000

    cv2.rectangle(annotated, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(annotated, f"{lane_name} | {total}v | N={density:.0f}%",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, LANE_COLORS[lane_name], 1)

    return {"annotated": annotated, "density": density, "exit_density": exit_density,
            "total": total, "incoming": incoming, "bev_ms": bev_ms}


def process_box(model, image_path):
    """Process the 5th camera intersection image."""
    img = cv2.imread(image_path)
    if img is None:
        blank = np.zeros((200, 320, 3), dtype=np.uint8)
        cv2.putText(blank, "NO BOX IMAGE", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return {"annotated": blank, "box_density": 0, "count": 0}

    results = model(img, verbose=False, conf=0.35)
    dets = results[0].boxes if results else []
    count = len(dets)
    h, w = img.shape[:2]
    density = min((count / max((h * w) / 3000, 1)) * 100, 100)

    ann = img.copy()
    for d in dets:
        x1, y1, x2, y2 = d.xyxy[0].cpu().numpy()
        cv2.rectangle(ann, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

    cv2.rectangle(ann, (0, 0), (w, 28), (0, 0, 0), -1)
    cv2.putText(ann, f"GOD'S EYE | V={count} | Box={density:.0f}%",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 200, 255), 1)
    return {"annotated": ann, "box_density": density, "count": count}


def draw_engine_panel(state, pw, ph):
    """Draw the central engine status panel."""
    p = np.zeros((ph, pw, 3), dtype=np.uint8)
    y = 28
    cv2.putText(p, "NORTHERN BLADES V6.0", (12, y), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 200, 255), 2)
    y += 20
    cv2.putText(p, "T-8 Batch Dispatcher", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1)

    # State
    y += 32
    s = state.get("state", "IDLE")
    sc = STATE_COLORS.get(s, (255, 255, 255))
    cv2.putText(p, f"STATE: {s}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, sc, 2)

    # Active Green
    y += 28
    active = state.get("active_green")
    timer = state.get("green_timer", 0)
    total_g = state.get("total_green_elapsed", 0)
    exts = state.get("extension_count", 0)
    if active:
        cv2.putText(p, f"GREEN: {active}", (12, y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 2)
        y += 22
        cv2.putText(p, f"Timer:{timer}s Total:{total_g}s Ext:{exts}", (12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1)

        # Timer bar
        y += 10
        bar_w = pw - 24
        if total_g > 0:
            fill = max(0, min(int(bar_w * (timer / max(total_g + timer, 1))), bar_w))
        else:
            fill = bar_w
        cv2.rectangle(p, (12, y), (12 + bar_w, y + 12), (40, 40, 40), -1)
        cv2.rectangle(p, (12, y), (12 + fill, y + 12), (0, 255, 0), -1)
    else:
        cv2.putText(p, "ALL RED", (12, y), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2)

    # Box density gauge
    y += 30
    bd = state.get("box_density", 0)
    bc = (0, 255, 0) if bd < 75 else (0, 165, 255) if bd < 95 else (0, 0, 255)
    cv2.putText(p, f"BOX: {bd:.0f}%", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bc, 2)
    # Gauge
    y += 8
    gw = pw - 24
    cv2.rectangle(p, (12, y), (12 + gw, y + 10), (40, 40, 40), -1)
    fill = int(gw * bd / 100)
    cv2.rectangle(p, (12, y), (12 + fill, y + 10), bc, -1)
    # Threshold markers
    m75 = int(gw * 0.75)
    m95 = int(gw * 0.95)
    cv2.line(p, (12 + m75, y), (12 + m75, y + 10), (0, 255, 255), 1)
    cv2.line(p, (12 + m95, y), (12 + m95, y + 10), (0, 0, 255), 1)
    y += 15
    cv2.putText(p, "75%", (12 + m75 - 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 255, 255), 1)
    cv2.putText(p, "95%", (12 + m95 - 10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 255), 1)

    cam_ok = state.get("box_camera_ok", True)
    y += 15
    cv2.putText(p, f"5th Cam: {'ONLINE' if cam_ok else 'DEGRADED'}",
                (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 0) if cam_ok else (0, 0, 255), 1)

    # Leaderboard
    y += 28
    cv2.putText(p, "LANE    N%   T(s)   P=NxT", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (90, 90, 90), 1)
    y += 3
    cv2.line(p, (12, y), (pw - 12, y), (50, 50, 50), 1)

    lanes = state.get("lanes", {})
    for name in ["North", "South", "East", "West"]:
        data = lanes.get(name, {})
        y += 18
        N = data.get("N", 0)
        T = data.get("T", 0)
        P = N * T
        is_active = (name == active)
        color = (0, 255, 0) if is_active else (160, 160, 160)
        marker = ">" if is_active else " "
        exit_d = data.get("exit", 0)
        exit_warn = " JAM!" if exit_d > 85 else ""
        cv2.putText(p, f"{marker}{name:5s} {N:5.0f} {T:5.0f}  {P:7.0f}{exit_warn}",
                    (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    # Status message
    y += 28
    msg = state.get("system_health", {}).get("status_message", "")
    for i in range(0, len(msg), 42):
        chunk = msg[i:i + 42]
        cv2.putText(p, chunk, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 180, 220), 1)
        y += 14

    # Next green
    nxt = state.get("next_green")
    if nxt:
        y += 8
        cv2.putText(p, f"NEXT: {nxt}", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    return p


# ══════════════════════════════════════════════════════════════════
#  MAIN DEMO LOOP
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Northern Blades V6.0 End-to-End Demo")
    parser.add_argument("--fps", type=int, default=1, help="Processing rate per lane")
    parser.add_argument("--save", type=str, default=None, help="Save dashboard video")
    parser.add_argument("--no-display", action="store_true", help="Headless mode")
    args = parser.parse_args()

    model = load_model()
    roi_config = load_rois()

    # Open videos
    caps = {}
    fps_map = {}
    for lane, path in LANE_VIDEOS.items():
        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                print(f"[VIDEO] {lane}: {n} frames @ {fps:.0f}fps")
                caps[lane] = cap
                fps_map[lane] = fps

    if not caps:
        print("[ERROR] No videos found!"); sys.exit(1)

    # Process box image once
    box_ann = None
    if os.path.exists(BOX_IMAGE):
        br = process_box(model, BOX_IMAGE)
        box_ann = br["annotated"]
        print(f"[BOX] {br['count']} vehicles, density={br['box_density']:.1f}%")
        try:
            requests.post(f"{BACKEND_URL}/api/box",
                         json={"box_density": br["box_density"], "confidence": 0.95}, timeout=3)
        except Exception as e:
            print(f"[WARN] Cannot reach backend: {e}")

    # Dashboard layout
    cell_w, cell_h = 480, 270
    panel_w = 320
    dash_w = cell_w * 2 + panel_w
    box_strip_h = 140
    dash_h = cell_h * 2

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, args.fps, (dash_w, dash_h))
        print(f"[SAVE] → {args.save}")

    positions = {"North": (0, 0), "South": (0, cell_h),
                 "East": (cell_w + panel_w, 0), "West": (cell_w + panel_w, cell_h)}

    interval = 1.0 / args.fps
    frame_num = 0
    dashboard = None

    print(f"\n{'='*60}")
    print(f"  V6.0 DEMO — {len(caps)} lanes | Press 'q' to quit")
    print(f"{'='*60}\n")

    lane_stats = {}
    last_inference_time = {}
    engine_state = {"state": "IDLE", "active_green": None}

    try:
        while True:
            t0 = time.time()
            frame_num += 1
            tick_yolo_ms, tick_bev_ms = 0.0, 0.0

            # ── Get engine state (timed) ──────────────────────────
            t_eng_start = time.perf_counter()
            try:
                r = requests.get(f"{BACKEND_URL}/api/state", timeout=0.2)
                engine_state = r.json()
            except Exception:
                engine_state["state"] = "OFFLINE"
            engine_ms = (time.perf_counter() - t_eng_start) * 1000

            # ── Step 1: Grab all lane frames (no decode yet) ──────────
            raw_frames = {}
            lane_order = list(caps.keys())
            for lane, cap in caps.items():
                video_fps = fps_map.get(lane, 30.0)
                frames_to_skip = max(1, int(video_fps / args.fps))
                grabbed = 0
                while grabbed < frames_to_skip - 1:
                    ret = cap.grab()   # lightning fast, no decode
                    if not ret:        # hit end of video
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        break
                    grabbed += 1

                ret, frame = cap.read()
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                if ret:
                    raw_frames[lane] = frame

            # ── Step 2: SENTRY MODE FILTER & YOLO BATCH INFERENCE ─────
            active_lanes = []
            batch_frames_list = []
            
            for l in lane_order:
                if l not in raw_frames: continue
                # Sentry Mode logic
                is_green = (l == engine_state.get("active_green"))
                is_yellow = (engine_state.get("state") == "YELLOW")
                # 1 FPS for Green/Yellow, 0.2 FPS (5s) for Red
                target_interval = 1.0 if (is_green or is_yellow) else 5.0
                
                if t0 - last_inference_time.get(l, 0) >= target_interval:
                    active_lanes.append(l)
                    batch_frames_list.append(raw_frames[l])
                    last_inference_time[l] = t0

            t_yolo_start = time.perf_counter()
            batch_results = model(batch_frames_list, verbose=False, conf=0.35) if batch_frames_list else []
            tick_yolo_ms = (time.perf_counter() - t_yolo_start) * 1000

            # ── Step 3: Per-lane BEV density + annotation ─────────────
            for i, lane in enumerate(active_lanes):
                result = batch_results[i] if i < len(batch_results) else None
                stats = process_frame_from_results(
                    model, raw_frames[lane], lane, roi_config, result, geo=_geo_engine
                )
                lane_stats[lane] = stats
                tick_bev_ms += stats.get("bev_ms", 0)

                # Send telemetry (non-destructive)
                try:
                    _, buffer = cv2.imencode('.jpg', stats["annotated"], [cv2.IMWRITE_JPEG_QUALITY, 50])
                    frame_b64 = base64.b64encode(buffer).decode('utf-8')

                    requests.post(f"{BACKEND_URL}/api/telemetry", json={
                        "lane": lane,
                        "primary": stats["density"],
                        "spill": 0,
                        "exit": stats["exit_density"],
                        "velocity": 30,
                        "frame_b64": frame_b64
                    }, timeout=2)
                except Exception:
                    pass

            # Push latency telemetry to backend for dashboard display
            try:
                requests.post(f"{BACKEND_URL}/api/latency", json={
                    "yolo_ms":   round(tick_yolo_ms, 1),
                    "bev_ms":    round(tick_bev_ms,  1),
                    "engine_ms": round(engine_ms, 1),
                }, timeout=1)
            except Exception:
                pass

            # ── Build dashboard ───────────────────────────────────
            dashboard = np.zeros((dash_h, dash_w, 3), dtype=np.uint8)

            for lane, (x, y) in positions.items():
                if lane in lane_stats:
                    resized = cv2.resize(lane_stats[lane]["annotated"], (cell_w, cell_h))
                    dashboard[y:y + cell_h, x:x + cell_w] = resized

            # Center panel
            panel_h = dash_h - box_strip_h
            panel = draw_engine_panel(engine_state, panel_w, panel_h)
            dashboard[0:panel_h, cell_w:cell_w + panel_w] = panel

            # Box view strip
            if box_ann is not None:
                br = cv2.resize(box_ann, (panel_w, box_strip_h))
                dashboard[panel_h:dash_h, cell_w:cell_w + panel_w] = br

            # Frame label
            cv2.putText(dashboard, f"F:{frame_num}", (8, dash_h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (60, 60, 60), 1)

            if writer:
                writer.write(dashboard)

            if not args.no_display:
                cv2.imshow("Northern Blades V6.0", dashboard)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Console
            if frame_num % 3 == 0:
                act = engine_state.get("active_green", "None")
                st = engine_state.get("state", "?")
                tm = engine_state.get("green_timer", 0)
                stats_str = " | ".join(f"{l}:{s['density']:.0f}%" for l, s in lane_stats.items())
                print(f"[F{frame_num:3d}] {st:12s} Green={act or 'RED':5s} T={tm:3d}s | {stats_str} | "
                      f"YOLO:{tick_yolo_ms:.0f}ms BEV:{tick_bev_ms:.0f}ms Eng:{engine_ms:.0f}ms")

            elapsed = time.time() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)

    except KeyboardInterrupt:
        print("\n[DEMO] Stopped")
    finally:
        for c in caps.values():
            c.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    if dashboard is not None:
        out = os.path.join(ROOT_DIR, "v6_demo_final.png")
        cv2.imwrite(out, dashboard)
        print(f"[SAVED] {out}")

    print("[DEMO] Done!")


if __name__ == "__main__":
    main()

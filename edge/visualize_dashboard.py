"""
Northern Blades V5.5 — Full Visual Dashboard (ROI-Aware)
=========================================================
Renders a comprehensive visualization with:
  - 4 raw YOLO detection frames with ROI zone overlays (N/S/E/W)
  - 4 BEV Bitwise Canvases (per-zone occupancy maps)
  - Per-lane stats: vehicle count PER ZONE, density, P score, JAM status
  - Backend engine decision with reasoning

Usage:
    python edge/visualize_dashboard.py --no-display --save "dash.png"
"""

import argparse
import json
import time
import os
import sys
import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from geometry_engine import NorthernBladesGeometryEngine

MODEL_PATH = os.path.join(ROOT_DIR, "dataset", "best.pt")
ROI_CONFIG_PATH = os.path.join(SCRIPT_DIR, "roi_config.json")
DEFAULT_IMG = os.path.join(ROOT_DIR, "dataset", "image.png")

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
IMGSZ = 640

YOLO_TO_ENGINE_CLASS = {
    0: "Heavy_Motor", 1: "Light_Motor", 2: "Organic_Object",
    3: "Three_Wheeler", 4: "Two_Wheeler",
}

CLASS_COLORS = {
    "Heavy_Motor": (0, 0, 220), "Light_Motor": (0, 180, 0),
    "Three_Wheeler": (220, 180, 0), "Two_Wheeler": (220, 0, 220),
    "Organic_Object": (128, 128, 128),
}

LANE_COLORS = {
    "North": (0, 200, 255), "South": (255, 100, 100),
    "East": (100, 255, 100), "West": (100, 100, 255),
}

ZONE_COLORS = {
    "incoming": (0, 255, 0),
    "outgoing": (0, 165, 255),
    "exit": (0, 0, 255),
}


# ──────────────────────────────────────────────────────────────────
#  ROI UTILITIES
# ──────────────────────────────────────────────────────────────────

def load_roi_config():
    """Load ROI zones from roi_config.json."""
    if os.path.exists(ROI_CONFIG_PATH):
        with open(ROI_CONFIG_PATH, "r") as f:
            return json.load(f)
    return {}

def point_in_polygon(pt, polygon):
    """Check if a point (x, y) is inside a polygon using cv2.pointPolygonTest."""
    poly = np.array(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0

def classify_detection_by_roi(bbox, zones):
    """
    Classify a detection into incoming/outgoing/exit based on where its
    anchor point (bottom-center of bbox) falls within the ROI zones.

    Returns: "incoming", "outgoing", "exit", or "outside"
    """
    x1, y1, x2, y2 = bbox
    anchor_x = (x1 + x2) / 2.0
    anchor_y = y2  # Bottom of bbox = tire contact

    # Check zones in priority order
    for zone_name in ["incoming", "exit", "outgoing"]:
        if zone_name in zones:
            if point_in_polygon((anchor_x, anchor_y), zones[zone_name]):
                return zone_name

    return "outside"

def calculate_zone_area(polygon, image_shape):
    """Calculate area of a polygon zone in pixels."""
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return cv2.countNonZero(mask)

def draw_roi_overlay(frame, zones, alpha=0.2):
    """Draw semi-transparent ROI zones on the frame."""
    overlay = frame.copy()
    for zone_name, pts in zones.items():
        if pts:
            color = ZONE_COLORS.get(zone_name, (200, 200, 200))
            poly = np.array(pts, dtype=np.int32)
            cv2.fillPoly(overlay, [poly], color)
            cv2.polylines(frame, [poly], True, color, 2)

            # Zone label
            cx = int(np.mean([p[0] for p in pts]))
            cy = int(np.mean([p[1] for p in pts]))
            cv2.putText(frame, zone_name.upper(), (cx - 30, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame


# ──────────────────────────────────────────────────────────────────
#  LANE PROCESSING WITH ROI
# ──────────────────────────────────────────────────────────────────

def process_lane(model, frame, lane, zones=None):
    """Run YOLO + ROI-based density calculation for a single lane."""
    engine = NorthernBladesGeometryEngine(canvas_size=(512, 512))
    engine.set_global_homography(np.eye(3))

    # YOLO inference
    results = model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                    imgsz=IMGSZ, verbose=False)
    result = results[0]

    # Split detections by ROI zone
    zone_dets = {"incoming": [], "outgoing": [], "exit": [], "outside": []}
    class_counts = {}

    if result.boxes is not None:
        for box in result.boxes:
            cls_idx = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls_name = YOLO_TO_ENGINE_CLASS.get(cls_idx, "Organic_Object")
            det = {"bbox": [float(x1), float(y1), float(x2), float(y2)], "class_id": cls_name}
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

            if zones:
                zone = classify_detection_by_roi([float(x1), float(y1), float(x2), float(y2)], zones)
            else:
                # Fallback: split by midpoint
                midpoint = frame.shape[0] // 2
                zone = "incoming" if float(y2) > midpoint else "outgoing"

            zone_dets[zone].append(det)

    # Calculate per-zone density using the BEV engine
    zone_density = {}
    for zname in ["incoming", "outgoing", "exit"]:
        engine.reset_canvases()
        n = engine.process_detections(zone_dets[zname], direction="incoming")

        if zones and zname in zones:
            # Calculate density relative to zone area (not entire canvas)
            zone_area = calculate_zone_area(zones[zname], frame.shape)
            vehicle_area = cv2.countNonZero(engine.canvas_incoming)
            # Scale: BEV canvas is 512x512, but zone area is in image pixels
            # Use a reasonable metric: (vehicles_in_zone / zone_pixel_area) * 100
            pct = (vehicle_area / (512 * 512)) * 100.0
            # Better metric: use vehicle count * avg footprint vs zone area
            if zone_area > 0:
                avg_footprint = 45 * 20  # Light_Motor average
                estimated_occupancy = (n * avg_footprint) / zone_area * 100.0
                pct = min(estimated_occupancy, 100.0)
            else:
                pct = 0.0
        else:
            fluid = engine.process_fluid_mass()
            pct = fluid["incoming"]["percentage"]

        zone_density[zname] = {"count": n, "pct": round(pct, 1)}

    # Jam detection: exit zone > 70% = JAM
    exit_jammed = zone_density.get("exit", {}).get("pct", 0) > 70

    # YOLO annotated frame with ROI overlay
    annotated = result.plot(boxes=True, masks=True, conf=True)
    if zones:
        annotated = draw_roi_overlay(annotated, zones)

    # BEV canvas (colorized per zone)
    bev = np.zeros((512, 512, 3), dtype=np.uint8)
    for zname, color_ch in [("incoming", 1), ("outgoing", 2), ("exit", 0)]:
        eng_temp = NorthernBladesGeometryEngine(canvas_size=(512, 512))
        eng_temp.set_global_homography(np.eye(3))
        eng_temp.reset_canvases()
        eng_temp.process_detections(zone_dets[zname], direction="incoming")
        if color_ch == 0:  # Blue for exit
            bev[:, :, 0] = cv2.add(bev[:, :, 0], eng_temp.canvas_incoming)
        elif color_ch == 1:  # Green for incoming
            bev[:, :, 1] = cv2.add(bev[:, :, 1], eng_temp.canvas_incoming)
        else:  # Red for outgoing
            bev[:, :, 2] = cv2.add(bev[:, :, 2], eng_temp.canvas_incoming)

    total_in_roi = zone_density["incoming"]["count"] + zone_density["outgoing"]["count"] + zone_density["exit"]["count"]

    return {
        "annotated": annotated,
        "bev": bev,
        "incoming": zone_density["incoming"],
        "outgoing": zone_density["outgoing"],
        "exit_zone": zone_density["exit"],
        "exit_jammed": exit_jammed,
        "total": total_in_roi,
        "outside": len(zone_dets["outside"]),
        "class_counts": class_counts,
        "lane": lane,
        "yolo_result": result,
    }


def draw_stats_panel(lane_data, decision, panel_w=420, panel_h=720):
    """Draw the central stats panel with ROI-aware data."""
    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:] = (30, 30, 30)

    y = 30
    cv2.putText(panel, "NORTHERN BLADES V5.5", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 200), 2)
    y += 25
    cv2.putText(panel, "ROI-Aware Fluid Dynamics", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    y += 8
    cv2.line(panel, (10, y), (panel_w - 10, y), (80, 80, 80), 1)
    y += 22

    # Header
    cv2.putText(panel, "LANE  IN[v] OUT[v] EXIT[v] JAM?  P=NxT", (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    y += 3
    cv2.line(panel, (10, y), (panel_w - 10, y), (80, 80, 80), 1)
    y += 18

    wait_times = {"North": 45, "South": 120, "East": 30, "West": 90}
    p_scores = {}

    for lane in ["North", "South", "East", "West"]:
        d = lane_data[lane]
        T = wait_times[lane]
        N = d["incoming"]["pct"]
        P = N * T
        p_scores[lane] = P
        color = LANE_COLORS[lane]

        jam_str = "YES!" if d["exit_jammed"] else "no"
        jam_col = (0, 0, 255) if d["exit_jammed"] else (0, 200, 0)

        line = f"{lane:5s} {d['incoming']['count']:2d}({d['incoming']['pct']:4.0f}%) " \
               f"{d['outgoing']['count']:2d}({d['outgoing']['pct']:4.0f}%) " \
               f"{d['exit_zone']['count']:2d}({d['exit_zone']['pct']:4.0f}%)"
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)

        # Jam indicator
        cv2.putText(panel, jam_str, (310, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, jam_col, 1)

        # P score - block if jammed
        p_display = f"{P:.0f}" if not d["exit_jammed"] else "BLOCKED"
        p_col = color if not d["exit_jammed"] else (0, 0, 150)
        cv2.putText(panel, p_display, (355, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, p_col, 1)
        y += 20

    y += 5
    cv2.line(panel, (10, y), (panel_w - 10, y), (80, 80, 80), 1)
    y += 20

    # ROI Legend
    cv2.putText(panel, "ROI ZONES", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    y += 20
    for zname, desc in [("incoming", "Vehicles approaching"),
                         ("outgoing", "Vehicles leaving"),
                         ("exit", "Intersection exit (jam check)")]:
        col = ZONE_COLORS[zname]
        cv2.circle(panel, (25, y - 4), 6, col, -1)
        cv2.putText(panel, f" {zname.upper()}: {desc}", (35, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1)
        y += 16

    y += 10
    cv2.line(panel, (10, y), (panel_w - 10, y), (80, 80, 80), 1)
    y += 20

    # Formula
    cv2.putText(panel, "FORMULA: P = N x T", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    y += 18
    cv2.putText(panel, "N = Incoming zone density (%)", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1)
    y += 16
    cv2.putText(panel, "T = Wait time (seconds since red)", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1)
    y += 20

    # Veto Matrix
    cv2.putText(panel, "VETO PRIORITY MATRIX", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
    y += 18
    veto_items = [
        ("R0", "Exit JAM    -> Force P = 0 (BLOCKED)", (100, 100, 255)),
        ("R1", "Ambulance   -> Absolute Green", (100, 100, 255)),
        ("R2", "T > 180s    -> Mandatory Rotate", (100, 200, 255)),
        ("R3", "Normal      -> Highest P wins", (100, 255, 100)),
    ]
    for rank, desc, col in veto_items:
        cv2.putText(panel, f"  {rank}: {desc}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1)
        y += 15

    y += 10
    cv2.line(panel, (10, y), (panel_w - 10, y), (80, 80, 80), 1)
    y += 25

    # Decision
    winner = decision or "ALL RED"
    cv2.putText(panel, "ENGINE DECISION", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y += 32
    if decision:
        dec_color = LANE_COLORS.get(decision, (0, 255, 0))
        cv2.putText(panel, f"GREEN {winner}", (25, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, dec_color, 3)
        y += 25
        p_val = p_scores.get(decision, 0)
        cv2.putText(panel, f"P = {p_val:.0f} (Highest non-blocked)", (25, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, dec_color, 1)
    else:
        cv2.putText(panel, "ALL RED", (25, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
    y += 30

    # Class breakdown
    cv2.putText(panel, "VEHICLE CLASSES", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    y += 18
    all_counts = {}
    for lane in ["North", "South", "East", "West"]:
        for cls, cnt in lane_data[lane]["class_counts"].items():
            all_counts[cls] = all_counts.get(cls, 0) + cnt
    for cls_name, cnt in sorted(all_counts.items(), key=lambda x: -x[1]):
        col = CLASS_COLORS.get(cls_name, (200, 200, 200))
        cv2.putText(panel, f"  {cls_name}: {cnt}", (15, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
        y += 15

    return panel


def build_dashboard(lane_data, decision, save_path=None):
    """Build the full 2×2 + stats dashboard."""
    cell_w, cell_h = 360, 360
    bev_size = 256
    stats_w = 420
    total_h = cell_h * 2
    total_w = cell_w * 2 + bev_size * 2 + stats_w

    dashboard = np.zeros((total_h + 55, total_w, 3), dtype=np.uint8)
    dashboard[:] = (20, 20, 20)

    def place(img, x, y, w, h):
        resized = cv2.resize(img, (w, h))
        if len(resized.shape) == 2:
            resized = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
        dashboard[y:y+h, x:x+w] = resized

    positions = {
        "North": (0, 0), "East": (0, cell_h),
        "South": (cell_w + bev_size + stats_w, 0), "West": (cell_w + bev_size + stats_w, cell_h),
    }

    for lane, (base_x, base_y) in positions.items():
        d = lane_data[lane]
        col = LANE_COLORS[lane]

        if decision == lane:
            cv2.rectangle(dashboard, (base_x, base_y),
                          (base_x + cell_w + bev_size - 1, base_y + cell_h - 1), (0, 255, 0), 3)

        place(d["annotated"], base_x, base_y, cell_w, cell_h)

        # Label with zone stats
        cv2.rectangle(dashboard, (base_x, base_y), (base_x + cell_w, base_y + 35), (0, 0, 0), -1)
        jam_text = " JAM!" if d["exit_jammed"] else ""
        label = f"{lane} | {d['total']}v | In={d['incoming']['pct']:.0f}%{jam_text}"
        label_col = (0, 0, 255) if d["exit_jammed"] else col
        cv2.putText(dashboard, label, (base_x + 5, base_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, label_col, 1)
        cv2.putText(dashboard, f"Exit={d['exit_zone']['pct']:.0f}% | Out={d['outgoing']['pct']:.0f}% | Skip={d['outside']}",
                    (base_x + 5, base_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (150, 150, 150), 1)

        # BEV
        bev_x = base_x + cell_w
        place(d["bev"], bev_x, base_y, bev_size, cell_h)
        cv2.rectangle(dashboard, (bev_x, base_y), (bev_x + bev_size, base_y + 25), (0, 0, 0), -1)
        cv2.putText(dashboard, "BEV Canvas (ROI)", (bev_x + 5, base_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 200), 1)

        # BEV legend
        cv2.putText(dashboard, "G=In R=Out B=Exit", (bev_x + 5, base_y + cell_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)

    # Stats panel
    stats_x = cell_w + bev_size
    stats_panel = draw_stats_panel(lane_data, decision, stats_w, total_h)
    dashboard[0:total_h, stats_x:stats_x + stats_w] = stats_panel

    # Bottom banner
    by = total_h
    cv2.rectangle(dashboard, (0, by), (total_w, by + 55), (15, 15, 15), -1)
    total_v = sum(d["total"] for d in lane_data.values())
    cv2.putText(dashboard, f"Northern Blades V5.5 | ROI-Aware Fluid Dynamics | {total_v} vehicles in ROI zones",
                (15, by + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)
    cv2.putText(dashboard, f"Model: YOLOv11m-seg | Pipeline: Anchor + BEV + ROI Zones | {time.strftime('%H:%M:%S')}",
                (15, by + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)

    if save_path:
        cv2.imwrite(save_path, dashboard)
        print(f"[SAVED] {save_path}")

    return dashboard


def main():
    parser = argparse.ArgumentParser(description="Northern Blades — ROI-Aware Dashboard")
    parser.add_argument("--north", default=None)
    parser.add_argument("--south", default=None)
    parser.add_argument("--east", default=None)
    parser.add_argument("--west", default=None)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--save", default=os.path.join(ROOT_DIR, "dashboard_roi.png"))
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    print(f"[MODEL] Loading {args.model}...")
    model = YOLO(args.model)
    print(f"[MODEL] {model.task} | {model.names}")

    # Load ROI config
    roi_config = load_roi_config()
    print(f"[ROI] Loaded {len(roi_config)} lane configs from {ROI_CONFIG_PATH}")

    # Default sources from ROI config or fallback
    lane_sources = {}
    for lane in ["North", "South", "East", "West"]:
        arg_val = getattr(args, lane.lower())
        if arg_val:
            lane_sources[lane] = arg_val
        elif lane in roi_config:
            lane_sources[lane] = roi_config[lane].get("image", DEFAULT_IMG)
        else:
            lane_sources[lane] = DEFAULT_IMG

    # Process all lanes
    lane_data = {}
    for lane, src in lane_sources.items():
        print(f"[PROCESSING] {lane}: {os.path.basename(src)}...")
        frame = cv2.imread(src)
        if frame is None:
            print(f"  [WARN] Cannot read {src}")
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        zones = roi_config.get(lane, {}).get("zones", None)
        lane_data[lane] = process_lane(model, frame, lane, zones)
        d = lane_data[lane]
        jam_str = " *** JAM ***" if d["exit_jammed"] else ""
        print(f"  → In={d['incoming']['count']}v({d['incoming']['pct']:.0f}%) "
              f"| Out={d['outgoing']['count']}v({d['outgoing']['pct']:.0f}%) "
              f"| Exit={d['exit_zone']['count']}v({d['exit_zone']['pct']:.0f}%){jam_str} "
              f"| Outside={d['outside']}")

    # Compute decision locally (ROI-aware)
    wait_times = {"North": 45, "South": 120, "East": 30, "West": 90}
    scores = {}
    for lane, d in lane_data.items():
        if d["exit_jammed"]:
            scores[lane] = 0  # Rank 0: jammed exit → blocked
            print(f"  [VETO R0] {lane} EXIT JAMMED → P forced to 0")
        else:
            scores[lane] = d["incoming"]["pct"] * wait_times[lane]
    decision = max(scores, key=scores.get) if any(v > 0 for v in scores.values()) else None
    print(f"\n[DECISION] GREEN {decision} (P={scores.get(decision, 0):.0f})")

    # Also try posting to backend
    try:
        import urllib.request
        payload = {}
        for lane, d in lane_data.items():
            payload[lane] = {
                "N": round(d["incoming"]["pct"], 2),
                "T": wait_times[lane],
                "exit": round(d["exit_zone"]["pct"], 2),
            }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request("http://localhost:8000/api/override", data=data,
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=2)
        time.sleep(0.3)
        raw = urllib.request.urlopen("http://localhost:8000/", timeout=2).read().decode()
        backend_decision = json.loads(raw).get("active_green")
        if backend_decision:
            decision = backend_decision
            print(f"[BACKEND] Confirmed: GREEN {decision}")
    except Exception:
        pass

    # Build dashboard
    print(f"\n[RENDER] Building dashboard...")
    dashboard = build_dashboard(lane_data, decision, save_path=args.save)
    print(f"[DONE] Dashboard rendered")

    if not args.no_display:
        cv2.imshow("Northern Blades — ROI-Aware Dashboard", dashboard)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# Northern Blades V5.5: The Master Implementation Plan

## Context & Rationale
This document is the **single source of truth** for the entire Northern Blades architecture. It unifies and supersedes the three individual plans:
1. **V3.0 Geometry Engine** (`old_implementation_plan_yolosetup.md`) — Edge vision pipeline.
2. **V5.0 Fluid Dynamics Architecture** (`implementation_plan_greentime.md`) — Core math engine & safety systems.
3. **Auto-Calibration** (`auto_calibration_implementation_plan.md`) — Self-healing homography.

It also incorporates all architectural refinements discussed during the V5.5 evolution (Single-Point Anchor fix, Piecewise Homography, V2X Green Corridor, Acoustic Failsafe).

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    TIER 1: EDGE (Jetson Orin Nano)              │
│                                                                 │
│  ┌──────────────┐    ┌──────────────────┐   ┌───────────────┐  │
│  │ YOLOv11m-seg │───>│ geometry_engine   │──>│ MQTT Publisher │  │
│  │ (TensorRT    │    │ (Single-Point     │   │ (JSON Payload) │  │
│  │  FP16)       │    │  Anchor + BEV     │   └───────┬───────┘  │
│  └──────────────┘    │  Bitwise Canvas)  │           │          │
│                      └──────────────────┘            │          │
│  ┌──────────────────┐  ┌─────────────────┐           │          │
│  │ auto_calibrator  │  │ IMU + Optical   │           │          │
│  │ (CRON 4-hr       │  │ Flow Compensator│           │          │
│  │  CLAHE+ORB)      │  └─────────────────┘           │          │
│  └──────────────────┘                                │          │
│  ┌──────────────────┐                                │          │
│  │ Acoustic Siren   │ (I2S Mic Failsafe)             │          │
│  │ Detector (1.5kHz)│────────────────────────────────│          │
│  └──────────────────┘                                │          │
└──────────────────────────────────────────────────────┼──────────┘
                                                       │ MQTT
                                                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    TIER 2: CLOUD BACKEND (FastAPI)              │
│                                                                 │
│  ┌──────────────┐    ┌──────────────────┐   ┌───────────────┐  │
│  │ mqtt_handler  │───>│ engine.py         │──>│ WebSocket API │  │
│  │ (Subscriber)  │    │ P = N × T         │   │ (Live State)  │  │
│  └──────────────┘    │ Veto Matrix       │   └───────┬───────┘  │
│                      │ Accordion Tg      │           │          │
│  ┌──────────────┐    │ V2X GeoFence      │           │          │
│  │ roi_manager   │──>│                    │           │          │
│  └──────────────┘    └──────────────────┘            │          │
└──────────────────────────────────────────────────────┼──────────┘
                                                       │ WebSocket
                                                       ▼
┌─────────────────────────────────────────────────────────────────┐
│                    TIER 4: FRONTEND (Next.js)                   │
│  Live Intersection Visualizer + BEV Heatmap + Timer UX         │
└─────────────────────────────────────────────────────────────────┘
```

---

## Module 1: Edge Vision Pipeline (`geometry_engine.py`)
> *Source: `old_implementation_plan_yolosetup.md`, refined with Single-Point Anchor fix*

### V5.5 Refined Architecture (Supersedes V3.0)

The original V3.0 plan used Convex Hull + Centroid Slicing to extract a "Contact Patch." This approach has been **deprecated** due to:
- Jitter from flickering segmentation masks.
- Centroid shift on partially visible vehicles (camera frame cut-off).
- Incorrect slicing on tall vehicles (bus side-panels) vs. low vehicles (motorbikes).

#### The Single-Point Anchor Pipeline
1. **YOLOv11m-seg Inference** → Produces bounding boxes + segmentation masks + class IDs.
2. **Anchor Extraction:** `anchor = (bbox_center_x, bbox_ymax)` — the literal tire-to-asphalt point.
3. **Lens Undistortion:** `cv2.undistort(frame, K, D)` using pre-calibrated camera intrinsics.
4. **Piecewise Homography Warp:** The anchor point is warped through the correct zone-specific $H$ matrix (not a single global matrix). Zones are pre-defined for slopes, flat sections, and exits.
5. **Synthetic Footprint Injection:** A rigid rectangle (sized by class from the footprint dictionary) is drawn onto the Bitwise Canvas at the warped anchor point.
6. **Fluid Mass Calculation:** `cv2.countNonZero()` on the canvas → outputs `N` (0-100% road occupancy).

#### Core Functions
| Function | Purpose |
|---|---|
| `extract_anchor(bbox)` | Returns `(cx, ymax)` — replaces old `extract_contact_patch()` |
| `undistort_frame(frame, K, D)` | Removes lens barrel distortion before any math |
| `apply_bev_warp(anchor, H_zone)` | Warps single point through zone-specific $H$ matrix |
| `inject_footprint(bev_point, class_id)` | Draws rigid synthetic rectangle on the canvas |
| `filter_occlusions(boxes)` | IOU depth-check to drop "floating" occluded vehicles |
| `process_fluid_mass()` | `countNonZero()` → returns `N` percentage for each direction |

#### Files
- **[MODIFY]** [geometry_engine.py](file:///c:/traffic_optimizers/edge/geometry_engine.py) — Refactor to Single-Point Anchor architecture.

---

## Module 2: Core Evaluation Engine (`engine.py`)
> *Source: `implementation_plan_greentime.md`*

### Urgency Score
$$P = N \times T$$
- **$N$** = Fluid Mass (from Module 1).
- **$T$** = Seconds waiting (from SORT tracker timestamps).

### Veto Priority Matrix
| Rank | Trigger | Action |
|---|---|---|
| 0 | Exit Density > 95% | Force inbound $P = 0$ (Anti-Gridlock) |
| 1 | V2X Emergency Signal | Absolute Green override |
| 2 | Wait $T > 180s$ | Mandatory lane rotation (Anti-Starvation) |
| 3 | Normal | Highest $P$ wins Green |

### Accordion Fluid Discharge ($T_g$)
$$T_g = \left( \frac{\sum \text{True Mass}}{R_d \times (1 - \rho^k)} \right) + T_{lost}$$

| Parameter | Value | Purpose |
|---|---|---|
| $R_d$ | ~0.5 cars/sec | Base discharge rate |
| $\rho$ | 0-1.0 | Current density |
| $(1-\rho^k)$ | Accordion Scale | Compensates for compression wave startup |
| $T_{lost}$ | +3-5 seconds | Human reaction delay at red lights |
| Min-Green | 15-20 seconds | Prevents phase thrashing |
| Max-Green | 90-120 seconds | Prevents infinite holding |

#### Files
- **[EXISTS]** [engine.py](file:///c:/traffic_optimizers/backend/engine.py) — Core math is built.
- **[NEW]** `backend/roi_manager.py` — Dynamic ROI zone handler (planned but not yet built).

---

## Module 3: Self-Healing Auto-Calibration (`auto_calibrator.py`)
> *Source: `auto_calibration_implementation_plan.md`*

Runs as a CRON job every 4 hours, independent of the main inference loop.

### Pipeline
1. **Background Extraction:** `cv2.createBackgroundSubtractorMOG2()` over 5 minutes of footage → erases traffic, produces empty intersection image.
2. **Delhi Shadow Filter:** Convert to Grayscale → `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` → flattens sun/shadow artifacts.
3. **Feature Matching:** `cv2.ORB_create()` extracts 500-1000 keypoints from Golden Image and Current Image → `cv2.BFMatcher(NORM_HAMMING, crossCheck=True)`.
4. **Matrix Healing:** `cv2.findHomography(src, dst, RANSAC, 5.0)` computes $\Delta H$ → multiply: $H_{new} = H_{golden} \times \Delta H$ → overwrite config.

#### Files
- **[NEW]** [auto_calibrator.py](file:///c:/traffic_optimizers/edge/auto_calibrator.py) — Not yet built.

---

## Module 4: Anti-Fragile Edge Perception
> *Source: `implementation_plan_greentime.md`, Section 3*

### IMU Global Motion Compensation
- ₹500 INR IMU strapped to camera housing reads physical shake vectors.
- Dense Optical Flow vectors from the camera feed are subtracted by the IMU's measured vibration.
- Prevents monsoon wind → camera shake → false "Gridlock Veto" triggers.

### Dilemma Zone Safety Pulse ($T_{ext}$)
- If a high-velocity platoon is detected in the "too fast to stop, too far to clear" zone at light change, the system issues a **+3 second Safety Pulse**.
- The physical/simulated timer **freezes** (the "No-Regression Rule") — it never counts upward.

### Dynamic All-Red Buffer
- If the Centroid Tracker detects aggressive swerving or braking mid-intersection during a phase change, the All-Red clearance interval is extended by +2 seconds.

#### Files
- **[NEW]** `edge/imu_compensator.py` — IMU integration + optical flow subtraction.
- **[MODIFY]** [engine.py](file:///c:/traffic_optimizers/backend/engine.py) — Add Dilemma Zone and All-Red Buffer logic.

---

## Module 5: V2X Emergency Green Corridor
> *Source: Conversation discussions (not yet in any plan file)*

### Two-Phase Ambulance Override
| Phase | Distance | Action |
|---|---|---|
| A (Pre-Flush) | 500m | Cross-traffic truncated to Min-Green. Ambulance lane pulled to Green early to drain cars ahead. |
| B (Hard Lock) | 150m | Absolute Red on all crossing lanes. Infinite Green lock on ambulance lane until GPS exits intersection bbox. |

### Components
- **MQTT Broker:** HiveMQ Cloud (free tier) for real-time GPS pings.
- **V2X App:** Web simulator broadcasting `navigator.geolocation` + Route Array (next 3 waypoints) to MQTT topic `ambulance/location`.
- **GeoFence Engine:** 4 pre-defined "Approach Funnel" polygons (N/S/E/W, 500m each). Ray-casting (`Shapely.contains()`) snaps drifting GPS to the correct lane.
- **Acoustic Failsafe:** I2S microphone on the edge node listens for 1200-1500Hz siren wailing with **Doppler volume-gradient** detection (escalating amplitude = approaching, fading amplitude = receding).

#### Files
- **[MODIFY]** [mqtt_handler.py](file:///c:/traffic_optimizers/backend/mqtt_handler.py) — Add ambulance topic subscription + GeoFence logic.
- **[NEW]** `edge/siren_detector.py` — Acoustic failsafe script.

---

## Module 6: Piecewise Homography (Non-Planar Road Fix)
> *Source: Conversation discussions (not yet in any plan file)*

### Problem
A single global $H$ matrix assumes a perfectly flat road ($z=0$). Speed breakers, slopes, and flyovers violate this.

### Solution
- During calibration, define 4-point ROIs for **each localized plane** (e.g., North Slope, Flat Center, East Exit).
- Generate $H_{north}$, $H_{center}$, $H_{east}$, etc.
- When a vehicle's `ymax` anchor falls within a zone's pixel boundary, it is warped using that zone's specific $H$ matrix.

#### Files
- **[MODIFY]** [geometry_engine.py](file:///c:/traffic_optimizers/edge/geometry_engine.py) — Zone-aware homography lookup.
- **[NEW]** `edge/calibration_config.json` — Stores multiple $H$ matrices keyed by zone name.

---

## Verification Plan

### Automated Tests
| Test | Target | Command |
|---|---|---|
| Delhi Flaws Unit Tests | `engine.py` — Veto Matrix, Accordion, Starvation | `pytest backend/test_engine.py` |
| Double-Count Prevention | Bitwise canvas overlap | `pytest edge/test_geometry.py` |
| Shadow Rejection | CLAHE + ORB keypoint clustering | `pytest edge/test_calibrator.py` |
| Matrix Multiplication | $H_{golden} \times \Delta H$ shape integrity | `pytest edge/test_calibrator.py` |

### Manual Verification
1. **Edge Pipeline:** Run `geometry_engine.py` on sample footage → visually confirm BEV canvas shows rigid, non-jittering rectangles.
2. **Cloud Engine:** Start `uvicorn main:app --reload` + `python edge/simulator.py` → verify lights switch dynamically in the frontend.
3. **Auto-Calibration:** Digitally rotate test footage by 5° → run `auto_calibrator.py` → confirm matrix heals.
4. **V2X Corridor:** Inject fake ambulance GPS pings via MQTT → verify Phase A drain at 500m and Phase B hard lock at 150m in the frontend.

---

## Production Roadmap (Post-Hackathon)

Items identified but intentionally deferred for the demo:
- **Broken Down Vehicle Detection:** Velocity anomaly loop to detect centroid with $v=0$ across two Green phases → erase from density.
- **Perfect Symmetry Thrashing:** Platoon Momentum multiplier to prevent dead-heat cycling at saturated 4-way intersections.
- **Occlusion Eclipses:** Historical Volume Preservation using last-known trajectories when a bus blocks rear lanes.
- **Nighttime Headlight Whiteout:** Switch to `SimpleBlobDetector` for headlight-pair tracking at night.
- **Monsoon Reflection:** "Monsoon Mode" flag to bypass organic segmentation and fall back to rigid bbox extrusion.
- **Hardware Fail-Safe:** Dead Man's Switch — if Jetson Nano loses power, hardware relay snaps to pre-programmed 60s timer loop or flashing hazard state.
- **HIL Load Testing:** Verify MQTT latency remains < 50ms under 1,000-object tracking load.

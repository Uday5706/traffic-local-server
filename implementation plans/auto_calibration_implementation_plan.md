# Dynamic Auto-Calibration Implementation Plan

## Goal Description
The standard Homography ($H$) matrix used in the Northern Blades Geometry Engine is incredibly fragile. Physical shifts to the camera pole (due to wind, storms, or maintenance) will instantly invalidate the Bird's-Eye View perspective. Furthermore, visual shifts (due to the movement of the sun and shadows) can confuse automated recalibration attempts.

This plan details the implementation of a computationally lightweight, fully automated "Self-Healing" pipeline. The script will use ORB feature matching combined with CLAHE (Contrast Limited Adaptive Histogram Equalization) to correct physical camera shifts while neutralizing dynamic shadow artifacts, ensuring the $H$ matrix remains perpetually accurate without human intervention.

## User Review Required
> [!IMPORTANT]
> Please review this implementation plan for the `auto_calibrator.py` script. Confirm if the 4-hour execution interval and background extraction logic align fully with the hardware constraints of the Jetson Orin Nano edge devices.

## Proposed Changes

### Edge Analytics Module

#### [NEW] `c:\traffic_optimizers\edge\auto_calibrator.py`

This script will run periodically (e.g., via a standard `cron` job every 4 hours) independently of the main inference loop.

**Core Functions:**
- `capture_background(video_source, duration_minutes=5)`: Captures a short window of footage and applies `cv2.createBackgroundSubtractorMOG2()`. This erases moving traffic and outputs a perfectly "empty" composite image of the intersection.
- `apply_delhi_filter(image)`: The shadow-neutralization step.
  - Converts the BGR image to `cv2.COLOR_BGR2GRAY`.
  - Applies `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` to flatten out harsh sun/shadow lines while enhancing the physical asphalt textures.
- `extract_and_match_features(golden_img, current_img)`:
  - Uses `cv2.ORB_create()` to find the strongest 500-1000 keypoints (cracks, curbs, markings).
  - Uses `cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)` to map the keypoints from the Golden Image to the Current Image.
- `calculate_correction_matrix(src_pts, dst_pts)`:
  - Runs `cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)` to find the geometric shift ($\Delta H$) between the two images.
- `heal_geometry_engine(delta_h, golden_h)`: Matrix multiplies the new Correction Matrix ($\Delta H$) by the Original Matrix ($H_{golden}$) to obtain the new, healed $H$ matrix. It then overwrites the configuration file used by [geometry_engine.py](file:///c:/traffic_optimizers/edge/geometry_engine.py).

## Verification Plan

### Automated Tests
1. **Shadow Rejection Validation:** Feed a Golden Image taken at noon and a Current Image taken at 4 PM (with heavy shadows) into the `apply_delhi_filter()` and `extract_and_match_features()` pipeline. Assert that the ORB keypoints strictly cluster on physical features (curbs, lines) rather than shadow boundaries.
2. **Matrix Multiplication Test:** Provide a hardcoded $H_{golden}$ and a known translation ($\Delta H$). Assert that the `heal_geometry_engine` function correctly outputs the multiplied matrix without shape mismatches.

### Manual Verification
- Simulate a camera bump by digitally translating/rotating the 4-hour test footage by several pixels.
- Run `auto_calibrator.py` and print the resulting shifted matrix.
- Launch [geometry_engine.py](file:///c:/traffic_optimizers/edge/geometry_engine.py) using the new matrix and visually verify via `cv2.imshow()` that the contact patches are perfectly projected onto the road lanes without skipping boundaries.

# Building the Northern Blades V3.0 Geometry Engine

The Northern Blades V3.0 Geometry Engine is a high-precision, edge-optimized traffic density calculator. It turns standard 2D traffic cameras into 3D Bird's-Eye View (BEV) Mass Simulators without physically warping the actual video feed. By relying purely on Mathematical Vertex-Warping and Bitwise Array Physics, it guarantees zero image-stretching artifacts, total immunity to perspective scaling, and real-time execution speeds (~55ms per frame).

## User Review Required
No breaking changes are proposed to the existing infrastructure. We are building a brand-new Python module to process the YOLOv11 output before sending it to the existing Turn-Based Simulator or API router. Please review the algorithmic flow to ensure it aligns perfectly with the "Manifesto" we designed.

## Proposed Changes
We will create a standalone physics engine script that processes generic YOLO outputs into "True Fluid Mass" metrics.

### Edge Analytics Module
#### [NEW] [c:\traffic_optimizers\edge\geometry_engine.py](file:///c:/traffic_optimizers/edge/geometry_engine.py)
This module will serve as the core mathematical backend. It will operate completely independently from the camera feed after the YOLO inference step.

**Core Functions:**
- `process_frame(image, model)`: The master function that runs YOLOv11m-seg inference and passes the data through the physics pipeline.
- [extract_contact_patch(mask_points)](file:///c:/traffic_optimizers/edge/geometry_engine.py#29-53): Computes the `cv2.convexHull()` of the segmentation mask and slices the bottom 50% (where `Y > Centroid`). This guarantees we only warp the tires/bumpers touching the asphalt, not the roof or cargo.
- `filter_occlusions(boxes)`: Runs Intersection Over Union (IOU) checks. If a `Two_Wheeler` bounding box is significantly inside a larger `Heavy_Motor` box AND its bottom `Y` is higher than the bus's bottom `Y`, it is flagged as "Depth Occluded" (a floating box) and dropped to prevent Homography teleportation.
- [apply_bev_warp(patch_points, H_matrix)](file:///c:/traffic_optimizers/edge/geometry_engine.py#54-62): Applies a pre-calibrated Homography Matrix ($H$) strictly to the $(x, y)$ coordinate vertices, instantly teleporting them onto a 2D Top-Down map.
- `calculate_synthetic_extrusion(warped_patch, class_id)`:
  - Runs `cv2.minAreaRect()` on the warped patch to explicitly determine the Width, Length, and Angle (Orientation Discriminator).
  - Uses the Aspect Ratio to distinguish if a car is sideways or head-on.
  - Generates a mathematically perfect, extruded footprint (e.g., 4.5m Length) along the Normal Vector.
  - *Exception*: Extrusion is bypassed for `Heavy_Motor` classes to respect the natural curves of articulated trucks; instead, the pristine, warped base footprint is retained as-is.
- `calculate_fluid_mass(footprints, canvas_size)`: The "Anti-Ghost" Bitwise Canvas. Creates an empty 0-matrix. Draws every footprint polygon onto it using `cv2.fillPoly(color=255)`. Calculates the absolute physical road occupancy by running `cv2.countNonZero()`.

## Verification Plan

### Automated Tests
1. **Mock Homography Injection:** Run [geometry_engine.py](file:///c:/traffic_optimizers/edge/geometry_engine.py) on the sample `image.png` using a hardcoded, generic 4-point ROI perspective matrix to simulate a Bird's-Eye View map.
2. **Double-Count Prevention:** Verify that overlapping vehicles (e.g., a massive truck covering small bikes) do not increase the Area count beyond 100% capacity due to the bitwise canvas algorithm.
3. **Sideways vs Head-on Validation:** Verify that a vehicle turned diagonally sideways correctly triggers the `cv2.minAreaRect()` normal vector rule and does not warp into a "Sideways Square monster."

### Manual Verification
- Render the final 2D BEV Canvas (`cv2.imshow()`) to visually confirm that the resulting shapes represent geometrically organized, top-down boxes rather than distorted, stretched pixel-smears.

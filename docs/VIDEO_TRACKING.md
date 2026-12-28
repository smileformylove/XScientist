# Track visual features in verified video frames

Install `xscientist[video-tracking]` for this optional CPU operation. Use a
single asset, stream and region with increasing sampled presentation times.
Verify each artifact against its frame reference before decoding it. Pass
2–64 same-size Pillow RGB images, 24–768 pixels on each side. The operation
runs offline. It never writes the frames or downloads a detector.

```python
from xscientist.video_tracking import track_video_target

track = track_video_target(
    images,
    timestamps,
    box={"x": 0.25, "y": 0.3, "width": 0.2, "height": 0.25},
)
for row in track["frames"]:
    if row["status"] == "tracked" and row["confidence"] >= 0.5:
        print(row["timestamp_seconds"], row["box"], row["relative_motion"])
```

An explicit box selects a target in the first image. Coordinates are
fractions of that image or crop. Intersecting pixels are included and both
sides must span at least six pixels. The box translates at fixed size.
If tracking fails or the box leaves the frame, the trajectory ends.

Omit `box` to select a compact group of points moving relative to the
background. This mode examines successive pairs for a suitable seed.
It can return no track, even when the background pan is clear. It can
also pick an unrelated subject. Inspect the proposed region against the
query before drawing conclusions.

## Read the track receipt

The `xscientist.video-target-track.v1` result contains one row per frame.

* `timestamp_seconds` and `pixel_hash` bind the row to the supplied time
  and SHA-256 digest of the decoded RGB bytes in row-major order. Keep the
  original evidence IDs and encoded artifact hashes alongside this result.
  The receipt alone cannot establish the provenance of the supplied pixels.
* `seed` begins a trajectory. Only a `tracked` row links to its predecessor.
  Treat `lost`, `cut` and `unavailable` as unknown motion. Never join different
  `track_id` values or cross `break_before`. After a break automatic selection
  can start a new trajectory. The same identity is never inferred across it.
* `camera_motion` and `relative_motion` are translation magnitudes divided
  by the image diagonal per pair. The second measures the residual after
  subtracting estimated background translation outside the target. A missing
  background estimate leaves the residual null. For speed, divide by elapsed
  seconds only on a valid adjacent pair.
* `target_inliers` and `camera_inliers` count supporting feature matches.
  `confidence` combines the target inlier fraction with a penalty for changes
  in appearance. This heuristic has no probabilistic interpretation.
  `moving_pairs` counts residuals of at least 0.01 with confidence of at
  least 0.5. Check the separate `tracked_pairs` count for coverage.
* `track_hash` commits to the remaining fields using canonical JSON,
  including the input box, image dimensions, OpenCV and NumPy versions.
  Use the same runtime and image decoding for replay. Different native
  kernels can give different subpixel estimates.

The tracker checks sparse Lucas–Kanade flow in both directions and
requires spatially dispersed support for background translation. The
cut flag is a candidate break based on a large image change and a failed
motion fit. Fast pans, illumination changes and long sampling gaps can
produce false breaks. Zoom, rotation, parallax, deforming targets and
featureless regions can defeat the translation estimate. Use tracking
as supporting evidence for a proposed event boundary. It does not label
actions or establish what happened between sampled frames.

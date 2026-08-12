# Unified data contracts

HybridSfM uses validated PyTorch tensors as its in-memory interchange format.
Extractors and matchers may use NumPy, OpenCV, or third-party dictionaries
internally, but they must convert their outputs at module boundaries.

## Coordinate and shape conventions

| Value | Shape | Dtype | Convention |
|---|---:|---|---|
| Image size | `[2]` | integer | `(width, height)` |
| Keypoints | `[N, 2]` | `float32` | original-image pixel `(x, y)` coordinates |
| Descriptors | `[N, D]` | `float32` | one descriptor per row |
| Detector scores | `[N]` | `float32` | larger means more confident |
| Scales | `[N]` | `float32` | optional, measured in pixels |
| Orientations | `[N]` | `float32` | optional, measured in radians |
| Match indices | `[M, 2]` | `int64` | `(keypoint index in image 0, image 1)` |
| Match scores | `[M]` | `float32` | larger means more confident |
| Inlier mask | `[M]` | `bool` | aligned with tentative matches |
| Two-view model | `[3, 3]` | `float64` | essential, fundamental, or homography |
| Geometric errors | `[M]` | `float64` | aligned with tentative matches |

No batch dimension is stored in the shared objects. `FeatureSet.as_lightglue_input()`
adds the batch dimension and maps `orientations` to LightGlue's `oris` key.

## Pipeline objects

`ImageRecord` gives every image a stable integer identity. `ImagePair` is ordered:
the first column of every `MatchSet.indices` refers to `image_id0`, and the second
column refers to `image_id1`.

`FeatureSet` is the only valid extractor output. Both SIFT and SuperPoint must emit
keypoints in the original image frame even if inference uses a resized image.

`MatchSet` contains tentative descriptor/model matches only. It must not silently
drop geometric outliers. `MatchSet.validate_against()` checks image identity and
index bounds.

`GeometricVerification` stores the RANSAC model, an inlier mask, and one error per
tentative match. Its `inlier_matches` property returns the filtered `MatchSet`
without losing the original candidate set.

## Boundary conversions

- Use `FeatureSet.as_lightglue_input()` before invoking LightGlue.
- Use `FeatureSet.as_numpy()` before invoking OpenCV, SciPy, storage code, or
  PyCOLMAP.
- Keep matching scores and geometric errors separate: the former measures learned
  or descriptor confidence, while the latter measures geometric consistency.


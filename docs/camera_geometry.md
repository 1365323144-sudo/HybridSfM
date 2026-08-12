# Camera Geometry

The project uses the standard pinhole camera model. Image coordinates are pixels
with the origin at the upper-left corner, `x` increasing rightward and `y`
increasing downward.

For a 3D point `X_w` in world coordinates, a calibrated camera projects it as:

```text
X_c = R_cw (X_w - C_w)
x = K X_c / X_c.z
```

`R_cw` maps world coordinates into camera coordinates and `C_w` is the camera
center in world coordinates. The equivalent translation is `t_cw = -R_cw C_w`.

The EPFL/Strecha `.camera` reader accepts the camera rotation as stored in that
format and converts it to this world-to-camera convention. Reprojection error is
measured in pixels after the perspective divide.

Relative-pose recovery estimates an essential matrix from normalized image points.
The four pose candidates are resolved by the positive-depth check after
triangulation. Bundle adjustment refines registered camera poses and 3D points by
minimizing the same reprojection residual.

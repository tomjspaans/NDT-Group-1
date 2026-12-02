import numpy as np
from scipy.interpolate import griddata, RectBivariateSpline


def interpolate_bilinear(x_grid, y_grid, values_2d, query_x_2d, query_y_2d):
    """Performs 2D bilinear interpolation over valid (non-NaN) grid nodes."""
    valid = np.isfinite(values_2d)
    return griddata(
        points=np.column_stack((x_grid[valid], y_grid[valid])),
        values=values_2d[valid],
        xi=(query_x_2d, query_y_2d),
        method='linear'
    )


def interpolate_nurbs_bspline(x_grid, y_grid, values_2d, xq_1d, yq_1d, degree=3):
    """
    Evaluates a tensor-product B-Spline / NURBS surface (uniform weights w_ij = 1,
    degree p = 3) on a regular grid after filling localized NaN nodes.
    """
    valid = np.isfinite(values_2d)
    if not np.all(valid):
        filled_vals = griddata(
            points=np.column_stack((x_grid[valid], y_grid[valid])),
            values=values_2d[valid],
            xi=(x_grid, y_grid),
            method='nearest'
        )
    else:
        filled_vals = values_2d

    y_1d = y_grid[:, 0]
    x_1d = x_grid[0, :]
    spline = RectBivariateSpline(y_1d, x_1d, filled_vals, kx=degree, ky=degree, s=0)
    return spline(yq_1d, xq_1d)
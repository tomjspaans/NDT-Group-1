import numpy as np
import scipy.io as sio
from PIL import Image
import DIC.code.config as config


def load_dic_dataset():
    """Loads grid coordinates, strain matrices, and reference image from DIC_DIR."""
    pi = np.loadtxt(config.DIC_DIR / 'pi_00.txt')  # (8, 62) y-coordinates
    pj = np.loadtxt(config.DIC_DIR / 'pj_00.txt')  # (8, 62) x-coordinates

    strain_x_all = sio.loadmat(config.DIC_DIR / 'test_strain_x_all.mat')['strain_x_all']
    strain_y_all = sio.loadmat(config.DIC_DIR / 'test_strain_y_all.mat')['strain_y_all']
    ref_img = np.array(Image.open(config.DIC_DIR / 'reference_image.tif'))

    return pi, pj, strain_x_all, strain_y_all, ref_img


def compute_strain_midpoints(pi, pj):
    """Computes midpoint coordinates for finite-difference strain grids."""
    x_sx = 0.5 * (pj[:, :-1] + pj[:, 1:])
    y_sx = pi[:, :-1]

    x_sy = pj[:-1, :]
    y_sy = 0.5 * (pi[:-1, :] + pi[1:, :])
    return x_sx, y_sx, x_sy, y_sy


def create_query_grid(x_coords, y_coords):
    """Builds a 1-pixel resolution 1D and 2D meshgrid spanning the ROI."""
    xq_1d = np.arange(x_coords.min(), x_coords.max() + 1)
    yq_1d = np.arange(y_coords.min(), y_coords.max() + 1)
    grid_x, grid_y = np.meshgrid(xq_1d, yq_1d)
    return xq_1d, yq_1d, grid_x, grid_y


def get_gauge_bounding_box(pi, pj):
    """Converts physical strain gauge location [cm] into [xmin, xmax, ymin, ymax] pixels."""
    x0_px, x1_px = pj.min(), pj.max()
    y0_px, y1_px = pi.min(), pi.max()

    px_per_cm_x = (x1_px - x0_px) / config.SPECIMEN_LENGTH_CM
    px_per_cm_y = (y1_px - y0_px) / config.SPECIMEN_WIDTH_CM

    gx_center = x0_px + (config.GAUGE_CENTER_X_CM * px_per_cm_x)
    gy_center = y0_px + (config.GAUGE_CENTER_Y_CM * px_per_cm_y)

    half_x = config.GAUGE_HALF_WIDTH_X_CM * px_per_cm_x
    half_y = config.GAUGE_HALF_WIDTH_Y_CM * px_per_cm_y

    return [gx_center - half_x, gx_center + half_x, gy_center - half_y, gy_center + half_y]
from pathlib import Path
import numpy as np
import scipy.io as sio
from scipy.interpolate import griddata, RectBivariateSpline
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter
import matplotlib.pyplot as plt
from PIL import Image

# Automatically points to ...\NDT-Group-1\DIC regardless of terminal working directory
DIC_DIR = Path(__file__).resolve().parent

# ==========================================
# 0. DEFINE MATLAB 'PARULA' COLORMAP
# ==========================================
parula_colors = [
    [0.2422, 0.1504, 0.6603], [0.2504, 0.1650, 0.7076], [0.2578, 0.1818, 0.7511],
    [0.2647, 0.1978, 0.7952], [0.2706, 0.2147, 0.8364], [0.2751, 0.2342, 0.8710],
    [0.2783, 0.2559, 0.8991], [0.2803, 0.2782, 0.9221], [0.2813, 0.3006, 0.9414],
    [0.2810, 0.3228, 0.9579], [0.2795, 0.3447, 0.9717], [0.2760, 0.3667, 0.9829],
    [0.2699, 0.3892, 0.9906], [0.2602, 0.4123, 0.9952], [0.2440, 0.4358, 0.9988],
    [0.2206, 0.4603, 0.9973], [0.1963, 0.4847, 0.9892], [0.1834, 0.5074, 0.9798],
    [0.1786, 0.5289, 0.9682], [0.1764, 0.5499, 0.9520], [0.1687, 0.5703, 0.9359],
    [0.1540, 0.5902, 0.9218], [0.1460, 0.6091, 0.9079], [0.1380, 0.6276, 0.8973],
    [0.1248, 0.6459, 0.8883], [0.1113, 0.6635, 0.8763], [0.0952, 0.6798, 0.8598],
    [0.0689, 0.6948, 0.8394], [0.0297, 0.7082, 0.8163], [0.0036, 0.7203, 0.7917],
    [0.0067, 0.7312, 0.7660], [0.0433, 0.7411, 0.7394], [0.0964, 0.7500, 0.7120],
    [0.1408, 0.7584, 0.6842], [0.1717, 0.7670, 0.6554], [0.1938, 0.7758, 0.6251],
    [0.2161, 0.7843, 0.5923], [0.2470, 0.7918, 0.5567], [0.2906, 0.7973, 0.5188],
    [0.3406, 0.8008, 0.4789], [0.3909, 0.8029, 0.4354], [0.4456, 0.8024, 0.3909],
    [0.5044, 0.7993, 0.3480], [0.5616, 0.7942, 0.3045], [0.6174, 0.7876, 0.2612],
    [0.6720, 0.7793, 0.2227], [0.7242, 0.7698, 0.1910], [0.7738, 0.7598, 0.1646],
    [0.8203, 0.7498, 0.1535], [0.8634, 0.7406, 0.1596], [0.9035, 0.7330, 0.1774],
    [0.9393, 0.7288, 0.2100], [0.9728, 0.7298, 0.2394], [0.9956, 0.7434, 0.2371],
    [0.9970, 0.7659, 0.2199], [0.9952, 0.7893, 0.2028], [0.9892, 0.8136, 0.1885],
    [0.9786, 0.8386, 0.1766], [0.9676, 0.8639, 0.1643], [0.9610, 0.8890, 0.1537],
    [0.9597, 0.9135, 0.1423], [0.9628, 0.9373, 0.1265], [0.9691, 0.9606, 0.1064],
    [0.9769, 0.9839, 0.0805]
]
parula_cmap = LinearSegmentedColormap.from_list('parula', parula_colors)

# ==========================================
# 1. LOAD DATA FROM DIC FOLDER
# ==========================================
pi = np.loadtxt(DIC_DIR / 'pi_00.txt')  # Shape (8, 62) -> y-coordinates
pj = np.loadtxt(DIC_DIR / 'pj_00.txt')  # Shape (8, 62) -> x-coordinates

strain_x_all = sio.loadmat(DIC_DIR / 'test_strain_x_all.mat')['strain_x_all']  # Shape (8, 61, 5)
strain_y_all = sio.loadmat(DIC_DIR / 'test_strain_y_all.mat')['strain_y_all']  # Shape (7, 62, 5)
ref_img = np.array(Image.open(DIC_DIR / 'reference_image.bmp'))

# Midpoint coordinates for strain_x (8x61) and strain_y (7x62)
x_sx = 0.5 * (pj[:, :-1] + pj[:, 1:])
y_sx = pi[:, :-1]

x_sy = pj[:-1, :]
y_sy = 0.5 * (pi[:-1, :] + pi[1:, :])

# ==========================================
# 2. DEFINE 1-PX QUERY GRIDS & NURBS HELPER
# ==========================================
xq_x = np.arange(x_sx.min(), x_sx.max() + 1)
yq_x = np.arange(y_sx.min(), y_sx.max() + 1)
grid_x_sx, grid_y_sx = np.meshgrid(xq_x, yq_x)

def nurbs_bspline_interp(x_grid, y_grid, values_2d, xq_1d, yq_1d, degree=3):
    """
    Evaluates a tensor-product B-Spline / NURBS surface (uniform weights w_ij = 1,
    degree p = 3, per Srinivasan et al., 2005 Eq. 5) on a regular grid after
    filling localized NaN nodes via nearest-neighbor padding.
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

# ==========================================
# 3. STRAIN GAUGE PIXEL LOCATION (33 cm x 5 cm)
# ==========================================
length_cm, width_cm = 33.0, 5.0
x0_px, x1_px = pj.min(), pj.max()
y0_px, y1_px = pi.min(), pi.max()

px_per_cm_x = (x1_px - x0_px) / length_cm
px_per_cm_y = (y1_px - y0_px) / width_cm

gx_center = x0_px + (16.5 * px_per_cm_x) + (1.0 * px_per_cm_x)
gy_center = y0_px + (2.5 * px_per_cm_y)

half_box_x = 0.5 * px_per_cm_x
half_box_y = 0.25 * px_per_cm_y

gauge_box = [
    gx_center - half_box_x, gx_center + half_box_x,
    gy_center - half_box_y, gy_center + half_box_y
]

# ==========================================
# 4. INTERPOLATE (LINEAR vs NURBS) & SAVE IN DIC FOLDER
# ==========================================
vmin_x, vmax_x = 0.0, 0.002  # 0 to 2 x 10^-3
num_frames = strain_x_all.shape[2]

# Local strain gauge footprint averages
dic_sg_linear_exx = []
dic_sg_nurbs_exx  = []

# Full-grid (entire ROI) averages
dic_full_raw_exx    = []
dic_full_linear_exx = []
dic_full_nurbs_exx  = []

for k in range(num_frames):
    sx_k = strain_x_all[:, :, k]
    valid_x = np.isfinite(sx_k)

    # Method A: Bilinear Interpolation ('linear')
    interp_linear = griddata(
        points=np.column_stack((x_sx[valid_x], y_sx[valid_x])),
        values=sx_k[valid_x],
        xi=(grid_x_sx, grid_y_sx),
        method='linear'
    )

    # Method B: NURBS / B-Spline Surface Interpolation (degree p=3)
    interp_nurbs = nurbs_bspline_interp(x_sx, y_sx, sx_k, xq_x, yq_x, degree=3)

    # 1) Extract mean strain inside local strain gauge box
    mask_sg = (grid_x_sx >= gauge_box[0]) & (grid_x_sx <= gauge_box[1]) & \
              (grid_y_sx >= gauge_box[2]) & (grid_y_sx <= gauge_box[3])

    dic_sg_linear_exx.append(np.nanmean(interp_linear[mask_sg]))
    dic_sg_nurbs_exx.append(np.nanmean(interp_nurbs[mask_sg]))

    # 2) Extract full-grid (whole ROI) average strains
    dic_full_raw_exx.append(np.nanmean(sx_k))
    dic_full_linear_exx.append(np.nanmean(interp_linear))
    dic_full_nurbs_exx.append(np.nanmean(interp_nurbs))

    # Plot 3-panel full-field comparison and save directly to DIC folder
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True)

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, -3))
    ticks_x = np.linspace(0, 0.002, 11)

    axes[0].imshow(ref_img, cmap='gray')
    im0 = axes[0].pcolormesh(grid_x_sx, grid_y_sx, interp_linear, cmap=parula_cmap,
                             vmin=vmin_x, vmax=vmax_x, alpha=0.65, shading='auto')
    plt.colorbar(im0, ax=axes[0], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[0].set_title(rf'Level {k+1} - Bilinear Interpolation ($\varepsilon_{{xx}}$)')

    axes[1].imshow(ref_img, cmap='gray')
    im1 = axes[1].pcolormesh(grid_x_sx, grid_y_sx, interp_nurbs, cmap=parula_cmap,
                             vmin=vmin_x, vmax=vmax_x, alpha=0.65, shading='auto')
    plt.colorbar(im1, ax=axes[1], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[1].set_title(rf'Level {k+1} - NURBS / Cubic B-Spline Interpolation ($\varepsilon_{{xx}}$)')

    diff_map = (interp_nurbs - interp_linear) * 1e6
    axes[2].imshow(ref_img, cmap='gray')
    im2 = axes[2].pcolormesh(grid_x_sx, grid_y_sx, diff_map, cmap='coolwarm',
                             vmin=-200, vmax=200, alpha=0.75, shading='auto')
    plt.colorbar(im2, ax=axes[2], label=r'$\Delta \varepsilon_{xx}$ [$\mu\varepsilon$]')
    axes[2].set_title(rf'Level {k+1} - Difference (NURBS minus Linear) [$\mu\varepsilon$]')
    axes[2].set_xlabel('x [pixels]')

    for ax in axes:
        rect = plt.Rectangle((gauge_box[0], gauge_box[2]),
                             gauge_box[1] - gauge_box[0],
                             gauge_box[3] - gauge_box[2],
                             edgecolor='white', facecolor='none', linewidth=1.5)
        ax.add_patch(rect)
        ax.set_ylabel('y [pixels]')
        ax.set_ylim(1300, 600)

    plt.tight_layout()
    plt.savefig(DIC_DIR / f'DIC_Linear_vs_NURBS_Level_{k+1}.png', dpi=200)
    plt.close(fig)

# Convert all DIC series to microstrain [ue]
dic_sg_linear_exx   = np.array(dic_sg_linear_exx) * 1e6
dic_sg_nurbs_exx    = np.array(dic_sg_nurbs_exx) * 1e6
dic_full_raw_exx    = np.array(dic_full_raw_exx) * 1e6
dic_full_linear_exx = np.array(dic_full_linear_exx) * 1e6
dic_full_nurbs_exx  = np.array(dic_full_nurbs_exx) * 1e6

# ==========================================
# 5. PRINT TABLE & PLOT ALL CURVES IN ONE GRAPH
# ==========================================
sg_up  = np.array([0, 248, 470, 721, 990], dtype=float)
sg_btm = np.array([0, 324, 618, 944, 1293], dtype=float)
sg_avg = 0.5 * (sg_up + sg_btm)

print("\n=== STRAIN COMPARISON: LOCAL SG BOX vs. FULL GRID vs. STRAIN GAUGES [ue] ===")
print(f"{'Test':<6} | {'SG Lin':>8} | {'SG NURBS':>9} | {'Full Raw':>9} | {'Full Lin':>9} | {'Full NURBS':>10} | {'SG UP':>7} | {'SG BTM':>7} | {'SG Mean':>8}")
print("-" * 92)
for i in range(num_frames):
    print(f"Test {i+1:<1} | {dic_sg_linear_exx[i]:8.2f} | {dic_sg_nurbs_exx[i]:9.2f} | "
          f"{dic_full_raw_exx[i]:9.2f} | {dic_full_linear_exx[i]:9.2f} | {dic_full_nurbs_exx[i]:10.2f} | "
          f"{sg_up[i]:7.1f} | {sg_btm[i]:7.1f} | {sg_avg[i]:8.1f}")

levels = np.arange(1, num_frames + 1)

fig, ax = plt.subplots(figsize=(10.5, 6.2))

# Local SG-box DIC curves
ax.plot(levels, dic_sg_linear_exx,   'o-',  linewidth=2.0, markersize=6, color='tab:blue',   label=r'2D DIC (SG Box) - Linear [$\mu\varepsilon$]')
ax.plot(levels, dic_sg_nurbs_exx,    'd--', linewidth=2.0, markersize=6, color='tab:purple', label=r'2D DIC (SG Box) - NURBS [$\mu\varepsilon$]')

# Full-grid DIC curves
ax.plot(levels, dic_full_raw_exx,    'x-',  linewidth=2.2, markersize=7, color='tab:red',    label=r'2D DIC (Full Grid Raw) [$\mu\varepsilon$]')
ax.plot(levels, dic_full_nurbs_exx,  'p:',  linewidth=1.8, markersize=6, color='tab:brown',  label=r'2D DIC (Full Grid NURBS) [$\mu\varepsilon$]')

# Physical Strain Gauge curves
ax.plot(levels, sg_up,               's--', linewidth=1.8, markersize=6, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
ax.plot(levels, sg_btm,              '^--', linewidth=1.8, markersize=6, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
ax.plot(levels, sg_avg,              ':',   linewidth=2.0,               color='dimgray',    label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

# Annotate local SG Linear and Full Grid Raw values for quick reference
for x_val, y_sg, y_full in zip(levels, dic_sg_linear_exx, dic_full_raw_exx):
    ax.annotate(f"{y_sg:.0f}",   (x_val, y_sg),   textcoords="offset points", xytext=(0, 8),   ha='center', fontsize=8.5, color='tab:blue')
    ax.annotate(f"{y_full:.0f}", (x_val, y_full), textcoords="offset points", xytext=(0, -14), ha='center', fontsize=8.5, color='tab:red')

ax.axvspan(3.0, 4.0, color='yellow', alpha=0.2, label='Lighting Issue Window')

ax.set_xticks(levels)
ax.set_xticklabels([f'Test {i}' for i in levels])
ax.set_xlabel('Load Step / Captured Image')
ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
ax.set_title('2D DIC (Local SG Box vs. Full Grid; Linear vs. NURBS) vs. Strain Gauges')
ax.grid(True, linestyle=':', alpha=0.7)
ax.legend(loc='upper left', fontsize=8.5, ncol=2)
plt.tight_layout()

out_plot = DIC_DIR / 'DIC_All_Methods_Comparison.png'
plt.savefig(out_plot, dpi=200)
print(f"\nSaved combined comparison graph to: {out_plot}")
plt.show()
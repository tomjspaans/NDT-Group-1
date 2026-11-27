import numpy as np
import scipy.io as sio
from scipy.interpolate import griddata, RegularGridInterpolator
import matplotlib.pyplot as plt
from PIL import Image


# ==========================================
# 1. LOAD DATA & INSPECT DIMENSIONS
# ==========================================
# Load grid coordinates (adjust delimiter if comma-separated, e.g., delimiter=',')
pi = np.loadtxt('pi_00.txt')  # Typically row indices (y-coordinates in pixels)
pj = np.loadtxt('pj_00.txt')  # Typically column indices (x-coordinates in pixels)

# Load .mat files
sx_mat = sio.loadmat('test_strain_x_all.mat')
sy_mat = sio.loadmat('test_strain_y_all.mat')

# Print keys inside the .mat files to find the exact variable names
print("Keys in strain_x:", [k for k in sx_mat.keys() if not k.startswith('__')])
print("Keys in strain_y:", [k for k in sy_mat.keys() if not k.startswith('__')])

# Extract the strain arrays (REPLACE 'strain_x' and 'strain_y' with the printed key names!)
strain_x_all = sx_mat['strain_x_all']  
strain_y_all = sy_mat['strain_y_all']

print("pi shape:", pi.shape, "| min/max:", pi.min(), pi.max())
print("pj shape:", pj.shape, "| min/max:", pj.min(), pj.max())
ref_img = np.array(Image.open('test_00.bmp'))  # Update filename if needed

# Midpoint coordinates for strain_x (finite difference along columns -> 8x61)
x_sx = 0.5 * (pj[:, :-1] + pj[:, 1:])
y_sx = pi[:, :-1]

# Midpoint coordinates for strain_y (finite difference along rows -> 7x62)
x_sy = pj[:-1, :]
y_sy = 0.5 * (pi[:-1, :] + pi[1:, :])

# ==========================================
# 2. DEFINE INTERPOLATION GRIDS (1-PX RESOLUTION)
# ==========================================
# Query grid for strain_x
xq_x = np.arange(x_sx.min(), x_sx.max() + 1)
yq_x = np.arange(y_sx.min(), y_sx.max() + 1)
grid_x_sx, grid_y_sx = np.meshgrid(xq_x, yq_x)

# Query grid for strain_y
xq_y = np.arange(x_sy.min(), x_sy.max() + 1)
yq_y = np.arange(y_sy.min(), y_sy.max() + 1)
grid_x_sy, grid_y_sy = np.meshgrid(xq_y, yq_y)

# ==========================================
# 3. STRAIN GAUGE PIXEL LOCATION (33 cm x 5 cm SPECIMEN)
# ==========================================
length_cm = 33.0
width_cm  = 5.0

x0_px, x1_px = pj.min(), pj.max()  # 10.0 to 2450.0 px
y0_px, y1_px = pi.min(), pi.max()  # 820.0 to 1065.0 px

px_per_cm_x = (x1_px - x0_px) / length_cm  # ~73.94 px/cm
px_per_cm_y = (y1_px - y0_px) / width_cm   # ~49.00 px/cm

# Physical Strain Gauge center (16.5 cm + 1 box width alignment shift, 2.5 cm width)
gx_center = x0_px + (16.5 * px_per_cm_x) + (1.0 * px_per_cm_x)  # ~1304.0 px
gy_center = y0_px + (2.5 * px_per_cm_y)                          # ~942.5 px

half_box_x = 0.5 * px_per_cm_x   # ~37 px
half_box_y = 0.25 * px_per_cm_y  # ~12 px

gauge_box = [
    gx_center - half_box_x, gx_center + half_box_x,
    gy_center - half_box_y, gy_center + half_box_y
]

# ==========================================
# 4. INTERPOLATE & PLOT ALL 5 STRAIN LEVELS
# ==========================================
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter

# MATLAB 'parula' colormap approximation
parula_colors = [
    [0.2422, 0.1504, 0.6603],
    [0.2504, 0.1650, 0.7076],
    [0.2578, 0.1818, 0.7511],
    [0.2647, 0.1978, 0.7952],
    [0.2706, 0.2147, 0.8364],
    [0.2751, 0.2342, 0.8710],
    [0.2783, 0.2559, 0.8991],
    [0.2803, 0.2782, 0.9221],
    [0.2813, 0.3006, 0.9414],
    [0.2810, 0.3228, 0.9579],
    [0.2795, 0.3447, 0.9717],
    [0.2760, 0.3667, 0.9829],
    [0.2699, 0.3892, 0.9906],
    [0.2602, 0.4123, 0.9952],
    [0.2440, 0.4358, 0.9988],
    [0.2206, 0.4603, 0.9973],
    [0.1963, 0.4847, 0.9892],
    [0.1834, 0.5074, 0.9798],
    [0.1786, 0.5289, 0.9682],
    [0.1764, 0.5499, 0.9520],
    [0.1687, 0.5703, 0.9359],
    [0.1540, 0.5902, 0.9218],
    [0.1460, 0.6091, 0.9079],
    [0.1380, 0.6276, 0.8973],
    [0.1248, 0.6459, 0.8883],
    [0.1113, 0.6635, 0.8763],
    [0.0952, 0.6798, 0.8598],
    [0.0689, 0.6948, 0.8394],
    [0.0297, 0.7082, 0.8163],
    [0.0036, 0.7203, 0.7917],
    [0.0067, 0.7312, 0.7660],
    [0.0433, 0.7411, 0.7394],
    [0.0964, 0.7500, 0.7120],
    [0.1408, 0.7584, 0.6842],
    [0.1717, 0.7670, 0.6554],
    [0.1938, 0.7758, 0.6251],
    [0.2161, 0.7843, 0.5923],
    [0.2470, 0.7918, 0.5567],
    [0.2906, 0.7973, 0.5188],
    [0.3406, 0.8008, 0.4789],
    [0.3909, 0.8029, 0.4354],
    [0.4456, 0.8024, 0.3909],
    [0.5044, 0.7993, 0.3480],
    [0.5616, 0.7942, 0.3045],
    [0.6174, 0.7876, 0.2612],
    [0.6720, 0.7793, 0.2227],
    [0.7242, 0.7698, 0.1910],
    [0.7738, 0.7598, 0.1646],
    [0.8203, 0.7498, 0.1535],
    [0.8634, 0.7406, 0.1596],
    [0.9035, 0.7330, 0.1774],
    [0.9393, 0.7288, 0.2100],
    [0.9728, 0.7298, 0.2394],
    [0.9956, 0.7434, 0.2371],
    [0.9970, 0.7659, 0.2199],
    [0.9952, 0.7893, 0.2028],
    [0.9892, 0.8136, 0.1885],
    [0.9786, 0.8386, 0.1766],
    [0.9676, 0.8639, 0.1643],
    [0.9610, 0.8890, 0.1537],
    [0.9597, 0.9135, 0.1423],
    [0.9628, 0.9373, 0.1265],
    [0.9691, 0.9606, 0.1064],
    [0.9769, 0.9839, 0.0805]
]
parula_cmap = LinearSegmentedColormap.from_list('parula', parula_colors)

vmin_x, vmax_x = 0, 0.002 #np.nanmin(strain_x_all), np.nanmax(strain_x_all)
vmin_y, vmax_y = np.nanmin(strain_y_all), np.nanmax(strain_y_all)

dic_gauge_exx = []
num_frames = strain_x_all.shape[2]

for k in range(num_frames):
    sx_k = strain_x_all[:, :, k]
    sy_k = strain_y_all[:, :, k]

    valid_x = np.isfinite(sx_k)
    interp_exx = griddata(
        points=np.column_stack((x_sx[valid_x], y_sx[valid_x])),
        values=sx_k[valid_x],
        xi=(grid_x_sx, grid_y_sx),
        method='cubic'
    )

    valid_y = np.isfinite(sy_k)
    interp_eyy = griddata(
        points=np.column_stack((x_sy[valid_y], y_sy[valid_y])),
        values=sy_k[valid_y],
        xi=(grid_x_sy, grid_y_sy),
        method='cubic'
    )

    mask_sg = (grid_x_sx >= gauge_box[0]) & (grid_x_sx <= gauge_box[1]) & \
              (grid_y_sx >= gauge_box[2]) & (grid_y_sx <= gauge_box[3])
    dic_gauge_exx.append(np.nanmean(interp_exx[mask_sg]))

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)

    axes[0].imshow(ref_img, cmap='gray')
    im0 = axes[0].pcolormesh(grid_x_sx, grid_y_sx, interp_exx, cmap=parula_cmap,
                             vmin=vmin_x, vmax=vmax_x, alpha=0.65, shading='auto')
    axes[0].plot(x_sx, y_sx, 'r+', markersize=3)
    # Format colorbar to show 0, 0.2, 0.4, ..., 2 with x10^-3 multiplier at the top
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, -3))
    cbar0 = plt.colorbar(im0, ax=axes[0], format=formatter, ticks=np.linspace(0, 0.002, 11))
    cbar0.set_label(r'Strain $\varepsilon_{xx}$ [-]')
    axes[0].set_title(rf'Level {k+1}: Longitudinal Surface Strain $\varepsilon_{{xx}}$')

    rect = plt.Rectangle((gauge_box[0], gauge_box[2]),
                         gauge_box[1] - gauge_box[0],
                         gauge_box[3] - gauge_box[2],
                         edgecolor='white', facecolor='none', linewidth=1.5)
    axes[0].add_patch(rect)
    axes[0].text(gauge_box[0], gauge_box[2] - 10, 'Strain Gauge (16.5 cm)',
                 color='white', fontsize=9, fontweight='bold')

    axes[1].imshow(ref_img, cmap='gray')
    im1 = axes[1].pcolormesh(grid_x_sy, grid_y_sy, interp_eyy, cmap='jet',
                             vmin=vmin_y, vmax=vmax_y, alpha=0.65, shading='auto')
    plt.colorbar(im1, ax=axes[1], label=r'Strain $\varepsilon_{yy}$ [-]')
    axes[1].set_title(rf'Level {k+1}: Transverse Surface Strain $\varepsilon_{{yy}}$')
    axes[1].set_xlabel('x [pixels]')

    for ax in axes:
        ax.set_ylabel('y [pixels]')
        ax.set_ylim(1300, 600)

    plt.tight_layout()
    plt.savefig(f'DIC_Interpolated_Level_{k+1}.png', dpi=200)
    plt.close(fig)

dic_gauge_exx = np.array(dic_gauge_exx)
print("DIC at Strain Gauge [ue]:", np.round(dic_gauge_exx * 1e6, 1))

# ==========================================
# 5. COMPARE WITH PHYSICAL STRAIN GAUGES
# ==========================================
sg_up  = np.array([0, 248, 470, 721, 990], dtype=float)
sg_btm = np.array([0, 324, 618, 944, 1293], dtype=float)
sg_avg = 0.5 * (sg_up + sg_btm)

levels = np.arange(1, len(dic_gauge_exx) + 1)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(levels, dic_gauge_exx * 1e6, 'o-',  linewidth=2.2, color='tab:blue',   label=r'2D DIC (at 16.5 cm, 2.5 cm) [$\mu\varepsilon$]')
ax.plot(levels, sg_up,               's--', linewidth=1.8, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
ax.plot(levels, sg_btm,              '^--', linewidth=1.8, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
ax.plot(levels, sg_avg,              ':',   linewidth=1.5, color='gray',       label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

ax.axvspan(3.0, 4.0, color='yellow', alpha=0.2, label='Lighting Issue Window')

ax.set_xticks(levels)
ax.set_xticklabels([f'Test {i}' for i in levels])
ax.set_xlabel('Load Step / Captured Image')
ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
ax.set_title('2D DIC vs. Strain Gauge Comparison (z = 52 cm)')
ax.grid(True, linestyle=':', alpha=0.7)
ax.legend()
plt.tight_layout()
plt.savefig('DIC_vs_StrainGauge_Comparison.png', dpi=200)
plt.show()
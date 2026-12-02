import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import config


def save_level_comparison_map(level_idx, ref_img, grid_x, grid_y,
                              interp_linear, interp_nurbs, gauge_box):
    """Saves a 3-panel figure (Linear, NURBS, and Difference) for one load level."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True)

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, -3))
    ticks_x = np.linspace(config.VMIN_EXX, config.VMAX_EXX, 11)

    # Panel 1: Bilinear
    axes[0].imshow(ref_img, cmap='gray')
    im0 = axes[0].pcolormesh(grid_x, grid_y, interp_linear, cmap=config.PARULA_CMAP,
                             vmin=config.VMIN_EXX, vmax=config.VMAX_EXX, alpha=0.65, shading='auto')
    plt.colorbar(im0, ax=axes[0], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[0].set_title(rf'Level {level_idx} - Bilinear Interpolation ($\varepsilon_{{xx}}$)')

    # Panel 2: NURBS / Cubic B-Spline
    axes[1].imshow(ref_img, cmap='gray')
    im1 = axes[1].pcolormesh(grid_x, grid_y, interp_nurbs, cmap=config.PARULA_CMAP,
                             vmin=config.VMIN_EXX, vmax=config.VMAX_EXX, alpha=0.65, shading='auto')
    plt.colorbar(im1, ax=axes[1], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[1].set_title(rf'Level {level_idx} - NURBS / Cubic B-Spline Interpolation ($\varepsilon_{{xx}}$)')

    # Panel 3: Difference Map (NURBS - Linear) in microstrain
    diff_map = (interp_nurbs - interp_linear) * 1e6
    axes[2].imshow(ref_img, cmap='gray')
    im2 = axes[2].pcolormesh(grid_x, grid_y, diff_map, cmap='coolwarm',
                             vmin=-200, vmax=200, alpha=0.75, shading='auto')
    plt.colorbar(im2, ax=axes[2], label=r'$\Delta \varepsilon_{xx}$ [$\mu\varepsilon$]')
    axes[2].set_title(rf'Level {level_idx} - Difference (NURBS minus Linear) [$\mu\varepsilon$]')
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
    plt.savefig(config.DIC_DIR / f'DIC_Linear_vs_NURBS_Level_{level_idx}.png', dpi=200)
    plt.close(fig)


def plot_all_methods_comparison(results):
    """Plots Local SG-Box DIC, Full-Grid DIC, and Strain Gauge curves on one graph."""
    levels = np.arange(1, len(results['sg_linear']) + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Local SG-box DIC curves
    ax.plot(levels, results['sg_linear'],   'o-',  linewidth=2.0, markersize=6, color='tab:blue',   label=r'2D DIC (SG Box) - Linear [$\mu\varepsilon$]')
    ax.plot(levels, results['sg_nurbs'],    'd--', linewidth=2.0, markersize=6, color='tab:purple', label=r'2D DIC (SG Box) - NURBS [$\mu\varepsilon$]')

    # Full-grid DIC curves
    ax.plot(levels, results['full_raw'],    'x-',  linewidth=2.2, markersize=7, color='tab:red',    label=r'2D DIC (Full Grid Raw) [$\mu\varepsilon$]')
    ax.plot(levels, results['full_nurbs'],  'p:',  linewidth=1.8, markersize=6, color='tab:brown',  label=r'2D DIC (Full Grid NURBS) [$\mu\varepsilon$]')

    # Physical Strain Gauge curves
    ax.plot(levels, config.SG_UP,           's--', linewidth=1.8, markersize=6, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, config.SG_BTM,          '^--', linewidth=1.8, markersize=6, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, config.SG_AVG,          ':',   linewidth=2.0,               color='dimgray',    label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    for x_val, y_sg, y_full in zip(levels, results['sg_linear'], results['full_raw']):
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

    out_path = config.DIC_DIR / 'DIC_All_Methods_Comparison.png'
    plt.savefig(out_path, dpi=200)
    print(f"\nSaved combined comparison graph to: {out_path}")
    plt.show()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import config


def save_level_comparison_map(level_idx, ref_img, grid_x, grid_y,
                              interp_linear, interp_nurbs, gauge_box,
                              fig_dir, dataset_name="", trim_bounds=None):
    """Saves a 3-panel figure (Linear, NURBS, and Difference) into fig_dir."""
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, sharey=True)

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, -3))
    ticks_x = np.linspace(config.VMIN_EXX, config.VMAX_EXX, 11)

    axes[0].imshow(ref_img, cmap='gray')
    im0 = axes[0].pcolormesh(grid_x, grid_y, interp_linear, cmap=config.PARULA_CMAP,
                             vmin=config.VMIN_EXX, vmax=config.VMAX_EXX, alpha=0.65, shading='auto')
    plt.colorbar(im0, ax=axes[0], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[0].set_title(rf'[{dataset_name}] Level {level_idx} - Bilinear Interpolation ($\varepsilon_{{xx}}$)')

    axes[1].imshow(ref_img, cmap='gray')
    im1 = axes[1].pcolormesh(grid_x, grid_y, interp_nurbs, cmap=config.PARULA_CMAP,
                             vmin=config.VMIN_EXX, vmax=config.VMAX_EXX, alpha=0.65, shading='auto')
    plt.colorbar(im1, ax=axes[1], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[1].set_title(rf'[{dataset_name}] Level {level_idx} - NURBS / Cubic B-Spline Interpolation ($\varepsilon_{{xx}}$)')

    diff_map = (interp_nurbs - interp_linear) * 1e6
    axes[2].imshow(ref_img, cmap='gray')
    im2 = axes[2].pcolormesh(grid_x, grid_y, diff_map, cmap='coolwarm',
                             vmin=-200, vmax=200, alpha=0.75, shading='auto')
    plt.colorbar(im2, ax=axes[2], label=r'$\Delta \varepsilon_{xx}$ [$\mu\varepsilon$]')
    axes[2].set_title(rf'[{dataset_name}] Level {level_idx} - Difference (NURBS minus Linear) [$\mu\varepsilon$]')
    axes[2].set_xlabel('x [pixels]')

    for ax in axes:
        # Solid white box: local SG footprint; dashed white lines: whole SG column strip
        rect = plt.Rectangle((gauge_box[0], gauge_box[2]),
                             gauge_box[1] - gauge_box[0],
                             gauge_box[3] - gauge_box[2],
                             edgecolor='white', facecolor='none', linewidth=1.5)
        ax.add_patch(rect)
        ax.axvline(gauge_box[0], color='white', linestyle='--', linewidth=0.9, alpha=0.7)
        ax.axvline(gauge_box[1], color='white', linestyle='--', linewidth=0.9, alpha=0.7)

        # Yellow dotted lines: 10-column trimmed interior ROI boundaries
        if trim_bounds is not None:
            ax.axvline(trim_bounds[0], color='yellow', linestyle=':', linewidth=1.3, alpha=0.9)
            ax.axvline(trim_bounds[1], color='yellow', linestyle=':', linewidth=1.3, alpha=0.9)

        ax.set_ylabel('y [pixels]')
        ax.set_ylim(1300, 600)

    plt.tight_layout()
    plt.savefig(fig_dir / f'DIC_Linear_vs_NURBS_Level_{level_idx}.png', dpi=200)
    plt.close(fig)


def plot_all_methods_comparison(results, sg_up, sg_btm, sg_avg, fig_dir, dataset_name=""):
    """Plots Local SG, Whole SG Column, 10-Col Trimmed ROI, Full Grid, and Strain Gauges."""
    levels = np.arange(1, len(results['sg_linear']) + 1)
    fig, ax = plt.subplots(figsize=(11.5, 6.8))

    # 1. Local SG-box DIC curves
    ax.plot(levels, results['sg_linear'],   'o-',  linewidth=1.8, markersize=6, color='tab:blue',   label=r'2D DIC (SG Box) - Linear [$\mu\varepsilon$]')
    ax.plot(levels, results['sg_nurbs'],    'd--', linewidth=1.8, markersize=6, color='tab:purple', label=r'2D DIC (SG Box) - NURBS [$\mu\varepsilon$]')

    # 2. Whole SG-column DIC curve
    ax.plot(levels, results['col_linear'],  'v-',  linewidth=2.0, markersize=7, color='tab:cyan',   label=r'2D DIC (Whole SG Col) - Linear [$\mu\varepsilon$]')

    # 3. 10-column trimmed interior ROI curves
    ax.plot(levels, results['trim_raw'],    '*-',  linewidth=2.3, markersize=8, color='magenta',    label=r'2D DIC (Trimmed -10 Cols Raw) [$\mu\varepsilon$]')
    ax.plot(levels, results['trim_nurbs'],  'h--', linewidth=1.8, markersize=6, color='darkviolet', label=r'2D DIC (Trimmed -10 Cols NURBS) [$\mu\varepsilon$]')

    # 4. Full-grid DIC curve
    ax.plot(levels, results['full_raw'],    'x-',  linewidth=2.0, markersize=7, color='tab:red',    label=r'2D DIC (Full Grid Raw) [$\mu\varepsilon$]')

    # 5. Physical Strain Gauge curves
    ax.plot(levels, sg_up,                  's--', linewidth=1.8, markersize=6, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, sg_btm,                 '^--', linewidth=1.8, markersize=6, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, sg_avg,                 ':',   linewidth=2.0,               color='dimgray',    label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    # Annotate Trimmed (-10 Cols) Raw values
    for x_val, y_trim in zip(levels, results['trim_raw']):
        ax.annotate(f"{y_trim:.0f}", (x_val, y_trim), textcoords="offset points", xytext=(0, 9), ha='center', fontsize=8.5, color='magenta', fontweight='bold')


    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] 2D DIC (SG Box vs. SG Col vs. Trimmed -10 Cols vs. Full Grid) vs. Strain Gauges')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='upper left', fontsize=8.5, ncol=2)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_All_Methods_Comparison.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved combined comparison graph to: {out_path}")
    plt.show()
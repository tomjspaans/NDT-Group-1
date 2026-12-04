import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import config


def save_level_comparison_map(level_idx, ref_img,
                              grid_x_exx, grid_y_exx, interp_exx_linear,
                              grid_x_eyy, grid_y_eyy, interp_eyy_linear,
                              gauge_box, fig_dir, dataset_name="", trim_bounds=None):
    """Saves a 2-panel figure showing Bilinear-interpolated exx and eyy into fig_dir."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, -3))

    ticks_x = np.linspace(config.VMIN_EXX, config.VMAX_EXX, 11)
    vmin_y = getattr(config, 'VMIN_EYY', -0.001)
    vmax_y = getattr(config, 'VMAX_EYY',  0.001)
    ticks_y = np.linspace(vmin_y, vmax_y, 11)

    # Panel 1: Longitudinal Strain (exx) - Bilinear
    axes[0].imshow(ref_img, cmap='gray')
    im0 = axes[0].pcolormesh(grid_x_exx, grid_y_exx, interp_exx_linear, cmap=config.PARULA_CMAP,
                             vmin=config.VMIN_EXX, vmax=config.VMAX_EXX, alpha=0.65, shading='auto')
    plt.colorbar(im0, ax=axes[0], format=formatter, ticks=ticks_x, label=r'$\varepsilon_{xx}$ [-]')
    axes[0].set_title(rf'[{dataset_name}] Level {level_idx} - Bilinear Interpolation ($\varepsilon_{{xx}}$)')

    # Panel 2: Transverse Strain (eyy) - Bilinear
    axes[1].imshow(ref_img, cmap='gray')
    im1 = axes[1].pcolormesh(grid_x_eyy, grid_y_eyy, interp_eyy_linear, cmap=config.PARULA_CMAP,
                             vmin=vmin_y, vmax=vmax_y, alpha=0.65, shading='auto')
    plt.colorbar(im1, ax=axes[1], format=formatter, ticks=ticks_y, label=r'$\varepsilon_{yy}$ [-]')
    axes[1].set_title(rf'[{dataset_name}] Level {level_idx} - Bilinear Interpolation ($\varepsilon_{{yy}}$)')
    axes[1].set_xlabel('x [pixels]')

    for ax in axes:
        # Solid white box: local SG footprint
        rect = plt.Rectangle((gauge_box[0], gauge_box[2]),
                             gauge_box[1] - gauge_box[0],
                             gauge_box[3] - gauge_box[2],
                             edgecolor='white', facecolor='none', linewidth=1.5)
        ax.add_patch(rect)

        ax.set_ylabel('y [pixels]')
        ax.set_ylim(1300, 600)

    plt.tight_layout()
    plt.savefig(fig_dir / f'DIC_Linear_exx_eyy_Level_{level_idx}.png', dpi=200)
    plt.close(fig)


def plot_transverse_comparison(results, fig_dir, dataset_name=""):
    """Plots Transverse Strain (eyy) for SG Box (Linear)."""
    levels = np.arange(1, len(results['eyy_sg_linear']) + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # SG box transverse DIC curve (Linear)
    ax.plot(levels, results['eyy_sg_linear'], 'o-', linewidth=2.2, markersize=7, color='tab:blue',
            label=r'2D DIC $\varepsilon_{yy}$ (SG Box - Linear) [$\mu\varepsilon$]')

    # Zero-strain reference line
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # Annotate data points
    for x_val, y_val in zip(levels, results['eyy_sg_linear']):
        ax.annotate(f"{y_val:.0f}", (x_val, y_val), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Transverse Strain $\varepsilon_{yy}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] 2D DIC Transverse Strain $\\varepsilon_{{yy}}$ (SG Box - Linear)')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='best', fontsize=9)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_Transverse_eyy_SG_Box_Linear.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved transverse strain graph to: {out_path}")
    plt.show()


def plot_combined_oop_corrected_comparison(results, sg_up, sg_btm, sg_avg, fig_dir, dataset_name=""):
    """Plots Out-of-Plane Corrected SG Box (Linear) Strain vs. Uncorrected DIC and Strain Gauges."""
    # levels = np.arange(1, len(results['corr_full_linear']) + 1)
    levels = np.arange(1, len(results['corr_sg_linear']) + 1)
    nu = config.POISSON_RATIO
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Commented out: Full Grid Linear DIC curves
    # ax.plot(levels, results['full_linear'],      'x--', linewidth=1.8, markersize=6, color='tab:red',
    #         label=r'Uncorrected 2D DIC $\varepsilon_{xx}$ (Full Grid - Linear) [$\mu\varepsilon$]')
    # ax.plot(levels, results['corr_full_linear'], 'D-',  linewidth=2.4, markersize=7, color='tab:blue',
    #         label=rf'Corrected $(\varepsilon_{{xx}} - \varepsilon_{{yy}})/(1+\nu)$ (Full Grid - Linear, $\nu={nu}$) [$\mu\varepsilon$]')

    # Active: Local SG Box Linear DIC curves
    ax.plot(levels, results['sg_linear'],      'x--', linewidth=1.8, markersize=6, color='tab:red',
            label=r'Uncorrected 2D DIC $\varepsilon_{xx}$ (SG Box - Linear) [$\mu\varepsilon$]')
    ax.plot(levels, results['corr_sg_linear'], 'D-',  linewidth=2.4, markersize=7, color='tab:blue',
            label=rf'Corrected $(\varepsilon_{{xx}} - \varepsilon_{{yy}})/(1+\nu)$ (SG Box - Linear, $\nu={nu}$) [$\mu\varepsilon$]')

    # Physical Strain Gauge curves
    ax.plot(levels, sg_up,                       's--', linewidth=1.8, markersize=6, color='tab:orange',
            label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, sg_btm,                      '^--', linewidth=1.8, markersize=6, color='tab:green',
            label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, sg_avg,                      ':',   linewidth=2.2,               color='dimgray',
            label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    for x_val, y_corr, y_sg in zip(levels, results['corr_sg_linear'], sg_avg):
        ax.annotate(f"{y_corr:.0f}", (x_val, y_corr), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')
        ax.annotate(f"{y_sg:.0f}",   (x_val, y_sg),   textcoords="offset points", xytext=(0, -14),
                    ha='center', fontsize=8.5, color='dimgray')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] Out-of-Plane Corrected SG Box (Linear) vs. Strain Gauges')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='upper left', fontsize=8.5, ncol=2)
    plt.tight_layout()

    # out_path = fig_dir / 'DIC_Combined_OOP_Corrected_FullGrid_Linear.png'
    out_path = fig_dir / 'DIC_Combined_OOP_Corrected_SGBox_Linear.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved out-of-plane corrected comparison graph to: {out_path}")
    plt.show()
    
def plot_all_methods_comparison(results, sg_up, sg_btm, sg_avg, fig_dir, dataset_name=""):
    """Plots Local SG-Box DIC, Full-Grid DIC, and Strain Gauges."""
    levels = np.arange(1, len(results['sg_linear']) + 1)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # 1. Local SG-box DIC curves
    ax.plot(levels, results['sg_linear'],   'o-',  linewidth=2.0, markersize=6, color='tab:blue',   label=r'2D DIC (SG Box) - Linear [$\mu\varepsilon$]')
    # ax.plot(levels, results['sg_nurbs'],    'd--', linewidth=2.0, markersize=6, color='tab:purple', label=r'2D DIC (SG Box) - NURBS [$\mu\varepsilon$]')

    # 2. Commented out: Whole SG-column DIC curve
    # ax.plot(levels, results['col_linear'],  'v-',  linewidth=2.0, markersize=7, color='tab:cyan',   label=r'2D DIC (Whole SG Col) - Linear [$\mu\varepsilon$]')

    # 3. Commented out: 10-column trimmed interior ROI curves
    # ax.plot(levels, results['trim_raw'],    '*-',  linewidth=2.3, markersize=8, color='magenta',    label=r'2D DIC (Trimmed -10 Cols Raw) [$\mu\varepsilon$]')
    # ax.plot(levels, results['trim_nurbs'],  'h--', linewidth=1.8, markersize=6, color='darkviolet', label=r'2D DIC (Trimmed -10 Cols NURBS) [$\mu\varepsilon$]')

    # 4. Full-grid DIC curves
    # ax.plot(levels, results['full_raw'],    'x-',  linewidth=2.2, markersize=7, color='tab:red',    label=r'2D DIC (Full Grid Raw) [$\mu\varepsilon$]')
    # ax.plot(levels, results['full_nurbs'],  'p:',  linewidth=1.8, markersize=6, color='tab:brown',  label=r'2D DIC (Full Grid NURBS) [$\mu\varepsilon$]')

    # 5. Physical Strain Gauge curves
    ax.plot(levels, sg_up,                  's--', linewidth=1.8, markersize=6, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, sg_btm,                 '^--', linewidth=1.8, markersize=6, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, sg_avg,                 ':',   linewidth=2.0,               color='dimgray',    label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    # Annotate SG Box (Linear) and Full Grid (Raw) values
    for x_val, y_sg, y_full in zip(levels, results['sg_linear'], results['full_raw']):
        ax.annotate(f"{y_sg:.0f}",   (x_val, y_sg),   textcoords="offset points", xytext=(0, 8),   ha='center', fontsize=8.5, color='tab:blue')
        # ax.annotate(f"{y_full:.0f}", (x_val, y_full), textcoords="offset points", xytext=(0, -14), ha='center', fontsize=8.5, color='tab:red')

    # Commented out: Lighting issue window
    # ax.axvspan(3.0, 4.0, color='yellow', alpha=0.2, label='Lighting Issue Window')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] 2D DIC (SG Box; Linear) vs. Strain Gauges')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='upper left', fontsize=8.5, ncol=2)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_All_Methods_Comparison.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved combined comparison graph to: {out_path}")
    plt.show()

def plot_vsg_sensitivity(results, sg_up, sg_btm, sg_avg, fig_dir, dataset_name=""):
    """Plots a dedicated Virtual Strain Gauge (VSG) window-size sensitivity study."""
    vsg_history = results['vsg']
    scales = sorted(vsg_history.keys())
    levels = np.arange(1, len(vsg_history[scales[0]]) + 1)

    # Read nominal gauge dimensions [cm] directly from config.py
    base_w_cm = 2.0 * config.GAUGE_HALF_WIDTH_X_CM
    base_h_cm = 2.0 * config.GAUGE_HALF_WIDTH_Y_CM

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    cmap = plt.get_cmap('viridis')

    for idx, s in enumerate(scales):
        color = cmap(idx / max(1, len(scales) - 1))
        w_cm = base_w_cm * s
        h_cm = base_h_cm * s
        is_nominal = np.isclose(s, 1.0)

        ax.plot(
            levels, vsg_history[s],
            marker='o',
            linestyle='-' if is_nominal else '--',
            linewidth=2.4 if is_nominal else 1.7,
            markersize=6,
            color=color,
            label=rf'VSG {s:.1f}$\times$ ({w_cm:.1f}$\times${h_cm:.1f} cm) [$\mu\varepsilon$]'
        )

    # Physical Strain Gauge baselines (matching plot_all_methods_comparison style)
    ax.plot(levels, sg_up,  's--', linewidth=1.8, markersize=6, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, sg_btm, '^--', linewidth=1.8, markersize=6, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, sg_avg, ':',   linewidth=2.2,               color='dimgray',    label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] Virtual Strain Gauge (VSG) Size Sensitivity vs. Strain Gauges')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='upper left', fontsize=8.5, ncol=2)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_VSG_Sensitivity.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved VSG sensitivity plot to: {out_path}")
    plt.close(fig)


def plot_vsg_sensitivity_eyy(results, fig_dir, dataset_name=""):
    """Plots a Virtual Strain Gauge (VSG) window-size sensitivity study for transverse strain (eyy)."""
    vsg_history = results['vsg_eyy']
    scales = sorted(vsg_history.keys())
    levels = np.arange(1, len(vsg_history[scales[0]]) + 1)

    base_w_cm = 2.0 * config.GAUGE_HALF_WIDTH_X_CM
    base_h_cm = 2.0 * config.GAUGE_HALF_WIDTH_Y_CM

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    cmap = plt.get_cmap('viridis')

    for idx, s in enumerate(scales):
        color = cmap(idx / max(1, len(scales) - 1))
        w_cm = base_w_cm * s
        h_cm = base_h_cm * s
        is_nominal = np.isclose(s, 1.0)

        ax.plot(
            levels, vsg_history[s],
            marker='o',
            linestyle='-' if is_nominal else '--',
            linewidth=2.4 if is_nominal else 1.7,
            markersize=6,
            color=color,
            label=rf'VSG {s:.1f}$\times$ ({w_cm:.1f}$\times${h_cm:.1f} cm) [$\mu\varepsilon$]'
        )

    # Zero-strain reference line
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Transverse Strain $\varepsilon_{yy}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] Transverse Strain $\\varepsilon_{{yy}}$ Virtual Strain Gauge (VSG) Sensitivity')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='best', fontsize=8.5, ncol=2)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_VSG_Sensitivity_eyy.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved transverse VSG sensitivity plot to: {out_path}")
    plt.close(fig)
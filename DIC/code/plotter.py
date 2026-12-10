import numpy as np
import matplotlib
matplotlib.use('Agg')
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
    axes[0].set_title(rf'[{dataset_name}] Level {level_idx} - Linear Interpolation ($\varepsilon_{{xx}}$)')

    # Panel 2: Transverse Strain (eyy) - Bilinear
    axes[1].imshow(ref_img, cmap='gray')
    im1 = axes[1].pcolormesh(grid_x_eyy, grid_y_eyy, interp_eyy_linear, cmap=config.PARULA_CMAP,
                             vmin=vmin_y, vmax=vmax_y, alpha=0.65, shading='auto')
    plt.colorbar(im1, ax=axes[1], format=formatter, ticks=ticks_y, label=r'$\varepsilon_{yy}$ [-]')
    axes[1].set_title(rf'[{dataset_name}] Level {level_idx} - Linear Interpolation ($\varepsilon_{{yy}}$)')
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


def plot_transverse_comparison(results, sg_avg, fig_dir, dataset_name=""):
    """Plots Uncorrected eyy, Out-of-Plane Corrected eyy, and Expected Poisson (-nu * SG Mean)."""
    levels = np.arange(1, len(results['eyy_sg_linear']) + 1)
    nu = config.POISSON_RATIO

    exx_dic = np.asarray(results['sg_linear'])
    eyy_dic = np.asarray(results['eyy_sg_linear'])

    # Hoult et al. (2013) out-of-plane error & corrected transverse strain
    e_oop = (nu * exx_dic + eyy_dic) / (1.0 + nu)
    eyy_corr = eyy_dic - e_oop  # Equivalent to -nu * (exx_dic - eyy_dic) / (1 + nu)

    # Ideal Poisson contraction from physical SG Mean
    eyy_expected = -nu * np.asarray(sg_avg)

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # 1. Uncorrected 2D DIC transverse strain
    ax.plot(levels, eyy_dic, 'o--', linewidth=1.8, markersize=6, color='tab:red',
            label=r'Uncorrected 2D DIC $\varepsilon_{yy}$ (SG Box - Linear) [$\mu\varepsilon$]')

    # 2. Out-of-plane corrected 2D DIC transverse strain
    ax.plot(levels, eyy_corr, 'D-', linewidth=2.4, markersize=7, color='tab:blue',
            label=rf'OOP-Corrected $\varepsilon_{{yy,\mathrm{{corr}}}} = \varepsilon_{{yy}} - \varepsilon_{{\mathrm{{oop}}}}$ ($\nu={nu}$) [$\mu\varepsilon$]')

    # 3. Theoretical expected Poisson contraction (-nu * SG Mean)
    ax.plot(levels, eyy_expected, 's:', linewidth=2.2, markersize=6, color='tab:green',
            label=rf'Expected Poisson $-\nu\,\varepsilon_{{xx,\mathrm{{SG\ Mean}}}}$ ($\nu={nu}$) [$\mu\varepsilon$]')

    # Zero-strain reference line
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    for x_val, y_raw, y_corr, y_exp in zip(levels, eyy_dic, eyy_corr, eyy_expected):
        ax.annotate(f"{y_raw:.0f}",  (x_val, y_raw),  textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=8, color='tab:red')
        ax.annotate(f"{y_corr:.0f}", (x_val, y_corr), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')
        ax.annotate(f"{y_exp:.0f}",  (x_val, y_exp),  textcoords="offset points", xytext=(0, -14),
                    ha='center', fontsize=8, color='tab:green')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Transverse Strain $\varepsilon_{yy}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] Transverse Strain $\\varepsilon_{{yy}}$: Uncorrected vs. OOP-Corrected & Expected Poisson')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='best', fontsize=8.5)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_Transverse_eyy_OOP_Check.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved transverse OOP-check graph to: {out_path}")

def plot_transverse_sg_box_only(results, fig_dir, dataset_name=""):
    """Plots only the 2D DIC transverse strain (eyy) from the linear SG Box."""
    levels = np.arange(1, len(results['eyy_sg_linear']) + 1)
    eyy_dic = np.asarray(results['eyy_sg_linear'])

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Measured 2D DIC transverse strain (SG Box - Linear)
    ax.plot(levels, eyy_dic, 'o-', linewidth=2.2, markersize=7, color='tab:blue',
            label=r'2D DIC $\varepsilon_{yy}$ (SG Box - Linear) [$\mu\varepsilon$]')

    # Zero-strain reference line
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

    # Annotate data points
    for x_val, y_val in zip(levels, eyy_dic):
        offset_y = 8 if y_val >= 0 else -14
        ax.annotate(f"{y_val:.0f}", (x_val, y_val), textcoords="offset points", xytext=(0, offset_y),
                    ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Transverse Strain $\varepsilon_{yy}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] 2D DIC Transverse Strain $\\varepsilon_{{yy}}$ (SG Box - Linear)')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='best', fontsize=9)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_Transverse_eyy_SG_Box_Only.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved SG-Box-only transverse strain graph to: {out_path}")
    plt.close(fig)
# In plotter.py — replace plot_combined_oop_corrected_comparison with:
def plot_combined_oop_corrected_comparison(results, sg_up, sg_btm, sg_avg, fig_dir, dataset_name=""):
    """Plots Full-Grid Average Strain and Out-of-Plane Corrected Full-Grid Strain vs. Strain Gauges."""
    levels = np.arange(1, len(results['corr_full_linear']) + 1)
    nu = config.POISSON_RATIO
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Full-Grid Average (Uncorrected) and Out-of-Plane Corrected curves
    ax.plot(levels, results['full_linear'],      'x--', linewidth=1.8, markersize=6, color='tab:red',
            label=r'Uncorrected 2D DIC $\varepsilon_{xx}$ (Full Grid - Linear) [$\mu\varepsilon$]')
    ax.plot(levels, results['corr_full_linear'], 'D-',  linewidth=2.4, markersize=7, color='tab:blue',
            label=rf'OOP-Corrected $(\varepsilon_{{xx}} - \varepsilon_{{yy}})/(1+\nu)$ (Full Grid - Linear, $\nu={nu}$) [$\mu\varepsilon$]')

    # Physical Strain Gauge curves
    ax.plot(levels, sg_up,  's--', linewidth=1.8, markersize=6, color='tab:orange',
            label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, sg_btm, '^--', linewidth=1.8, markersize=6, color='tab:green',
            label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, sg_avg, ':',   linewidth=2.2,               color='dimgray',
            label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    for x_val, y_raw, y_corr, y_sg in zip(levels, results['full_linear'], results['corr_full_linear'], sg_avg):
        ax.annotate(f"{y_raw:.0f}",  (x_val, y_raw),  textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=8, color='tab:red')
        ax.annotate(f"{y_corr:.0f}", (x_val, y_corr), textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')
        ax.annotate(f"{y_sg:.0f}",   (x_val, y_sg),   textcoords="offset points", xytext=(0, -14),
                    ha='center', fontsize=8, color='dimgray')

    ax.set_xticks(levels)
    ax.set_xticklabels([f'Test {i}' for i in levels])
    ax.set_xlabel('Load Step / Captured Image')
    ax.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax.set_title(f'[{dataset_name}] Full-Grid Average & Out-of-Plane Corrected Strain vs. Strain Gauges')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='upper left', fontsize=8.5, ncol=2)
    plt.tight_layout()

    out_path = fig_dir / 'DIC_Combined_OOP_Corrected_FullGrid_Linear.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved out-of-plane corrected full-grid graph to: {out_path}")
    plt.close(fig)

    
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
  

# In plotter.py — replace plot_vsg_sensitivity with:
def plot_vsg_sensitivity(results, sg_up, sg_btm, sg_avg, ref_img, gauge_box, fig_dir, dataset_name=""):
    """Plots VSG window-size sensitivity curves with an inset showing the physical sweep boxes."""
    vsg_history = results['vsg']
    scales = sorted(vsg_history.keys())
    levels = np.arange(1, len(vsg_history[scales[0]]) + 1)

    base_w_cm = 2.0 * config.GAUGE_HALF_WIDTH_X_CM
    base_h_cm = 2.0 * config.GAUGE_HALF_WIDTH_Y_CM

    fig, ax = plt.subplots(figsize=(11, 6.5))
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

    # Physical Strain Gauge baselines
    ax.plot(levels, sg_up,  's--', linewidth=1.8, markersize=6, color='tab:orange', label=r'Strain Gauge UP [$\mu\varepsilon$]')
    ax.plot(levels, sg_btm, '^--', linewidth=1.8, markersize=6, color='tab:green',  label=r'Strain Gauge BTM [$\mu\varepsilon$]')
    ax.plot(levels, sg_avg, ':',   linewidth=2.2,               color='dimgray',    label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    # Inset showing the different VSG sweep boxes on the specimen
    ax_ins = ax.inset_axes([0.52, 0.08, 0.45, 0.28])  # [x0, y0, width, height] in axes fraction
    ax_ins.imshow(ref_img, cmap='gray')

    gx_c = 0.5 * (gauge_box[0] + gauge_box[1])
    gy_c = 0.5 * (gauge_box[2] + gauge_box[3])
    base_hx = 0.5 * (gauge_box[1] - gauge_box[0])
    base_hy = 0.5 * (gauge_box[3] - gauge_box[2])

    for idx, s in enumerate(scales):
        color = cmap(idx / max(1, len(scales) - 1))
        is_nominal = np.isclose(s, 1.0)
        rect = plt.Rectangle(
            (gx_c - s * base_hx, gy_c - s * base_hy),
            2.0 * s * base_hx,
            2.0 * s * base_hy,
            edgecolor=color,
            facecolor='none',
            linewidth=2.0 if is_nominal else 1.2,
            linestyle='-' if is_nominal else '--'
        )
        ax_ins.add_patch(rect)

    ax_ins.set_xlim(gx_c - 450, gx_c + 450)
    ax_ins.set_ylim(1150, 750)
    ax_ins.set_xticks([])
    ax_ins.set_yticks([])
    ax_ins.set_title('VSG Sweep Windows (0.5x to 6.0x)', fontsize=8, fontweight='bold',
                     backgroundcolor='white', pad=2)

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

def plot_oop_bias_consistency(results, sg_avg, fig_dir, dataset_name=""):
    """Plots single isotropic e_error, implied dZ, and corrected exx & eyy with absolute % difference on right y-axes."""
    levels = np.arange(1, len(results['e_oop_x_mean']) + 1)
    nu = config.POISSON_RATIO
    sg_avg = np.asarray(sg_avg, dtype=float)

    e_error = np.asarray(results['e_oop_x_mean'], dtype=float)
    dz_mm   = np.asarray(results['dz_x_mean_mm'], dtype=float)

    exx_raw  = np.asarray(results['sg_linear'], dtype=float)
    eyy_raw  = np.asarray(results['eyy_sg_linear'], dtype=float)
    exx_corr = exx_raw - e_error
    eyy_corr = eyy_raw - e_error
    eyy_exp  = -nu * sg_avg

    # Absolute percentage difference relative to physical strain gauge reference (0.0% at Test 1 where ref == 0)
    abs_pct_diff_x = np.where(np.abs(sg_avg) > 1e-6, np.abs(exx_corr - sg_avg) / np.abs(sg_avg) * 100.0, 0.0)
    abs_pct_diff_y = np.where(np.abs(eyy_exp) > 1e-6, np.abs(eyy_corr - eyy_exp) / np.abs(eyy_exp) * 100.0, 0.0)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11.0, 10.5), sharex=True)

    # =========================================================================
    # Panel 1: Single isotropic e_error [ue] and implied dZ [mm]
    # =========================================================================
    ax1.plot(levels, e_error, 'o-', linewidth=2.2, color='tab:purple',
             label=rf'Isotropic $\varepsilon_{{\mathrm{{error}}}} = (\nu\varepsilon_{{xx}} + \varepsilon_{{yy}})/(1+\nu)$ ($\nu={nu}$) [$\mu\varepsilon$]')
    ax1.axhline(0, color='black', linewidth=0.8, alpha=0.5)
    for x_val, err, dz in zip(levels, e_error, dz_mm):
        ax1.annotate(f'{err:.0f} ue\n({dz:.2f} mm)', (x_val, err),
                     textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8, color='tab:purple')
    ax1.set_ylabel(r'OOP Bias $\varepsilon_{\mathrm{error}}$ [$\mu\varepsilon$]')
    ax1.set_title(f'[{dataset_name}] Single Isotropic OOP Error, Corrected Strains & Abs. % Difference (Full Grid, $Z = 520$ mm)')
    ax1.grid(True, linestyle=':', alpha=0.7)
    ax1.legend(loc='upper left', fontsize=8.5)

    # =========================================================================
    # Panel 2: Longitudinal exx_DIC corrected by -e_error vs. SG Mean + Abs. % Diff
    # =========================================================================
    l1 = ax2.plot(levels, exx_raw,  'x--', linewidth=1.8, color='tab:red',
                  label=r'Uncorrected $\varepsilon_{xx,\mathrm{DIC}}$ [$\mu\varepsilon$]')
    l2 = ax2.plot(levels, exx_corr, 'D-',  linewidth=2.3, color='tab:blue',
                  label=r'Corrected $\varepsilon_{xx,\mathrm{corr}} = \varepsilon_{xx,\mathrm{DIC}} - \varepsilon_{\mathrm{error}}$ [$\mu\varepsilon$]')
    l3 = ax2.plot(levels, sg_avg,   ':',   linewidth=2.2, color='dimgray',
                  label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')

    for x_val, yc, ys in zip(levels, exx_corr, sg_avg):
        ax2.annotate(f'{yc:.0f}', (x_val, yc), textcoords="offset points", xytext=(0, 8),
                     ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')
        ax2.annotate(f'{ys:.0f}', (x_val, ys), textcoords="offset points", xytext=(0, -14),
                     ha='center', fontsize=8, color='dimgray')

    ax2_r = ax2.twinx()
    l4 = ax2_r.plot(levels, abs_pct_diff_x, 's-.', linewidth=1.8, markersize=6, color='darkorange',
                    label=r'Abs. Percentage Difference vs. SG Mean [%]')
    ax2_r.set_ylabel('Abs. Difference [%]', color='darkorange')
    ax2_r.tick_params(axis='y', labelcolor='darkorange')
    ax2_r.set_ylim(0, 30)

    for x_val, pct in zip(levels, abs_pct_diff_x):
        ax2_r.annotate(f'{pct:.1f}%', (x_val, pct), textcoords="offset points", xytext=(10, 5),
                       ha='left', fontsize=8, color='darkorange', fontweight='bold')

    ax2.set_ylabel(r'Longitudinal $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax2.grid(True, linestyle=':', alpha=0.7)
    lines_2 = l1 + l2 + l3 + l4
    ax2.legend(lines_2, [l.get_label() for l in lines_2], loc='upper left', fontsize=8.0, ncol=2)

    # =========================================================================
    # Panel 3: Transverse eyy_DIC corrected by -e_error vs. -nu * SG Mean + Abs. % Diff
    # =========================================================================
    t1 = ax3.plot(levels, eyy_raw,  'o--', linewidth=1.8, color='tab:red',
                  label=r'Uncorrected $\varepsilon_{yy,\mathrm{DIC}}$ [$\mu\varepsilon$]')
    t2 = ax3.plot(levels, eyy_corr, 'D-',  linewidth=2.3, color='tab:blue',
                  label=r'Corrected $\varepsilon_{yy,\mathrm{corr}} = \varepsilon_{yy,\mathrm{DIC}} - \varepsilon_{\mathrm{error}}$ [$\mu\varepsilon$]')
    t3 = ax3.plot(levels, eyy_exp,  's:',  linewidth=2.2, color='tab:green',
                  label=rf'Expected Poisson $-\nu\,\mathrm{{SG\ Mean}}$ ($\nu={nu}$) [$\mu\varepsilon$]')
    ax3.axhline(0, color='black', linewidth=0.8, alpha=0.5)

    for x_val, yc, ye in zip(levels, eyy_corr, eyy_exp):
        ax3.annotate(f'{yc:.0f}', (x_val, yc), textcoords="offset points", xytext=(0, 8),
                     ha='center', fontsize=8.5, color='tab:blue', fontweight='bold')
        ax3.annotate(f'{ye:.0f}', (x_val, ye), textcoords="offset points", xytext=(0, -14),
                     ha='center', fontsize=8, color='tab:green')

    ax3_r = ax3.twinx()
    t4 = ax3_r.plot(levels, abs_pct_diff_y, 's-.', linewidth=1.8, markersize=6, color='darkorange',
                    label=r'Abs. Percentage Difference vs. $-\nu\,\mathrm{SG\ Mean}$ [%]')
    ax3_r.set_ylabel('Abs. Difference [%]', color='darkorange')
    ax3_r.tick_params(axis='y', labelcolor='darkorange')
    ax3_r.set_ylim(0, 30)

    for x_val, pct in zip(levels, abs_pct_diff_y):
        ax3_r.annotate(f'{pct:.1f}%', (x_val, pct), textcoords="offset points", xytext=(10, 5),
                       ha='left', fontsize=8, color='darkorange', fontweight='bold')

    ax3.set_xticks(levels)
    ax3.set_xticklabels([f'Test {i}' for i in levels])
    ax3.set_xlabel('Load Step / Captured Image')
    ax3.set_ylabel(r'Transverse $\varepsilon_{yy}$ [$\mu\varepsilon$]')
    ax3.grid(True, linestyle=':', alpha=0.7)
    lines_3 = t1 + t2 + t3 + t4
    ax3.legend(lines_3, [l.get_label() for l in lines_3], loc='lower left', fontsize=8.0, ncol=2)

    plt.tight_layout()
    out_path = fig_dir / 'DIC_OOP_Bias_Consistency_SGMean.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved OOP consistency plot with abs % diff to: {out_path}")
    plt.close(fig)

def plot_all_levels_field_with_grid(
    ref_img,
    grid_x_sx, grid_y_sx, interp_exx_list, x_sx, y_sx,
    grid_x_sy, grid_y_sy, interp_eyy_list, x_sy, y_sy,
    gauge_box, fig_dir, dataset_name=""
):
    """Saves two 5-panel figures (one for exx, one for eyy) across all 5 tests with grid points overlaid."""
    num_levels = len(interp_exx_list)

    formatter_x = ScalarFormatter(useMathText=True)
    formatter_x.set_powerlimits((-3, -3))
    ticks_x = np.linspace(config.VMIN_EXX, config.VMAX_EXX, 9)

    formatter_y = ScalarFormatter(useMathText=True)
    formatter_y.set_powerlimits((-3, -3))
    vmin_y = getattr(config, 'VMIN_EYY', -0.001)
    vmax_y = getattr(config, 'VMAX_EYY',  0.001)
    ticks_y = np.linspace(vmin_y, vmax_y, 9)

    configs = [
        {
            "key": "exx",
            "title_label": r"Longitudinal Surface Strain $\varepsilon_{xx}$",
            "cbar_label": r"Strain $\varepsilon_{xx}$ [-]",
            "grid_x": grid_x_sx,
            "grid_y": grid_y_sx,
            "fields": interp_exx_list,
            "nodes_x": x_sx,
            "nodes_y": y_sx,
            "cmap": config.PARULA_CMAP,
            "vmin": config.VMIN_EXX,
            "vmax": config.VMAX_EXX,
            "ticks": ticks_x,
            "formatter": formatter_x,
            "filename": "DIC_All_5_Tests_exx_With_Grid.png",
        },
        {
            "key": "eyy",
            "title_label": r"Transverse Surface Strain $\varepsilon_{yy}$",
            "cbar_label": r"Strain $\varepsilon_{yy}$ [-]",
            "grid_x": grid_x_sy,
            "grid_y": grid_y_sy,
            "fields": interp_eyy_list,
            "nodes_x": x_sy,
            "nodes_y": y_sy,
            "cmap": "jet",
            "vmin": vmin_y,
            "vmax": vmax_y,
            "ticks": ticks_y,
            "formatter": formatter_y,
            "filename": "DIC_All_5_Tests_eyy_With_Grid.png",
        },
    ]

    for cfg in configs:
        fig, axes = plt.subplots(
            num_levels, 1, figsize=(13, 13.5), sharex=True, sharey=True,
            constrained_layout=True
        )
        im_last = None

        for k in range(num_levels):
            ax = axes[k]
            ax.imshow(ref_img, cmap="gray")
            im_last = ax.pcolormesh(
                cfg["grid_x"], cfg["grid_y"], cfg["fields"][k],
                cmap=cfg["cmap"], vmin=cfg["vmin"], vmax=cfg["vmax"],
                alpha=0.65, shading="auto"
            )

            # Overlay DIC strain grid midpoints
            ax.plot(
                cfg["nodes_x"].ravel(), cfg["nodes_y"].ravel(),
                ".", color="red", markersize=1.6, alpha=0.85,
                label="DIC Grid Points" if k == 0 else None
            )

            # Draw Virtual Strain Gauge (SG Box)
            rect = plt.Rectangle(
                (gauge_box[0], gauge_box[2]),
                gauge_box[1] - gauge_box[0],
                gauge_box[3] - gauge_box[2],
                edgecolor="white", facecolor="none", linewidth=1.3
            )
            ax.add_patch(rect)

            ax.set_ylabel("y [px]", fontsize=9)
            ax.set_xlim(0, ref_img.shape[1])
            ax.set_ylim(1300, 600)
            ax.set_title(
                rf"[{dataset_name}] Test {k+1}: {cfg['title_label']}",
                fontsize=10.5, fontweight="bold", loc="left"
            )

            if k == 0:
                ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

        axes[-1].set_xlabel("x [pixels]", fontsize=10)

        # Shared colorbar spanning all 5 subplots
        cbar = fig.colorbar(
            im_last, ax=axes, orientation="vertical",
            fraction=0.02, pad=0.015, format=cfg["formatter"], ticks=cfg["ticks"]
        )
        cbar.set_label(cfg["cbar_label"], fontsize=10)

        out_path = fig_dir / cfg["filename"]
        plt.savefig(out_path, dpi=250)
        print(f"[{dataset_name}] Saved 5-test field + grid map to: {out_path}")
        plt.close(fig)


def plot_single_e_error_correction(results, sg_avg, fig_dir, dataset_name=""):
    """Applies the single isotropic e_error to both exx_DIC and eyy_DIC (SG Box only) on a 2-panel figure."""
    levels = np.arange(1, len(results['e_error_sg']) + 1)
    nu = config.POISSON_RATIO

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True)

    # Top panel: Longitudinal exx (SG Box) corrected by -e_error
    ax1.plot(levels, results['sg_linear'],   'x--', linewidth=1.8, color='tab:red',
             label=r'Uncorrected 2D DIC $\varepsilon_{xx}$ (SG Box) [$\mu\varepsilon$]')
    ax1.plot(levels, results['corr_exx_sg'], 'D-',  linewidth=2.3, color='tab:blue',
             label=r'Corrected $\varepsilon_{xx,\mathrm{corr}} = \varepsilon_{xx,\mathrm{DIC}} - \varepsilon_{\mathrm{error}}$ (SG Box) [$\mu\varepsilon$]')
    ax1.plot(levels, sg_avg,                 ':',   linewidth=2.2, color='dimgray',
             label=r'SG Mean (Pure Axial) [$\mu\varepsilon$]')
    ax1.set_ylabel(r'Longitudinal Strain $\varepsilon_{xx}$ [$\mu\varepsilon$]')
    ax1.set_title(rf'[{dataset_name}] SG Box Isotropic $\varepsilon_{{\mathrm{{error}}}}$ Correction Applied to Both Axes ($\nu={nu}$)')
    ax1.grid(True, linestyle=':', alpha=0.7)
    ax1.legend(loc='upper left', fontsize=8.5)

    # Bottom panel: Transverse eyy (SG Box) corrected by the exact same -e_error
    ax2.plot(levels, results['eyy_sg_linear'], 'o--', linewidth=1.8, color='tab:red',
             label=r'Uncorrected 2D DIC $\varepsilon_{yy}$ (SG Box) [$\mu\varepsilon$]')
    ax2.plot(levels, results['corr_eyy_sg'],   'D-',  linewidth=2.3, color='tab:blue',
             label=r'Corrected $\varepsilon_{yy,\mathrm{corr}} = \varepsilon_{yy,\mathrm{DIC}} - \varepsilon_{\mathrm{error}}$ (SG Box) [$\mu\varepsilon$]')
    ax2.plot(levels, -nu * np.asarray(sg_avg), 's:',  linewidth=2.2, color='tab:green',
             label=rf'Expected Poisson $-\nu\,\mathrm{{SG\ Mean}}$ ($\nu={nu}$) [$\mu\varepsilon$]')
    ax2.axhline(0, color='black', linewidth=0.8, alpha=0.5)
    ax2.set_xticks(levels)
    ax2.set_xticklabels([f'Test {i}' for i in levels])
    ax2.set_xlabel('Load Step / Captured Image')
    ax2.set_ylabel(r'Transverse Strain $\varepsilon_{yy}$ [$\mu\varepsilon$]')
    ax2.grid(True, linestyle=':', alpha=0.7)
    ax2.legend(loc='lower left', fontsize=8.5)

    plt.tight_layout()
    out_path = fig_dir / 'DIC_Single_e_error_Correction_SGBox_exx_eyy.png'
    plt.savefig(out_path, dpi=200)
    print(f"[{dataset_name}] Saved SG Box e_error correction plot to: {out_path}")
    plt.close(fig)
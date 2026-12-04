import numpy as np
import config
from data_loader import (
    load_dic_dataset,
    compute_strain_midpoints,
    create_query_grid,
    get_gauge_bounding_box,
)
from interpolators import interpolate_bilinear, interpolate_nurbs_bspline
from plotter import (
    save_level_comparison_map,
    plot_all_methods_comparison,
    plot_transverse_comparison,
    plot_combined_oop_corrected_comparison,
    plot_vsg_sensitivity,
    plot_vsg_sensitivity_eyy,
)


def print_summary_table(results, sg_up, sg_btm, sg_avg, dataset_name):
    """Prints longitudinal, transverse, and out-of-plane corrected strain tables."""
    num_frames = len(results['sg_linear'])
    nu = config.POISSON_RATIO

    print(f"\n=== [{dataset_name}] COMBINED FULL GRID LINEAR (OUT-OF-PLANE CORRECTED, nu={nu}) vs. SG [ue] ===")
    print(
        f"{'Test':<6} | {'Full Lin exx':>12} | {'Full Lin eyy':>12} | {'nu_eff':>7} | "
        f"{'Corr Full Lin':>13} | {'SG UP':>7} | {'SG BTM':>7} | {'SG Mean':>8}"
    )
    print("-" * 92)
    for i in range(num_frames):
        print(
            f"Test {i+1:<1} | {results['full_linear'][i]:12.2f} | {results['eyy_full_linear'][i]:12.2f} | "
            f"{results['nu_eff_full_linear'][i]:7.3f} | {results['corr_full_linear'][i]:13.2f} | "
            f"{sg_up[i]:7.1f} | {sg_btm[i]:7.1f} | {sg_avg[i]:8.1f}"
        )

def print_consistency_checks(results, sg_up, sg_btm, sg_avg, dataset_name):
    """Verifies OOP bias cancellation, physical Z-shift [mm], and SG bending ratio."""
    nu = config.POISSON_RATIO
    z_mm = 520.0  # 52 cm camera-to-specimen distance

    # Zero-tare SG readings if Test 1 has a pre-load offset
    sg_up_rel  = sg_up - sg_up[0]
    sg_btm_rel = sg_btm - sg_btm[0]
    sg_avg_rel = 0.5 * (sg_up_rel + sg_btm_rel)

    print(f"\n=== [{dataset_name}] CONSISTENCY CHECKS (1.0x SG Box vs. 1.5x & 2.0x Clean-Speckle VSG) ===")
    print(
        f"{'Test':<6} | {'SG Mean':>8} | {'BTM/UP':>6} | "
        f"{'1.0x Corr':>9} | {'1.5x Corr':>9} | {'2.0x Corr':>9} | "
        f"{'1.5x e_oop':>10} | {'1.5x dZ [mm]':>12}"
    )
    print("-" * 92)

    for i in range(len(sg_avg)):
        ratio = (sg_btm_rel[i] / sg_up_rel[i]) if abs(sg_up_rel[i]) > 1e-6 else np.nan

        exx_10, eyy_10 = results['vsg'][1.0][i], results['vsg_eyy'][1.0][i]
        exx_15, eyy_15 = results['vsg'][1.5][i], results['vsg_eyy'][1.5][i]
        exx_20, eyy_20 = results['vsg'][2.0][i], results['vsg_eyy'][2.0][i]

        corr_10 = (exx_10 - eyy_10) / (1.0 + nu)
        corr_15 = (exx_15 - eyy_15) / (1.0 + nu)
        corr_20 = (exx_20 - eyy_20) / (1.0 + nu)

        e_oop_15 = (nu * exx_15 + eyy_15) / (1.0 + nu)
        dz_15_mm = -z_mm * (e_oop_15 * 1e-6)

        print(
            f"Test {i+1:<1} | {sg_avg_rel[i]:8.1f} | {ratio:6.3f} | "
            f"{corr_10:9.1f} | {corr_15:9.1f} | {corr_20:9.1f} | "
            f"{e_oop_15:10.1f} | {dz_15_mm:12.3f}"
        )

def run_pipeline(dataset_name):
    ds       = config.DATASETS[dataset_name]
    data_dir = ds["data_dir"]
    fig_dir  = ds["fig_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    sg_up  = ds["sg_up"]
    sg_btm = ds["sg_btm"]
    sg_avg = 0.5 * (sg_up + sg_btm)
    nu     = config.POISSON_RATIO

    # 1. Load data & build coordinate grids
    pi, pj, strain_x_all, strain_y_all, ref_img = load_dic_dataset(data_dir)
    x_sx, y_sx, x_sy, y_sy = compute_strain_midpoints(pi, pj)

    xq_x, yq_x, grid_x_sx, grid_y_sx = create_query_grid(x_sx, y_sx)
    _, _, grid_x_sy, grid_y_sy = create_query_grid(x_sy, y_sy)
    gauge_box = get_gauge_bounding_box(pi, pj)

    mask_sg_x = (
        (grid_x_sx >= gauge_box[0]) & (grid_x_sx <= gauge_box[1]) &
        (grid_y_sx >= gauge_box[2]) & (grid_y_sx <= gauge_box[3])
    )
    mask_sg_y = (
        (grid_x_sy >= gauge_box[0]) & (grid_x_sy <= gauge_box[1]) &
        (grid_y_sy >= gauge_box[2]) & (grid_y_sy <= gauge_box[3])
    )

    # 2. Process all load levels
    keys = [
        'sg_linear', 'sg_nurbs', 'full_raw', 'full_linear', 'full_nurbs',
        'eyy_sg_linear', 'eyy_full_linear',
        'corr_sg_linear', 'corr_full_linear', 'nu_eff_full_linear'
    ]
    results = {k: [] for k in keys}
    num_frames = strain_x_all.shape[2]

    # --- VSG sweep setup (exx and eyy) ---
    vsg_scales = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]
    vsg_history_x = {s: [] for s in vsg_scales}
    vsg_history_y = {s: [] for s in vsg_scales}

    gx_c = 0.5 * (gauge_box[0] + gauge_box[1])
    gy_c = 0.5 * (gauge_box[2] + gauge_box[3])
    base_hx = 0.5 * (gauge_box[1] - gauge_box[0])
    base_hy = 0.5 * (gauge_box[3] - gauge_box[2])

    vsg_masks_x = {
        s: (
            (grid_x_sx >= gx_c - s * base_hx) & (grid_x_sx <= gx_c + s * base_hx) &
            (grid_y_sx >= gy_c - s * base_hy) & (grid_y_sx <= gy_c + s * base_hy)
        )
        for s in vsg_scales
    }
    vsg_masks_y = {
        s: (
            (grid_x_sy >= gx_c - s * base_hx) & (grid_x_sy <= gx_c + s * base_hx) &
            (grid_y_sy >= gy_c - s * base_hy) & (grid_y_sy <= gy_c + s * base_hy)
        )
        for s in vsg_scales
    }

    for k in range(num_frames):
        sx_k = strain_x_all[:, :, k]
        sy_k = strain_y_all[:, :, k]

        # Longitudinal interpolation (Linear & NURBS for comparison plot)
        interp_linear_x = interpolate_bilinear(x_sx, y_sx, sx_k, grid_x_sx, grid_y_sx)
        interp_nurbs_x  = interpolate_nurbs_bspline(x_sx, y_sx, sx_k, xq_x, yq_x, degree=3)

        # Transverse interpolation (Linear)
        interp_linear_y = interpolate_bilinear(x_sy, y_sy, sy_k, grid_x_sy, grid_y_sy)

        # Record VSG window sweep for both exx and eyy [ue]
        for s in vsg_scales:
            vsg_history_x[s].append(np.nanmean(interp_linear_x[vsg_masks_x[s]]) * 1e6)
            vsg_history_y[s].append(np.nanmean(interp_linear_y[vsg_masks_y[s]]) * 1e6)

        exx_sg_lin   = np.nanmean(interp_linear_x[mask_sg_x]) * 1e6
        eyy_sg_lin   = np.nanmean(interp_linear_y[mask_sg_y]) * 1e6

        exx_full_lin = np.nanmean(interp_linear_x) * 1e6
        eyy_full_lin = np.nanmean(interp_linear_y) * 1e6

        results['sg_linear'].append(exx_sg_lin)
        results['sg_nurbs'].append(np.nanmean(interp_nurbs_x[mask_sg_x]) * 1e6)
        results['full_raw'].append(np.nanmean(sx_k) * 1e6)
        results['full_linear'].append(exx_full_lin)
        results['full_nurbs'].append(np.nanmean(interp_nurbs_x) * 1e6)

        results['eyy_sg_linear'].append(eyy_sg_lin)
        results['eyy_full_linear'].append(eyy_full_lin)

        # Out-of-plane corrected strain: (exx - eyy) / (1 + nu)
        results['corr_sg_linear'].append((exx_sg_lin - eyy_sg_lin) / (1.0 + nu))
        results['corr_full_linear'].append((exx_full_lin - eyy_full_lin) / (1.0 + nu))

        nu_eff = -eyy_full_lin / exx_full_lin if abs(exx_full_lin) > 1e-6 else np.nan
        results['nu_eff_full_linear'].append(nu_eff)

        save_level_comparison_map(
            k + 1, ref_img,
            grid_x_sx, grid_y_sx, interp_linear_x,
            grid_x_sy, grid_y_sy, interp_linear_y,
            gauge_box, fig_dir=fig_dir, dataset_name=dataset_name
        )

    # --- After the loop finishes ---
    results = {k: np.array(v) for k, v in results.items()}
    results['vsg']     = {s: np.array(vals) for s, vals in vsg_history_x.items()}
    results['vsg_eyy'] = {s: np.array(vals) for s, vals in vsg_history_y.items()}

    # 3. Print summary table & generate graphs
    print_summary_table(results, sg_up, sg_btm, sg_avg, dataset_name)
    plot_all_methods_comparison(results, sg_up, sg_btm, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    plot_transverse_comparison(results, fig_dir=fig_dir, dataset_name=dataset_name)
    
    # plot_combined_oop_corrected_comparison(results, sg_up, sg_btm, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    # plot_vsg_sensitivity(results, sg_up, sg_btm, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    # plot_vsg_sensitivity_eyy(results, fig_dir=fig_dir, dataset_name=dataset_name)
    # print_consistency_checks(results, sg_up, sg_btm, sg_avg, dataset_name)

if __name__ == '__main__':
    run_pipeline("Tom_Andy")
    # run_pipeline("Defne_Giorgia")

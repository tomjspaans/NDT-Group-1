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
    plot_oop_bias_consistency,
    plot_all_levels_field_with_grid,
    plot_single_e_error_correction,
    plot_transverse_sg_box_only
)


def print_summary_table(results, sg_up, sg_btm, sg_avg, dataset_name):
    """Prints longitudinal, transverse, and out-of-plane corrected strain tables."""
    num_frames = len(results['sg_linear'])
    nu = config.POISSON_RATIO

    print(f"\n=== [{dataset_name}] STRAIN COMPARISON (nu={nu}) vs. STRAIN GAUGES [ue] ===")
    print(
        f"{'Test':<6} | {'SG exx Lin':>10} | {'SG exx NURBS':>12} | "
        f"{'SG eyy Lin':>10} | {'SG Corr Lin':>11} | "
        f"{'SG UP':>7} | {'SG BTM':>7} | {'SG Mean':>8}"
    )
    print("-" * 92)
    for i in range(num_frames):
        print(
            f"Test {i+1:<1} | {results['sg_linear'][i]:10.2f} | {results['sg_nurbs'][i]:12.2f} | "
            f"{results['eyy_sg_linear'][i]:10.2f} | {results['corr_sg_linear'][i]:11.2f} | "
            f"{sg_up[i]:7.1f} | {sg_btm[i]:7.1f} | {sg_avg[i]:8.1f}"
        )


def print_consistency_checks(results, sg_up, sg_btm, sg_avg, dataset_name, vsg_scale=1.5):
    """
    Verifies OOP bias cancellation and physical Z-shift [mm] using SG Mean
    (pure axial membrane strain) as the physical reference.
    """
    nu = config.POISSON_RATIO
    z_mm = 520.0

    print(f"\n=== [{dataset_name}] OOP CONSISTENCY CHECKS vs. SG MEAN (VSG {vsg_scale:.1f}x) ===")
    print(
        f"{'Test':<6} | {'SG Mean':>8} | {'BTM/UP':>6} | "
        f"{'e_oop_x':>9} | {'e_oop_y':>9} | {'Diff (y-x)':>10} | "
        f"{'dZ_x [mm]':>9} | {'dZ_y [mm]':>9} | {'Corr exx':>9}"
    )
    print("-" * 96)

    for i in range(len(sg_avg)):
        ratio = (sg_btm[i] / sg_up[i]) if abs(sg_up[i]) > 1e-6 else np.nan

        exx = results['vsg'][vsg_scale][i]
        eyy = results['vsg_eyy'][vsg_scale][i]

        # Referenced to SG Mean (pure axial strain, angular/bending offset cancelled)
        e_oop_x = exx - sg_avg[i]
        e_oop_y = eyy + nu * sg_avg[i]
        dz_x_mm = -z_mm * (e_oop_x * 1e-6)
        dz_y_mm = -z_mm * (e_oop_y * 1e-6)
        corr_exx = (exx - eyy) / (1.0 + nu)

        print(
            f"Test {i+1:<1} | {sg_avg[i]:8.1f} | {ratio:6.3f} | "
            f"{e_oop_x:9.1f} | {e_oop_y:9.1f} | {(e_oop_y - e_oop_x):10.1f} | "
            f"{dz_x_mm:9.2f} | {dz_y_mm:9.2f} | {corr_exx:9.1f}"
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

    # 2. Process all load levels (keeping all original keys intact)
    keys = [
        'sg_linear', 'sg_nurbs', 'full_raw', 'full_linear', 'full_nurbs',
        'eyy_sg_linear', 'eyy_full_linear',
        'corr_sg_linear', 'corr_full_linear', 'nu_eff_full_linear',
        'e_oop_x_mean', 'e_oop_y_mean', 'dz_x_mean_mm', 'dz_y_mean_mm', 'e_error_full', 'corr_exx_full', 'corr_eyy_full','e_error_sg', 'corr_exx_sg', 'corr_eyy_sg'
    ]
    results = {k: [] for k in keys}
    num_frames = strain_x_all.shape[2]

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

    z_mm = 520.0
    interp_exx_all = []
    interp_eyy_all = []

    for k in range(num_frames):
        sx_k = strain_x_all[:, :, k]
        sy_k = strain_y_all[:, :, k]

        # Longitudinal & Transverse interpolation
        interp_linear_x = interpolate_bilinear(x_sx, y_sx, sx_k, grid_x_sx, grid_y_sx)
        interp_nurbs_x  = interpolate_nurbs_bspline(x_sx, y_sx, sx_k, xq_x, yq_x, degree=3)
        interp_linear_y = interpolate_bilinear(x_sy, y_sy, sy_k, grid_x_sy, grid_y_sy)

        interp_exx_all.append(interp_linear_x)
        interp_eyy_all.append(interp_linear_y)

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

        results['corr_sg_linear'].append((exx_sg_lin - eyy_sg_lin) / (1.0 + nu))
        results['corr_full_linear'].append((exx_full_lin - eyy_full_lin) / (1.0 + nu))

        nu_eff = -eyy_full_lin / exx_full_lin if abs(exx_full_lin) > 1e-6 else np.nan
        results['nu_eff_full_linear'].append(nu_eff)

        # OOP consistency check referenced to SG Mean
        exx_ref = vsg_history_x[1.5][-1]
        eyy_ref = vsg_history_y[1.5][-1]
        e_oop_x = exx_ref - sg_avg[k]
        e_oop_y = eyy_ref + nu * sg_avg[k]

        # Single isotropic out-of-plane error (Hoult et al., 2013) on full-grid linear averages
        e_error = (nu * exx_sg_lin + eyy_sg_lin) / (1.0 + nu)
        # Inside the `for k in range(num_frames):` loop:
        e_error_sg = (nu * exx_sg_lin + eyy_sg_lin) / (1.0 + nu)

        results['e_error_sg'].append(e_error_sg)
        results['corr_exx_sg'].append(exx_sg_lin - e_error_sg)
        results['corr_eyy_sg'].append(eyy_sg_lin - e_error_sg)

        results['e_oop_x_mean'].append(e_error)
        results['e_oop_y_mean'].append(e_error)
        results['dz_x_mean_mm'].append(-z_mm * (e_error * 1e-6))
        results['dz_y_mean_mm'].append(-z_mm * (e_error * 1e-6))


        results['e_error_full'].append(e_error)
        results['corr_exx_full'].append(exx_full_lin - e_error)
        results['corr_eyy_full'].append(eyy_full_lin - e_error)

        save_level_comparison_map(
            k + 1, ref_img,
            grid_x_sx, grid_y_sx, interp_linear_x,
            grid_x_sy, grid_y_sy, interp_linear_y,
            gauge_box, fig_dir=fig_dir, dataset_name=dataset_name
        )

    results = {k: np.array(v) for k, v in results.items()}
    results['vsg']     = {s: np.array(vals) for s, vals in vsg_history_x.items()}
    results['vsg_eyy'] = {s: np.array(vals) for s, vals in vsg_history_y.items()}

    # 3. Print summary tables & generate figures
    print_summary_table(results, sg_up, sg_btm, sg_avg, dataset_name)
    print_consistency_checks(results, sg_up, sg_btm, sg_avg, dataset_name, vsg_scale=1.5)

    # In main.py — replace the commented plotting block at the end of run_pipeline():
    # plot_all_methods_comparison(results, sg_up, sg_btm, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    # plot_transverse_comparison(results, sg_avg=sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    plot_combined_oop_corrected_comparison(results, sg_up, sg_btm, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    # plot_vsg_sensitivity(results, sg_up, sg_btm, sg_avg, ref_img=ref_img, gauge_box=gauge_box, fig_dir=fig_dir, dataset_name=dataset_name)
    # plot_vsg_sensitivity_eyy(results, fig_dir=fig_dir, dataset_name=dataset_name)
    plot_oop_bias_consistency(results, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)
    # plot_all_levels_field_with_grid(ref_img,grid_x_sx, grid_y_sx, interp_exx_all, x_sx, y_sx, grid_x_sy, grid_y_sy, interp_eyy_all, x_sy, y_sy, gauge_box, fig_dir=fig_dir, dataset_name=dataset_name)
    plot_transverse_sg_box_only(results, fig_dir=fig_dir, dataset_name=dataset_name)
    plot_single_e_error_correction(results, sg_avg, fig_dir, dataset_name)

if __name__ == '__main__':
    # run_pipeline("Tom_Andy")
    run_pipeline("Defne_Giorgia")
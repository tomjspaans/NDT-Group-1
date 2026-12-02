import numpy as np
import config
from data_loader import (
    load_dic_dataset,
    compute_strain_midpoints,
    create_query_grid,
    get_gauge_bounding_box,
)
from interpolators import interpolate_bilinear, interpolate_nurbs_bspline
from plotter import save_level_comparison_map, plot_all_methods_comparison


def print_summary_table(results, sg_up, sg_btm, sg_avg, dataset_name):
    """Prints a formatted microstrain comparison table to the terminal."""
    num_frames = len(results['sg_linear'])
    print(f"\n=== [{dataset_name}] STRAIN COMPARISON: SG BOX vs. SG COL vs. TRIMMED (-10 COLS) vs. FULL GRID vs. STRAIN GAUGES [ue] ===")
    print(
        f"{'Test':<6} | {'SG Lin':>8} | {'SG NURBS':>8} | {'Col Lin':>8} | "
        f"{'Trim Raw':>8} | {'Trim Lin':>8} | {'Full Raw':>8} | "
        f"{'SG UP':>7} | {'SG BTM':>7} | {'SG Mean':>8}"
    )
    print("-" * 106)
    for i in range(num_frames):
        print(
            f"Test {i+1:<1} | {results['sg_linear'][i]:8.2f} | {results['sg_nurbs'][i]:8.2f} | "
            f"{results['col_linear'][i]:8.2f} | {results['trim_raw'][i]:8.2f} | "
            f"{results['trim_linear'][i]:8.2f} | {results['full_raw'][i]:8.2f} | "
            f"{sg_up[i]:7.1f} | {sg_btm[i]:7.1f} | {sg_avg[i]:8.1f}"
        )


def run_pipeline(dataset_name):
    ds       = config.DATASETS[dataset_name]
    data_dir = ds["data_dir"]
    fig_dir  = ds["fig_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)  # Creates .../figures automatically if missing

    sg_up  = ds["sg_up"]
    sg_btm = ds["sg_btm"]
    sg_avg = 0.5 * (sg_up + sg_btm)

    # 1. Load data & build coordinate grids
    pi, pj, strain_x_all, _, ref_img = load_dic_dataset(data_dir)
    x_sx, y_sx, _, _ = compute_strain_midpoints(pi, pj)
    xq_x, yq_x, grid_x_sx, grid_y_sx = create_query_grid(x_sx, y_sx)
    gauge_box = get_gauge_bounding_box(pi, pj)

    # Mask A: Local strain gauge footprint (both x and y bounded)
    mask_sg = (
        (grid_x_sx >= gauge_box[0]) & (grid_x_sx <= gauge_box[1]) &
        (grid_y_sx >= gauge_box[2]) & (grid_y_sx <= gauge_box[3])
    )

    # Mask B: Whole vertical column spanning the SG x-width (all y across coupon width)
    mask_col = (grid_x_sx >= gauge_box[0]) & (grid_x_sx <= gauge_box[1])

    # Mask C: Trimmed ROI (10 columns cropped off both left and right ends)
    trim_cols  = 10
    x_trim_min = x_sx[:, trim_cols].min()
    x_trim_max = x_sx[:, -(trim_cols + 1)].max()
    mask_trim  = (grid_x_sx >= x_trim_min) & (grid_x_sx <= x_trim_max)

    # 2. Process all load levels
    keys = [
        'sg_linear', 'sg_nurbs',
        'col_linear', 'col_nurbs',
        'trim_raw', 'trim_linear', 'trim_nurbs',
        'full_raw', 'full_linear', 'full_nurbs'
    ]
    results = {k: [] for k in keys}
    num_frames = strain_x_all.shape[2]

    for k in range(num_frames):
        sx_k = strain_x_all[:, :, k]

        interp_linear = interpolate_bilinear(x_sx, y_sx, sx_k, grid_x_sx, grid_y_sx)
        interp_nurbs  = interpolate_nurbs_bspline(x_sx, y_sx, sx_k, xq_x, yq_x, degree=3)

        # Store values converted to microstrain [ue]
        results['sg_linear'].append(np.nanmean(interp_linear[mask_sg]) * 1e6)
        results['sg_nurbs'].append(np.nanmean(interp_nurbs[mask_sg]) * 1e6)

        results['col_linear'].append(np.nanmean(interp_linear[mask_col]) * 1e6)
        results['col_nurbs'].append(np.nanmean(interp_nurbs[mask_col]) * 1e6)

        results['trim_raw'].append(np.nanmean(sx_k[:, trim_cols:-trim_cols]) * 1e6)
        results['trim_linear'].append(np.nanmean(interp_linear[mask_trim]) * 1e6)
        results['trim_nurbs'].append(np.nanmean(interp_nurbs[mask_trim]) * 1e6)

        results['full_raw'].append(np.nanmean(sx_k) * 1e6)
        results['full_linear'].append(np.nanmean(interp_linear) * 1e6)
        results['full_nurbs'].append(np.nanmean(interp_nurbs) * 1e6)

        save_level_comparison_map(
            k + 1, ref_img, grid_x_sx, grid_y_sx, interp_linear, interp_nurbs,
            gauge_box, fig_dir=fig_dir, dataset_name=dataset_name,
            trim_bounds=(x_trim_min, x_trim_max)
        )

    # Convert lists to NumPy arrays
    results = {k: np.array(v) for k, v in results.items()}

    # 3. Print table & plot combined comparison
    print_summary_table(results, sg_up, sg_btm, sg_avg, dataset_name)
    plot_all_methods_comparison(results, sg_up, sg_btm, sg_avg, fig_dir=fig_dir, dataset_name=dataset_name)


if __name__ == '__main__':
    # Run Tom & Andy's dataset:
    #run_pipeline("Tom_Andy")

    # Run Defne & Giorgia's dataset (uncomment or run together):
    run_pipeline("Defne_Giorgia")
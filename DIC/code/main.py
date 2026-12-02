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


def print_summary_table(results):
    """Prints a formatted microstrain comparison table to the terminal."""
    num_frames = len(results['sg_linear'])
    print("\n=== STRAIN COMPARISON: LOCAL SG BOX vs. FULL GRID vs. STRAIN GAUGES [ue] ===")
    print(f"{'Test':<6} | {'SG Lin':>8} | {'SG NURBS':>9} | {'Full Raw':>9} | {'Full Lin':>9} | {'Full NURBS':>10} | {'SG UP':>7} | {'SG BTM':>7} | {'SG Mean':>8}")
    print("-" * 92)
    for i in range(num_frames):
        print(
            f"Test {i+1:<1} | {results['sg_linear'][i]:8.2f} | {results['sg_nurbs'][i]:9.2f} | "
            f"{results['full_raw'][i]:9.2f} | {results['full_linear'][i]:9.2f} | {results['full_nurbs'][i]:10.2f} | "
            f"{config.SG_UP[i]:7.1f} | {config.SG_BTM[i]:7.1f} | {config.SG_AVG[i]:8.1f}"
        )


def run_pipeline():
    # 1. Load data & build coordinate grids
    pi, pj, strain_x_all, _, ref_img = load_dic_dataset()
    x_sx, y_sx, _, _ = compute_strain_midpoints(pi, pj)
    xq_x, yq_x, grid_x_sx, grid_y_sx = create_query_grid(x_sx, y_sx)
    gauge_box = get_gauge_bounding_box(pi, pj)

    mask_sg = (
        (grid_x_sx >= gauge_box[0]) & (grid_x_sx <= gauge_box[1]) &
        (grid_y_sx >= gauge_box[2]) & (grid_y_sx <= gauge_box[3])
    )

    # 2. Process all 5 load levels
    results = {k: [] for k in ['sg_linear', 'sg_nurbs', 'full_raw', 'full_linear', 'full_nurbs']}
    num_frames = strain_x_all.shape[2]

    for k in range(num_frames):
        sx_k = strain_x_all[:, :, k]

        interp_linear = interpolate_bilinear(x_sx, y_sx, sx_k, grid_x_sx, grid_y_sx)
        interp_nurbs = interpolate_nurbs_bspline(x_sx, y_sx, sx_k, xq_x, yq_x, degree=3)

        # Store values converted to microstrain [ue]
        results['sg_linear'].append(np.nanmean(interp_linear[mask_sg]) * 1e6)
        results['sg_nurbs'].append(np.nanmean(interp_nurbs[mask_sg]) * 1e6)
        results['full_raw'].append(np.nanmean(sx_k) * 1e6)
        results['full_linear'].append(np.nanmean(interp_linear) * 1e6)
        results['full_nurbs'].append(np.nanmean(interp_nurbs) * 1e6)

        save_level_comparison_map(
            k + 1, ref_img, grid_x_sx, grid_y_sx, interp_linear, interp_nurbs, gauge_box
        )

    # Convert lists to NumPy arrays
    results = {k: np.array(v) for k, v in results.items()}

    # 3. Print table & plot combined comparison
    print_summary_table(results)
    plot_all_methods_comparison(results)


if __name__ == '__main__':
    run_pipeline()
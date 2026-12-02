import numpy as np
import scipy.io as sio
from scipy.signal import correlate2d
from PIL import Image

# Load your files
pi = np.loadtxt('pi_00.txt')
pj = np.loadtxt('pj_00.txt')
sx_all = sio.loadmat('test_strain_x_all.mat')['strain_x_all']
ref_img = np.array(Image.open('test_00.bmp'))
# 1. Check Speckle Contrast & Average Speckle Diameter (FWHM of autocorrelation)
# Crop a clean 200x200 px speckle patch away from the strain gauge (e.g., x=400:600, y=850:1050)
patch = ref_img[850:1050, 400:600]
patch_norm = (patch - patch.mean()) / patch.std()
autocorr = correlate2d(patch_norm, patch_norm, mode='same')
center = autocorr.shape[0] // 2
profile = autocorr[center, center:] / autocorr[center, center]
# Radius where correlation drops below 0.5 -> diameter = 2 * radius
speckle_radius = np.argmax(profile < 0.5)
speckle_diameter_px = 2 * speckle_radius

print("=== 1. SPECKLE PATTERN QUALITY ===")
print(f"Grayscale intensity range (5th-95th percentile): {np.percentile(patch, 5):.1f} to {np.percentile(patch, 95):.1f} (ideal: wide spread, no 0 or 255 clipping)")
print(f"Estimated average speckle diameter: ~{speckle_diameter_px} px (ideal: 3 to 5 px)")

# 2. Check Grid Step Size & Strain Noise Floor in Clean Region (Cols 10 to 20)
dx_px = np.mean(np.diff(pj, axis=1))
dy_px = np.mean(np.diff(pi, axis=0))
print("\n=== 2. GRID SPACING ===")
print(f"Grid dimensions: {pi.shape[0]} rows x {pi.shape[1]} cols | Step: dx={dx_px:.1f} px, dy={dy_px:.1f} px (ideal step: 5-15 px)")

print("\n=== 3. STRAIN NOISE FLOOR & NaN CHECK PER LOAD LEVEL ===")
for k in range(sx_all.shape[2]):
    frame = sx_all[:, :, k]
    nan_pct = 100.0 * np.isnan(frame).sum() / frame.size
    clean_zone = frame[:, 10:20]  # Clean speckle region away from grips and central SG
    mean_ue = np.nanmean(clean_zone) * 1e6
    std_ue  = np.nanstd(clean_zone) * 1e6
    print(f"Level {k+1}: Clean Mean = {mean_ue:6.1f} ue | Spatial Noise (Std) = {std_ue:5.1f} ue | NaNs = {nan_pct:.1f}%")
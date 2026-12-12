"""
Experiment D - Strain gauge
Task 5, items 4 and 5:
    4. The measured strain at the maximum displacement
    5. The strain error (absolute and relative) at the maximum displacement

How to run:   python strain_and_error.py
No extra packages needed.

The script is split into numbered steps. Each step prints what it did,
so you can follow the numbers on screen while reading the code.
"""

# =============================================================================
# STEP 1 - The input numbers
# =============================================================================
# All of these come from the task text or from the last row of our data table
# (the maximum displacement, X = 26).

# Bridge output = signal 1 at the maximum displacement, and its STD.
# The task says: use the STD as the error of the bridge output.
V_out_mV = -29.884       # [mV]
V_out_std_mV = 0.777     # [mV]

# Excitation voltage = the voltage the power supply puts across the bridge.
V_ex = 15.00             # [V]
V_ex_error = 0.15        # [V]

# Gauge factor of the strain gauges. Its error is given in percent.
GF = 2.1                 # [-] (no unit)
GF_error_percent = 1.0   # [%]

print("STEP 1 - Inputs")
print(f"  Bridge output V_out = {V_out_mV} mV, error (STD) = {V_out_std_mV} mV")
print(f"  Excitation    V_ex  = {V_ex} V, error = {V_ex_error} V")
print(f"  Gauge factor  GF    = {GF}, error = {GF_error_percent} %")

# =============================================================================
# STEP 2 - Put everything in the same unit (volts)
# =============================================================================
# The strain formula divides V_out by V_ex. Both must be in volts,
# otherwise the answer is 1000 times too big.

V_out = V_out_mV / 1000          # mV -> V
V_out_error = V_out_std_mV / 1000

print("\nSTEP 2 - Convert to volts")
print(f"  V_out = {V_out:.6f} V, error = {V_out_error:.6f} V")

# =============================================================================
# STEP 3 - The strain  (Task 5, item 4)
# =============================================================================
# Formula from the reader for a half-bridge with two gauges on opposite
# sides of the strip:
#
#       strain = -2 * V_out / (GF * V_ex)
#
# Why the factor 2: when the strip bends, one gauge is stretched and the
# other is squashed by the same amount. Both effects add up in the bridge,
# so the bridge output is twice as big as with one gauge. The 2 undoes that.
#
# The minus sign is the reader's sign convention. With our negative V_out
# it makes the strain come out positive.

strain = -2 * V_out / (GF * V_ex)    # [-]  strain has no unit
strain_micro = strain * 1e6          # [microstrain], 1 microstrain = 1e-6

print("\nSTEP 3 - Strain")
print(f"  strain = -2 * ({V_out:.6f}) / ({GF} * {V_ex})")
print(f"         = {strain:.6e}")
print(f"         = {strain_micro:.1f} microstrain")

# =============================================================================
# STEP 4 - Relative error of each input
# =============================================================================
# Relative error = error / value. It says "how many percent off" each input
# can be. We use abs() because a relative error is always positive, even
# though V_out itself is negative.

rel_error_Vout = abs(V_out_error / V_out)
rel_error_Vex = V_ex_error / V_ex
rel_error_GF = GF_error_percent / 100

print("\nSTEP 4 - Relative error of each input")
print(f"  bridge output : {V_out_std_mV} / {abs(V_out_mV)}"
      f" = {rel_error_Vout * 100:.2f} %")
print(f"  excitation    : {V_ex_error} / {V_ex}"
      f" = {rel_error_Vex * 100:.2f} %")
print(f"  gauge factor  : given"
      f"         = {rel_error_GF * 100:.2f} %")

# =============================================================================
# STEP 5 - Combine them: total relative error  (Task 5, item 5)
# =============================================================================
# The strain formula only MULTIPLIES and DIVIDES the inputs
# (V_out on top, GF and V_ex underneath).
# Rule from the reader (Section 2.19, analytical approximate error method):
# for multiplication and division, the RELATIVE errors simply ADD UP.
#
#     relative error of strain = rel(V_out) + rel(V_ex) + rel(GF)
#
# The constant 2 and the minus sign have no error, so they don't count.

rel_error_strain = rel_error_Vout + rel_error_Vex + rel_error_GF

print("\nSTEP 5 - Total relative error of the strain")
print(f"  {rel_error_Vout * 100:.2f} % + {rel_error_Vex * 100:.2f} %"
      f" + {rel_error_GF * 100:.2f} % = {rel_error_strain * 100:.2f} %")

# =============================================================================
# STEP 6 - Absolute error
# =============================================================================
# Absolute error = relative error * the value itself.
# This gives the error in the same unit as the strain (microstrain).

abs_error_micro = rel_error_strain * abs(strain_micro)

print("\nSTEP 6 - Absolute error of the strain")
print(f"  {rel_error_strain * 100:.2f} % * {abs(strain_micro):.1f}"
      f" = {abs_error_micro:.1f} microstrain")

# =============================================================================
# STEP 7 - Which error is the biggest (the dominant one)?
# =============================================================================
# Compare the three contributions. Their share of the total tells you which
# input you would have to improve first to get a more accurate strain.

contributions = {
    "bridge output (STD of signal 1)": rel_error_Vout,
    "excitation voltage": rel_error_Vex,
    "gauge factor": rel_error_GF,
}

print("\nSTEP 7 - Share of each input in the total error")
for name, value in contributions.items():
    share = value / rel_error_strain * 100
    print(f"  {name:<33}: {value * 100:5.2f} %  ({share:4.1f} % of the total)")
dominant = max(contributions, key=contributions.get)
print(f"  -> dominant: {dominant}")

# =============================================================================
# STEP 8 - Check: push every input to its worst value and recompute
# =============================================================================
# This is the "worst case" idea from the reader (Section 2.20), done by
# brute force. The biggest possible strain happens when the top of the
# fraction is as big as possible and the bottom as small as possible.
# The answer should be close to Step 5. It is slightly higher, because
# Step 5 is a first-order approximation.

strain_max_micro = (2 * (abs(V_out) + V_out_error)
                    / ((GF * (1 - rel_error_GF)) * (V_ex - V_ex_error))) * 1e6
check_percent = (strain_max_micro / abs(strain_micro) - 1) * 100

print("\nSTEP 8 - Check with the worst-case inputs")
print(f"  largest possible strain = {strain_max_micro:.1f} microstrain")
print(f"  that is {check_percent:.2f} % above the measured value"
      f" (Step 5 gave {rel_error_strain * 100:.2f} %, so they agree)")

# =============================================================================
# RESULT - ready to copy into the report
# =============================================================================
print("\n" + "=" * 64)
print("RESULT")
print(f"  Strain at max displacement : {strain_micro:.0f} microstrain")
print(f"  Absolute error             : +/- {abs_error_micro:.0f} microstrain")
print(f"  Relative error             : {rel_error_strain * 100:.1f} %")
print(f"  So: strain = {strain_micro:.0f} +/- {abs_error_micro:.0f} microstrain"
      f"  ({rel_error_strain * 100:.1f} %)")
print(f"  Dominant error source      : {dominant}")
print("=" * 64)

# =============================================================================
# EXTRA (optional, for the discussion) - strain from the loading only
# =============================================================================
# Signal 1 already reads -14.802 mV with NO load (displacement 0), because
# the bridge is not perfectly balanced. So part of the -29.884 mV is that
# offset, not strain. Subtracting it gives the strain caused by the screw.
# The task asks for the value above; this is only extra insight.

V_zero_mV = -14.802
strain_load_micro = -2 * ((V_out_mV - V_zero_mV) / 1000) / (GF * V_ex) * 1e6

print("\nEXTRA - Strain caused by the loading only (offset removed)")
print(f"  bridge output change = {V_out_mV} - ({V_zero_mV})"
      f" = {V_out_mV - V_zero_mV:.3f} mV")
print(f"  strain from loading  = {strain_load_micro:.0f} microstrain")
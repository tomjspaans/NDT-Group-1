"""
AE4ASM108 – Experiment B: temperature and strain sensing with FBGs
Setup 2, 27 Nov 2026 (10:28 – 11:19). Sensors used: FBG_T and FBG_B1 (no FBG_B2).

What this script does
---------------------
 1. Reads the four interrogator CSV files and joins them into one time series.
 2. Averages the 1 kHz data into 1-second points (less noise, faster plots).
 3. Fig. 1  – λ of every grating versus time, with the plateau windows shaded.
 4. Table 1 – mean λpeak of FBG_T and FBG_B1 in every plateau window,
              plus the heating-minus-cooling difference (hysteresis).
  5. Fig. 2  – λpeak versus temperature, plus a linear fit on FBG_T
              -> temperature sensitivity (pm/°C) and temperature coefficient ξ.
              One figure per sensor (x = TEMP_SOURCE), plus a set-point version (2a).
 6. Fig. 3  – FBG_B1 "strain only": its thermal part (taken from FBG_T) is
              subtracted, then converted to microstrain with K = 1 - Pe.

The file is split into cells (# %%). In VS Code / Spyder you can run them one
by one; from a terminal just run  `python fbg_experiment2.py`.
Everything you may need to change is in cell 0.
"""

# %% 0. SETTINGS – edit these ------------------------------------------------
from pathlib import Path
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy import stats

# Folder containing the Wavelength_data_*.csv files (default: next to this script)
try:
    DATA_FOLDER = Path(__file__).resolve().parent
except NameError:                       # running inside Jupyter
    DATA_FOLDER = Path.cwd()
FILE_PATTERN = "Wavelength_data_*.csv"
OUT_FOLDER = DATA_FOLDER / "figures"

# Which column of the file is which sensor.
# All four gratings were on interrogator channel 3; only two of them moved:
#   wavelength 2 (~1540 nm): clean staircase that follows the hotplate -> FBG_T
#   wavelength 4 (~1560 nm): heats up AND bends with the strip       -> FBG_B1
#   wavelength 1 / 3 (~1530 / ~1550 nm): drift < 15 pm, not on the plate
SENSORS = {"FBG_T": "wavelength 2", "FBG_B1": "wavelength 4"}
UNUSED = {"grating 1530 nm": "wavelength 1", "grating 1550 nm": "wavelength 3"}

PE = 0.22                    # photo-elastic coefficient (given in the reader)
AVG_SECONDS = 1.0            # averaging interval for the 1 kHz data

# The plateau windows (STEPS) and the event times are in cell 2c: they were
# chosen after loading and inspecting the data (cell 2b).

# Temperature used for the FBG_T calibration. The thermocouple is taped on the
# plate next to FBG_T (see setup photo), so it measures the temperature FBG_T
# actually feels; the set-point is only the hotplate's target.
TEMP_SOURCE = "thermocouple"     # "setpoint" or "thermocouple"
REF_STEP = 0                 # reference state for Δλ and strain (30 °C, heating)
FIT_PHASES = ("up",)         # which plateaus enter the FBG_T calibration fit

# Plot style: thin lines, quiet grid, one fixed colour per sensor.
COLORS = {"FBG_T": "#257de0", "FBG_B1": "#f47230"}
GREYS = ["#7a7a7a", "#b3b3b3"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.edgecolor": "#888888", "axes.labelcolor": "#333333",
    "xtick.color": "#555555", "ytick.color": "#555555",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "lines.linewidth": 1.6, "legend.frameon": True,
})


# %% 1. LOAD AND JOIN THE FILES ------------------------------------------------
def load_interrogator_files(folder, pattern):
    """Read every CSV, keep timestamp + wavelength columns, join in time order."""
    files = sorted(folder.glob(pattern))          # the time is in the file name,
    if not files:                                 # so sorting = chronological
        raise FileNotFoundError(f"No {pattern} in {folder}. Set DATA_FOLDER.")
    wanted = {"receive_ts", "packet_ts"} | {f"wavelength {i}" for i in range(1, 9)}
    parts = []
    for f in files:
        # Line 1 = "Channel 3; Sensor 17; ...", line 2 is empty -> skip both.
        d = pd.read_csv(f, sep=";", skiprows=2, skipinitialspace=True,
                        usecols=lambda c: c.strip() in wanted)
        d.columns = [c.strip() for c in d.columns]
        parts.append(d)
        print(f"  {f.name}: {len(d):,} rows")
    df = pd.concat(parts, ignore_index=True)

    # Time axis. packet_ts is the interrogator clock in microseconds
    # (+1000 per sample = 1 kHz). It is a 32-bit counter, so add 2^32 if it wraps.
    ts = df["packet_ts"].to_numpy(np.int64)
    step = np.diff(ts)
    step[step < 0] += 2**32
    df["t"] = np.concatenate([[0], np.cumsum(step)]) / 1e6        # seconds

    start = dt.datetime.strptime(df["receive_ts"].iloc[0].strip(), "%d%b%YT%H%M%S.%f")
    print(f"  total {len(df):,} rows, {df['t'].iloc[-1]/60:.1f} min, "
          f"{len(df)/df['t'].iloc[-1]:.0f} Hz, largest gap {step.max()/1e3:.1f} ms")
    return df.drop(columns=["receive_ts", "packet_ts"]), start


print("Loading data ...")
raw, START = load_interrogator_files(DATA_FOLDER, FILE_PATTERN)
print("Recording started at", START.strftime("%H:%M:%S"))


# %% 2. AVERAGE TO 1-SECOND POINTS ---------------------------------------------
# 3 million points at 1 kHz is far more than a plot needs. Averaging blocks of
# 1 s keeps every slow (thermal) change and removes most of the ±3 pm noise.
cols = {**SENSORS, **UNUSED}
block = np.floor(raw["t"] / AVG_SECONDS).astype(int)
data = raw[["t", *cols.values()]].groupby(block).mean()
data = data.rename(columns={v: k for k, v in cols.items()})     # nicer names
OUT_FOLDER.mkdir(exist_ok=True)
data.to_csv(OUT_FOLDER / "fbg_1s_average.csv", index=False, float_format="%.6f")
t = data["t"].to_numpy()


# %% 2b. FIND WHEN THE KNOB WAS TURNED (used to choose the windows in 2c) -----
# Average FBG_T over 10-second blocks and look at how much it changes from one
# block to the next. While the plate holds a temperature the change is ~0-2 pm;
# right after a knob turn it jumps to 10-35 pm per 10 s. The slow cooling steps
# at the end change only a few pm per 10 s, so read this table together with
# Fig. 1 rather than relying on a fixed threshold.
d10 = data.groupby((data["t"] // 10) * 10)["FBG_T"].mean()
shift_pm = (d10 - d10.iloc[0]) * 1e3        # shift from the start [pm]
change_pm = shift_pm.diff()                 # change from the previous block [pm]
print(pd.DataFrame({"shift [pm]": shift_pm,
                    "change per 10 s [pm]": change_pm}).round(1).to_string())


# %% 2c. PLATEAU WINDOWS AND EVENTS (chosen from 2b + the lab sheet) ----------
# The table in 2b shows knob turns at about 232, 378, 600 and 790 s (up) and
# 1005, 1240, 1420 and 2490 s (down). The recording starts with the plate
# already at 30 °C, so that sequence matches the lab sheet: 30-40-50-60-70 up,
# then 60-50-40-30 down.
# One line per hotplate step:
#   phase : "up" (heating) or "down" (cooling)
#   T_set : hotplate set-point [°C]
#   T_tc  : thermocouple reading written on the sheet [°C]
#   t0,t1 : averaging window, seconds after the start of the recording =
#           the last 60 s of each hold, just before the knob was turned again.
#           Clock time in the comments = 10:28:10 + t.
STEPS = [
    dict(phase="up",   T_set=30, T_tc=21.7, t0=170,  t1=230),    # 10:31:00–10:32:00
    dict(phase="up",   T_set=40, T_tc=28.5, t0=315,  t1=375),    # 10:33:25–10:34:25
    dict(phase="up",   T_set=50, T_tc=36.2, t0=535,  t1=595),    # 10:37:05–10:38:05
    dict(phase="up",   T_set=60, T_tc=44.1, t0=725,  t1=785),    # 10:40:15–10:41:15
    dict(phase="up",   T_set=70, T_tc=51.8, t0=940,  t1=1000),   # 10:43:50–10:44:50
    dict(phase="down", T_set=60, T_tc=51.4, t0=1175, t1=1235),   # 10:47:45–10:48:45
    dict(phase="down", T_set=50, T_tc=40.6, t0=1355, t1=1415),   # 10:50:45–10:51:45
    dict(phase="down", T_set=40, T_tc=28.8, t0=2420, t1=2480),   # 11:08:30–11:09:30
    dict(phase="down", T_set=30, T_tc=22.1, t0=3000, t1=3060),   # 11:18:10–11:19:10
]

# Moment the knob was turned down after the 70 °C hold. Everything after it
# counts as "cooling" in Fig. 3.
COOLDOWN_START = 1005

# Things seen in the data that are not temperature (marked in the figures).
B1_JUMP = 1603               # s; FBG_B1 jumped here, its later values are shifted
EVENTS = [
    (1018, "touched (lab sheet)"),
    (B1_JUMP, "FBG_B1 jump"),
]


def clock(seconds, fmt="%H:%M"):
    """Seconds after start -> wall-clock time, to match your lab notes."""
    return (START + dt.timedelta(seconds=float(seconds))).strftime(fmt)


def nm_axis(a):
    """Show 1540.20 instead of '0.20 +1.54e3' on a wavelength axis."""
    a.ticklabel_format(axis="y", useOffset=False, style="plain")


CLOCK_TICKS = FuncFormatter(lambda x, _: f"{x:.0f}")


def mark_windows_and_events(ax, label=True):
    """Grey bands for the plateau windows, dotted lines for the events."""
    for s in STEPS:
        ax.axvspan(s["t0"], s["t1"], color="#000000", alpha=0.07, lw=0)
        if label:
            txt = f"{s['T_set']}{'↑' if s['phase'] == 'up' else '↓'}"
            ax.text((s["t0"] + s["t1"]) / 2, 1.0, txt, transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=8, color="#555555")
    for te, _ in EVENTS:
        ax.axvline(te, color="#555555", ls=":", lw=1)


# %% 3. FIGURE 1 – WAVELENGTH VERSUS TIME --------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(10, 8.5), sharex=True,
                       gridspec_kw={"height_ratios": [1, 1, 0.6]})
for a, name in zip(ax[:2], SENSORS):
    a.plot(t, data[name], color=COLORS[name])
    a.set_ylabel(f"λpeak {name} [nm]")
    nm_axis(a)
    a.set_title(f"{name}   (grey bands = averaging windows, labels = set-point °C)",
                loc="left", fontsize=10, color="#333333", pad=14)
    mark_windows_and_events(a)
for te, txt in EVENTS:
    ax[1].annotate(f"{txt}\n{clock(te)}", (te, 0.97), xycoords=("data", "axes fraction"),
                   xytext=(4, 0), textcoords="offset points", fontsize=8,
                   color="#555555", va="top")
# The two unused gratings: a check of how stable the interrogator itself is.
for (name, _), c in zip(UNUSED.items(), GREYS):
    ax[2].plot(t, (data[name] - data[name].iloc[:60].mean()) * 1e3, color=c, lw=1, label=name)
ax[2].set_ylabel("Δλ [pm]")
ax[2].set_title("Gratings not on the hotplate (interrogator stability)", loc="left",
                fontsize=10, color="#333333")
ax[2].legend(loc="upper left", fontsize=8)
ax[2].xaxis.set_major_formatter(CLOCK_TICKS)
ax[2].set_xlabel("time since start of recording [s]")
fig.tight_layout()
fig.savefig(OUT_FOLDER / "fig1_time_series.png")

# Separate figures, one per sensor, for the report template ---------------------
LABEL_Y = {"FBG_T": (0.03, "bottom"), "FBG_B1": (0.97, "top")}   # where event labels go
for name in SENSORS:
    fig_s, a = plt.subplots(figsize=(7.5, 3.4))
    a.plot(t, data[name], color=COLORS[name])
    a.set_ylabel(f"λpeak {name} [nm]")
    nm_axis(a)
    a.set_title(name, loc="left", fontsize=10, color="#333333", pad=14)
    mark_windows_and_events(a)
    y, va = LABEL_Y[name]
    for te, txt in EVENTS:
        a.annotate(f"{txt}\n{clock(te)}", (te, y), xycoords=("data", "axes fraction"),
                   xytext=(4, 0), textcoords="offset points", fontsize=8,
                   color="#555555", va=va)
    a.xaxis.set_major_formatter(CLOCK_TICKS)
    a.set_xlabel("time since start of recording [s]")
    fig_s.tight_layout()
    fig_s.savefig(OUT_FOLDER / f"fig1_{name}_time.png")


# %% 4. TABLE 1 – PLATEAU VALUES ------------------------------------------------
def temperature(s, source=TEMP_SOURCE):
    value = s["T_tc"] if source == "thermocouple" else s["T_set"]
    return np.nan if value is None else value


rows = []
for i, s in enumerate(STEPS):
    win = data[(data["t"] >= s["t0"]) & (data["t"] <= s["t1"])]
    row = dict(step=i, phase=s["phase"], T_set=s["T_set"], T_tc=s["T_tc"],
               window=f"{clock(s['t0'], '%H:%M:%S')}–{clock(s['t1'], '%H:%M:%S')}")
    for name in SENSORS:
        row[f"{name} [nm]"] = win[name].mean()
        row[f"{name} std [pm]"] = win[name].std() * 1e3   # how flat the window is
    rows.append(row)
table = pd.DataFrame(rows)

# Shifts relative to the reference plateau
ref = table.iloc[REF_STEP]
for name in SENSORS:
    table[f"Δλ {name} [pm]"] = (table[f"{name} [nm]"] - ref[f"{name} [nm]"]) * 1e3

pd.set_option("display.width", 220)
print("\nTable 1 – λpeak per plateau")
print(table.round(4).to_string(index=False))

# Same layout as the reader's Table 1: one row per set-point, up and down side by side
reader_table = table.pivot_table(index="T_set", columns="phase",
                                 values=[f"{n} [nm]" for n in SENSORS])
for name in SENSORS:
    reader_table[(f"hysteresis {name} [pm]", "down-up")] = (
        reader_table[(f"{name} [nm]", "down")] - reader_table[(f"{name} [nm]", "up")]) * 1e3
print("\nReader's Table 1 layout (hysteresis = cooling minus heating)")
print(reader_table.round(4).to_string())
reader_table.to_csv(OUT_FOLDER / "table1_reader_layout.csv", float_format="%.5f")


# %% 5. FBG_T CALIBRATION: SENSITIVITY AND ξ -------------------------------------
# Δλ = λB·ξ·ΔT  ->  λpeak is a straight line in T with slope λB·ξ.
# The slope in pm/°C is the temperature sensitivity; ξ = slope / λB.
lam_T_ref = ref["FBG_T [nm]"]


def calibrate(source):
    T = table.apply(temperature, axis=1, source=source)
    use = table["phase"].isin(FIT_PHASES) & T.notna()
    fit = stats.linregress(T[use], table.loc[use, "FBG_T [nm]"])
    print(f"\nFBG_T calibration vs {source} ({', '.join(FIT_PHASES)} plateaus, n = {use.sum()})")
    print(f"  temperature sensitivity = {fit.slope*1e3:.2f} ± {fit.stderr*1e3:.2f} pm/°C"
          f"   (R² = {fit.rvalue**2:.4f})")
    print(f"  temperature coefficient ξ = {fit.slope/lam_T_ref:.3e} 1/°C")
    return fit, T


fits = {src: calibrate(src) for src in ("setpoint", "thermocouple")}
fit, table["T"] = fits[TEMP_SOURCE]          # this one is used from here on
sens_T = fit.slope * 1e3                      # pm/°C
xi = fit.slope / lam_T_ref                    # 1/°C

# Strain: Δλ = λB·K·ε with K = 1 - Pe  ->  sensitivity S = λB·K (pm per µε)
K = 1 - PE
lam_B_ref = ref["FBG_B1 [nm]"]
S = lam_B_ref * K * 1e-3                      # nm * 1e-3 = pm/µε
print(f"\nUsing the {TEMP_SOURCE} calibration: {sens_T:.2f} pm/°C, ξ = {xi:.3e} 1/°C")
print(f"FBG_B1 strain: K = 1 - Pe = {K:.2f},  S = λB·K = {S:.3f} pm/µε")


# %% 6. FIGURE 2 – λpeak VERSUS TEMPERATURE --------------------------------------
def plot_lambda_vs_T(source, filename):
    f, T = fits[source]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, name in zip(ax, SENSORS):
        for phase, mk, ls, lbl in [("up", "o", "-", "heating"), ("down", "v", "--", "cooling")]:
            m = (table["phase"] == phase) & T.notna()
            p = table[m].assign(T=T[m]).sort_values("T")
            a.plot(p["T"], p[f"{name} [nm]"], ls=ls, lw=1, marker=mk, ms=7, color=COLORS[name],
                   mfc=COLORS[name] if phase == "up" else "white", mew=1.6, label=lbl)
        a.set_xlabel(f"temperature, {source} [°C]")
        a.set_ylabel(f"λpeak {name} [nm]")
        nm_axis(a)
        a.set_title(name, loc="left", fontsize=10, color="#333333")
    Tu = T[table["phase"].isin(FIT_PHASES)]
    Tf = np.array([Tu.min() - 2, Tu.max() + 2])
    ax[0].plot(Tf, f.intercept + f.slope * Tf, color="#333333", lw=1, ls=":",
               zorder=3, label="fit (heating)")
    ax[0].text(0.03, 0.97, f"fit: {f.slope*1e3:.1f} pm/°C\nξ = {f.slope/lam_T_ref*1e6:.2f}·10⁻⁶ /°C",
               transform=ax[0].transAxes, va="top", fontsize=9, color="#333333")
    for a in ax:
        a.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_FOLDER / filename)


plot_lambda_vs_T("setpoint", "fig2a_lambda_vs_T_setpoint.png")

# Separate figures, one per sensor 
# Uses the temperature chosen in cell 0 (TEMP_SOURCE) and its fit from cell 5.
T = table["T"]
for name in SENSORS:
    fig_s, a = plt.subplots(figsize=(6, 4))
    for phase, mk, ls, lbl in [("up", "o", "-", "heating"), ("down", "v", "--", "cooling")]:
        m = (table["phase"] == phase) & T.notna()
        p = table[m].assign(T=T[m]).sort_values("T")
        a.plot(p["T"], p[f"{name} [nm]"], ls=ls, lw=1, marker=mk, ms=7, color=COLORS[name],
               mfc=COLORS[name] if phase == "up" else "white", mew=1.6, label=lbl)
    if name == "FBG_T":                          # fit line + values only for FBG_T
        Tu = T[table["phase"].isin(FIT_PHASES)]
        Tf = np.array([Tu.min() - 2, Tu.max() + 2])
        a.plot(Tf, fit.intercept + fit.slope * Tf, color="#333333", lw=1, ls=":",
               zorder=3, label="fit (heating)")
        a.text(0.03, 0.97, f"fit: {sens_T:.1f} pm/°C\nξ = {xi*1e6:.2f}·10⁻⁶ /°C",
               transform=a.transAxes, va="top", fontsize=9, color="#333333")
    a.set_xlabel(f"temperature, {TEMP_SOURCE} [°C]")
    a.set_ylabel(f"λpeak {name} [nm]")
    nm_axis(a)
    a.set_title(name, loc="left", fontsize=10, color="#333333")
    a.legend(loc="lower right", fontsize=8)
    fig_s.tight_layout()
    fig_s.savefig(OUT_FOLDER / f"fig2_{name}_vs_T.png")


# %% 7. FBG_B1 STRAIN ONLY ------------------------------------------------------
# Assumption from the reader: FBG_T and FBG_B1 are at the same temperature and
# have the same ξ. Then the thermal shift of FBG_B1 is FBG_T's shift scaled by
# λB1/λT (because Δλ/λ = ξΔT is the same for both). The remainder is strain:
#   Δλ_strain = Δλ_B1 - (λB1/λT)·Δλ_T          ε = Δλ_strain / (λB1·K)
ratio = lam_B_ref / lam_T_ref


def strain_part(lam_B, lam_T):
    """Strain-only wavelength shift of FBG_B1 [nm] relative to the reference."""
    return (lam_B - lam_B_ref) - ratio * (lam_T - lam_T_ref)


table["Δλ strain B1 [pm]"] = strain_part(table["FBG_B1 [nm]"], table["FBG_T [nm]"]) * 1e3
table["λ B1 strain-only [nm]"] = lam_B_ref + table["Δλ strain B1 [pm]"] / 1e3
table["ε B1 [µε]"] = table["Δλ strain B1 [pm]"] / S
# Temperature of each plateau as measured by FBG_T (using the fit above)
table["T from FBG_T [°C]"] = (table["FBG_T [nm]"] - fit.intercept) / fit.slope

# Same thing for every second of the run
data["T_FBG"] = (data["FBG_T"] - fit.intercept) / fit.slope
data["eps"] = strain_part(data["FBG_B1"], data["FBG_T"]) * 1e3 / S
data["lam_strain"] = lam_B_ref + data["eps"] * S / 1e3

print(f"\nFBG_B1 strain only (relative to step {REF_STEP})")
print(table[["step", "phase", "T_set", "T_tc", "T from FBG_T [°C]", "Δλ strain B1 [pm]",
             "λ B1 strain-only [nm]", "ε B1 [µε]"]].round(3).to_string(index=False))
table.to_csv(OUT_FOLDER / "table1_plateaus.csv", index=False, float_format="%.5f")


# %% 8. FIGURE 3 – FBG_B1 DUE TO STRAIN ONLY ------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
c = COLORS["FBG_B1"]
# (a) λpeak (strain only) vs temperature. Thin line = every second of the run,
#     markers = plateau averages. x = temperature measured by FBG_T.
heat = data["t"] <= COOLDOWN_START
ax[0].plot(data.loc[heat, "T_FBG"], data.loc[heat, "lam_strain"], color=c, lw=0.8,
           alpha=0.45, label="every second, heating")
ax[0].plot(data.loc[~heat, "T_FBG"], data.loc[~heat, "lam_strain"], color=c, lw=0.8,
           alpha=0.45, ls="--", label="every second, cooling")
for phase, mk, lbl in [("up", "o", "heating plateaus"), ("down", "v", "cooling plateaus")]:
    p = table[table["phase"] == phase]
    ax[0].plot(p["T from FBG_T [°C]"], p["λ B1 strain-only [nm]"], ls="none", marker=mk, ms=7,
               color=c, mfc=c if phase == "up" else "white", mew=1.6, label=lbl)
ax[0].set_xlabel("temperature from FBG_T [°C]")
ax[0].set_ylabel("λpeak FBG_B1, strain only [nm]")
nm_axis(ax[0])
ax[0].set_title("FBG_B1 strain-only vs temperature", loc="left", fontsize=10, color="#333333")
ax[0].legend(loc="lower left", fontsize=8)
# (b) strain in microstrain over time
ax[1].plot(t, data["eps"], color=c)
ax[1].axhline(0, color="#999999", lw=0.8)
mark_windows_and_events(ax[1], label=False)      # grey = plateau windows
ax[1].xaxis.set_major_formatter(CLOCK_TICKS)
ax[1].set_xlabel("time since start [s]")
ax[1].set_ylabel("strain FBG_B1 [µε]")
ax[1].set_title(f"Bending strain over time (S = {S:.3f} pm/µε)", loc="left", fontsize=10,
                color="#333333")
fig.tight_layout()
fig.savefig(OUT_FOLDER / "fig3_B1_strain_only.png")


# %% 9. HYSTERESIS AT EQUAL TEMPERATURE ----------------------------------------
# Comparing heating and cooling at the same SET-POINT is not a fair test: on the
# way down the plate and the strip were not at the same temperature as on the
# way up. Hysteresis has to be judged at the same ACTUAL temperature.
# Nobody wrote down values at equal temperature, but we can construct them:
# draw a line through the heating plateaus and read it at the temperature of
# each cooling plateau (linear interpolation). Gap = cooling - heating.
#   FBG_T : thermometer = thermocouple (the only independent one we have)
#   FBG_B1: thermometer = FBG_T (the reader's same-temperature assumption)
# Note: the thermocouple was read at the end of each hold, so it matches the
# λ averaging window (last 60 s of the hold).
up, down = table["phase"] == "up", table["phase"] == "down"


def gap_at_equal_T(x, y):
    """Cooling value minus the heating curve read at the same temperature x."""
    xu, yu = x[up].to_numpy(float), y[up].to_numpy(float)
    order = np.argsort(xu)
    xd, yd = x[down].to_numpy(float), y[down].to_numpy(float)
    heating_at_xd = np.interp(xd, xu[order], yu[order])
    inside = (xd >= xu.min() - 0.5) & (xd <= xu.max() + 0.5)   # no extrapolation
    return np.where(inside, yd - heating_at_xd, np.nan)


hyst = table.loc[down, ["T_set", "T_tc", "T from FBG_T [°C]"]].copy()
same_setpoint = reader_table[("hysteresis FBG_T [pm]", "down-up")]
hyst["FBG_T gap, same set-point [pm]"] = hyst["T_set"].map(same_setpoint).to_numpy()
hyst["FBG_T gap, same thermocouple T [pm]"] = gap_at_equal_T(table["T_tc"], table["FBG_T [nm]"]) * 1e3
hyst["  as °C"] = hyst["FBG_T gap, same thermocouple T [pm]"] / sens_T
hyst["FBG_B1 gap, same FBG_T temp [pm]"] = gap_at_equal_T(table["T from FBG_T [°C]"],
                                                          table["FBG_B1 [nm]"]) * 1e3
hyst["  as µε"] = hyst["FBG_B1 gap, same FBG_T temp [pm]"] / S
hyst["after B1 jump?"] = [STEPS[i]["t0"] > B1_JUMP for i in hyst.index]
print("\nHysteresis judged at equal temperature (cooling minus heating)")
print(hyst.round(1).to_string(index=False))
hyst.to_csv(OUT_FOLDER / "hysteresis_equal_T.csv", index=False, float_format="%.3f")

print(f"\nFigures and tables saved in {OUT_FOLDER}")
plt.show()
# Fireball-Model
Full code
#pion+
import os
import numpy as np
import matplotlib.pyplot as plt

# ---------------- constants ----------------
m = 0.140          # pion/proton mass (GeV)
#t_fm = 5.0
SCALE_CONST = 5.068**3 / (2*np.pi)**4

# integration accuracy (quadrature points per dimension)
N_INT = 24   # increase to 24 for more accuracy (slower)

# ---------------- per-system parameter sets ----------------
systems = {
    "7.7": {"T": 0.125, "A": 0.250000, "B":  0.004000, "v_inf":0.450000, "delta_v":0.100001,
            "z0": 1.476, "v0":0.310000, "mu": 0.0,"t_fm":9},
    "11.5": {"T": 0.127, "A": 0.360000, "B":0.009000, "v_inf":0.460000, "delta_v": 0.100000,
             "z0": 0.989, "v0":0.320000, "mu": 0.0,"t_fm":9.5},
    "19.6": {"T": 0.130, "A":0.450000, "B":0.01500, "v_inf":0.470000, "delta_v":0.100001,
             "z0": 0.58 , "v0":0.343031, "mu": 0.0,"t_fm":10},
    "27": {"T": 0.132, "A":0.47, "B":0.017000, "v_inf":0.480000, "delta_v":0.100000,
             "z0": 0.42105 , "v0": 0.350000, "mu": 0.0,"t_fm":10.4},
    "39": {"T":  0.133, "A":0.500000, "B": 0.019000, "v_inf":0.500000, "delta_v":0.100000,
           "z0": 0.2915, "v0":0.40000, "mu": 0.0,"t_fm":10.5}
}

# ---------------- observed Z (pT spectra) ----------------
observed_Z = {
    "7.7": np.array([
        [0.275,21.0769],[0.325,14.9821],[0.375,10.8014],[0.425,7.9493],
        [0.475,5.9289],[0.525,4.3899],[0.575,3.3012],[0.625,2.4876],
        [0.675,1.8333],[0.725,1.406],[0.45,6.843],[0.55,3.8193],
        [0.65,2.1613],[0.75,1.2549],[0.85,0.75],[0.95,0.4431],
        [1.05,0.2645],[1.15,0.1555],[1.25,0.0892],[1.35,0.0558],
        [1.45,0.0331],[1.55,0.0201],[1.65,0.0123],[1.75,0.007],
        [1.85,0.0046]
    ]),
    "11.5": np.array([
        [0.275,24.1868],[0.325,17.8139],[0.375,13.2879],[0.425,9.9317],
        [0.475,7.4374],[0.525,5.5883],[0.575,4.201],[0.625,3.1776],
        [0.675,2.3912],[0.725,1.8197],[0.45,8.4962],[0.55,4.8273],
        [0.65,2.7961],[0.75,1.6595],[0.85,0.9994],[0.95,0.6043],
        [1.05,0.3636],[1.15,0.2222],[1.25,0.1395],[1.35,0.0884],
        [1.45,0.0566],[1.55,0.0359],[1.65,0.022],[1.75,0.0131],
        [1.85,0.0086],[1.95,0.0057]
    ]),
    "19.6": np.array([
        [0.275,31.5583],[0.325,23.3714],[0.375,17.4781],[0.425,13.1607],
        [0.475,9.9216],[0.525,7.5204],[0.575,5.662],[0.625,4.2915],
        [0.675,3.2038],[0.725,2.415],[0.45,11.2564],[0.55,6.5378],
        [0.65,3.8131],[0.75,2.2572],[0.85,1.3745],[0.95,0.8337],
        [1.05,0.5186],[1.15,0.3219],[1.25,0.2073],[1.35,0.1316],
        [1.45,0.0865],[1.55,0.056],[1.65,0.0368],[1.75,0.0243],
        [1.85,0.016],[1.95,0.0104]
    ]),
    "27": np.array([
    [0.275, 33.6464],[0.325, 25.1501],[0.375, 18.9824],[0.425, 14.3796],
    [0.475, 10.9148],[0.525, 8.332],[0.575, 6.3724],[0.625, 4.8025],[0.675, 3.6975],
    [0.725, 2.8648],[0.45, 12.5789],[0.55, 7.3787],[0.65, 4.3403],[0.75, 2.6045],[0.85, 1.5886],[0.95, 0.9774],[1.05, 0.6141],
    [1.15, 0.3915],[1.25, 0.2501],[1.35, 0.1637],[1.45, 0.1081],
    [1.55, 0.0708],[1.65, 0.0471],[1.75, 0.0322],[1.85, 0.0218],[1.95, 0.0149]
]),
    "39": np.array([
        [0.275,35.8467],[0.325,26.8747],[0.375,20.1955],[0.425,15.325],
        [0.475,11.6697],[0.525,8.8866],[0.575,6.7815],[0.625,5.3432],
        [0.675,4.1107],[0.725,3.1941],[0.45,13.4413],[0.55,7.9107],
        [0.65,4.748],[0.75,2.9006],[0.85,1.801],[0.95,1.1257],
        [1.05,0.7172],[1.15,0.4655],[1.25,0.3051],[1.35,0.2021],
        [1.45,0.1345],[1.55,0.091],[1.65,0.0617],[1.75,0.043],
        [1.85,0.0298],[1.95,0.0209]
    ])
}

# ---------------- observed v2 ----------------
observed_v2 = {
    "7.7": np.array([
        [0.285,0.019088],[0.495,0.039269],[0.675,0.047876],
        [0.885,0.057843],[1.155,0.066756],[1.545,0.08286],[1.935,0.089575]
    ]),
    "11.5": np.array([
        [0.285,0.020229],[0.495,0.038134],[0.675,0.052558],[0.885,0.066114],
        [1.065,0.076089],[1.275,0.084905],[1.485,0.093152],[1.665,0.094724],
        [1.935,0.107344]
    ]),
    "19.6": np.array([
        [0.285,0.020047],[0.495,0.039304],[0.675,0.057117],[0.885,0.072395],
        [1.065,0.085656],[1.275,0.095523],[1.485,0.10471],[1.665,0.111428],
        [1.875,0.117715]
    ]),
    "27": np.array([
    [0.285, 0.020408],
    [0.495, 0.040493],
    [0.675, 0.059275],
    [0.885, 0.075982],
    [1.065, 0.089791],
    [1.275, 0.100898],
    [1.485, 0.110136]
]),
    "39": np.array([
        [0.285,0.02239],[0.495,0.042742],[0.675,0.062424],[0.885,0.079817],
        [1.065,0.094471],[1.275,0.106976],[1.485,0.11663],[1.665,0.125184],
        [1.875,0.131548]
    ])
}

# ---------------- data errors provided by user (interpreted as symmetric absolute errors) ----------------
observed_Z_err = {
    "7.7": np.abs(np.array([
        1.44738,1.00213,0.71055,0.51752,0.38352,0.28289,0.21224,0.1598,0.11776,0.09228,
        0.44389,0.24576,0.13866,0.08044,0.04809,0.02845,0.01706,0.01013,0.00596,0.00396,
        0.00266,0.00201,0.00123,0.00071,0.00048
    ])),
    "11.5": np.abs(np.array([
        1.66092,1.19155,0.8741,0.64657,0.48109,0.36007,0.27006,0.20403,0.15383,0.11769,
        0.55113,0.31061,0.17939,0.10638,0.06408,0.0388,0.02345,0.01448,0.00932,0.00626,
        0.00453,0.00358,0.0022,0.00131,0.00087,0.00058
    ])),
    "19.6": np.abs(np.array([
        2.16711,1.56328,1.14976,0.85679,0.64178,0.48455,0.36395,0.27546,0.20572,0.15499,
        0.73018,0.42068,0.24464,0.14469,0.08813,0.05354,0.03344,0.02097,0.01385,0.00932,
        0.00692,0.00558,0.00367,0.00242,0.0016,0.00105
    ])),
     "27": np.abs(np.array([
    2.31053,1.68228,1.24873,0.93616,0.70604,0.53685,0.40961,0.30827,0.23714,0.18365,0.81598,
    0.47479,0.27846,0.16696,0.10186,0.06277,0.0396,0.0255,0.01671,0.01159,
    0.00865,0.00705,0.00469,0.00321,0.00217,0.00148
])),
    "39": np.abs(np.array([
        2.4616,1.7976,1.32852,0.99769,0.75486,0.57258,0.43591,0.34296,0.26364,0.20479,
        0.87191,0.50901,0.30462,0.18593,0.11547,0.07228,0.04624,0.03032,0.02038,0.01431,
        0.01077,0.00906,0.00615,0.00428,0.00297,0.00209
    ]))
}

# v2 errors (symmetric) - if counts mismatch they'll be padded to match observations below
observed_v2_err = {
    "7.7": np.abs(np.array([0.001283]*7)),
    "11.5": np.abs(np.array([0.000527]*10)),
    "19.6": np.abs(np.array([0.00044]*13)),
    "27": np.abs(np.array([0.000221]*7)),
    "39": np.abs(np.array([0.000221]*9))  # use 9 to match observed_v2[39] entries
}

# ---------------- small helpers ----------------
def clean_and_sort_obs(arr):
    """Sort by pT and average duplicates if present. Expects shape (N,2)."""
    if arr is None or arr.size == 0:
        return np.array([])
    arr = np.array(arr, dtype=float)
    # group by pT with tolerance
    pts = arr[:,0]
    vals = arr[:,1]
    # sort
    order = np.argsort(pts)
    pts = pts[order]
    vals = vals[order]
    # merge duplicates within tiny tol
    merged_pts = []
    merged_vals = []
    i = 0
    tol = 1e-8
    while i < len(pts):
        j = i + 1
        group_vals = [vals[i]]
        while j < len(pts) and abs(pts[j] - pts[i]) <= tol:
            group_vals.append(vals[j])
            j += 1
        merged_pts.append(pts[i])
        merged_vals.append(np.mean(group_vals))
        i = j
    return np.column_stack([np.array(merged_pts), np.array(merged_vals)])

# ---------------- cached geometry per system ----------------
_cache = {}

# Model helper functions (as in your earlier code)
def a_t(t, A, v_inf, delta_v, B, a0=6.06):
    return a0 + v_inf*(t - (1 - np.exp(-A*t))/A) - delta_v*(t - (1 - np.exp(-B*t))/B)

def b_t(t, A, v_inf, delta_v, B, b0=3.5):
    return b0 + v_inf*(t - (1 - np.exp(-A*t))/A) + delta_v*(t - (1 - np.exp(-B*t))/B)

def da_dt(t, A, v_inf, delta_v, B):
    return v_inf*(1 - np.exp(-A*t)) - delta_v*(1 - np.exp(-B*t))

def db_dt(t, A, v_inf, delta_v, B):
    return v_inf*(1 - np.exp(-A*t)) + delta_v*(1 - np.exp(-B*t))

def J_u_theta(u, theta, a1):
    ch, sh = np.cosh(u), np.sinh(u)
    return a1**2 * (ch**2 * np.cos(theta)**2 + sh**2 * np.sin(theta)**2)

def is_monotonic(A, v_inf, delta_v, B, t_fm):
    t_test = np.linspace(0.1, t_fm, 50)
    return np.all(da_dt(t_test, A, v_inf, delta_v, B) > 0) and np.all(db_dt(t_test, A, v_inf, delta_v, B) > 0)

def build_cache_for_system(params, N=N_INT, Nz=N_INT):
    key = (
        params["A"], params["B"], params["v_inf"], params["delta_v"],
        params["t_fm"], params["v0"], params["z0"],
        params.get("a0", 6.06), params.get("b0", 3.5),
        N, Nz
    )
    if key in _cache:
        return _cache[key]

    A = params["A"]
    B = params["B"]
    v_inf = params["v_inf"]
    delta_v = params["delta_v"]
    t_fm = params["t_fm"]
    z0=params["z0"]
    v0 = params["v0"]
    a0 = params.get("a0", 6.06)
    b0 = params.get("b0", 3.5)

    # geometry at freeze-out
    at = a_t(t_fm, A, v_inf, delta_v, B, a0)
    bt = b_t(t_fm, A, v_inf, delta_v, B, b0)
    va = da_dt(t_fm, A, v_inf, delta_v, B)
    vb = db_dt(t_fm, A, v_inf, delta_v, B)

    ratio = np.clip(bt / at, -0.999999, 0.999999)
    u_max = max(np.arctanh(ratio), 1e-6)
    a1 = bt / np.sinh(u_max)

    # ------------------------
    # Gauss–Legendre nodes
    # ------------------------
    x_th, w_th = np.polynomial.legendre.leggauss(N)
    x_u,  w_u  = np.polynomial.legendre.leggauss(N)
    x_ph, w_ph = np.polynomial.legendre.leggauss(N)
    x_z,  w_z  = np.polynomial.legendre.leggauss(Nz)

    theta = np.pi * (x_th + 1.0)
    u     = 0.5 * (x_u + 1.0) * u_max
    phi   = np.pi * (x_ph + 1.0)

    z_max = params["z0"] + params["v0"] * t_fm
    z     = z_max * x_z

    w_theta = np.pi * w_th
    w_u     = 0.5 * u_max * w_u
    w_phi   = np.pi * w_ph
    w_z     = z_max * w_z

    TH, U, PH, Z = np.meshgrid(theta, u, phi, z, indexing='ij')
    WTH, WU, WPH, WZ = np.meshgrid(w_theta, w_u, w_phi, w_z, indexing='ij')

    W = WTH * WU * WPH * WZ

    ch = np.cosh(U)
    sh = np.sinh(U)

    rx = a1 * sh * np.cos(TH)
    ry = a1 * ch * np.sin(TH)
    r  = np.sqrt(rx**2 + ry**2) + 1e-12

    rBx = bt * np.cos(TH)
    rBy = at * np.sin(TH)
    rB  = np.sqrt(rBx**2 + rBy**2) + 1e-12

    ratioR = np.clip(r / rB, 0.0, 10.0)

    vx = ratioR * vb * np.cos(TH)
    vy = ratioR * va * np.sin(TH)

    cache = {
        "TH": TH, "U": U, "PH": PH, "Z": Z,
        "W": W,
        "vx": vx, "vy": vy,
        "ch": ch, "sh": sh,
        "a1": a1
    }

    _cache[key] = cache
    return cache


def build_base_for_PT(PT, params, mu, cache):
    TH = cache["TH"]
    U  = cache["U"]
    PH = cache["PH"]
    Z  = cache["Z"]
    W  = cache["W"]

    vx = cache["vx"]
    vy = cache["vy"]
    a1 = cache["a1"]

    E = np.sqrt(PT**2 + m**2)

    cosPH = np.cos(PH)
    sinPH = np.sin(PH)
    vdotp = PT * (vx * cosPH + vy * sinPH)

    v2 = np.clip(vx**2 + vy**2, 0.0, 0.9999)
    gamma = 1.0 / np.sqrt(1.0 - v2)

    # ---- spacetime rapidity
    z0 = params["z0"]
    v0 = params["v0"]
    t_fm = params["t_fm"]

    eta_s = np.arctanh(
        np.clip(Z * v0 / (z0 + v0 * t_fm), -0.999999, 0.999999)
    )
    cosh_eta = np.cosh(eta_s)

    expo = (gamma * (E * cosh_eta - vdotp) - mu) / params["T"]
    expo = np.clip(expo, -700, 700)

    f = 1.0 / (np.exp(expo) - 1.0 + 1e-12)

    base = (
        J_u_theta(U, TH, a1)
        * E* f
    )

    return base, W


def compute_Z_for_PT(PT, params, mu, N=N_INT, Nz=N_INT):
    cache = build_cache_for_system(params, N=N, Nz=Nz)
    base, W = build_base_for_PT(PT, params, mu, cache)
    integral = np.sum(base * W)
    return float(SCALE_CONST * integral)

def compute_v2_for_PT(PT, params, mu, N=N_INT, Nz=N_INT):
    cache = build_cache_for_system(params, N=N, Nz=Nz)
    base, W = build_base_for_PT(PT, params, mu, cache)
    PH = cache["PH"]
    num = np.sum(base * np.cos(2.0 * PH) * W)
    den = np.sum(base * W)
    return float(num / den) if abs(den) > 1e-20 else 0.0


# ---------------- prepare cleaned observed arrays ----------------
for key in list(observed_Z.keys()):
    observed_Z[key] = clean_and_sort_obs(observed_Z[key])

for key in list(observed_v2.keys()):
    observed_v2[key] = clean_and_sort_obs(observed_v2[key])

# align error arrays lengths with cleaned observations
for label in observed_Z_err:
    obs = observed_Z[label]
    errs = observed_Z_err[label]
    if obs.shape[0] != errs.shape[0]:
        n_obs = obs.shape[0]
        if errs.shape[0] > n_obs:
            observed_Z_err[label] = errs[:n_obs]
        else:
            pad_value = errs[-1] if errs.size>0 else 1e-6
            pad = np.full((n_obs - errs.shape[0],), pad_value)
            observed_Z_err[label] = np.concatenate([errs, pad])

for label in observed_v2_err:
    obs = observed_v2.get(label, np.array([]))
    errs = observed_v2_err[label]
    if obs.size != 0 and obs.shape[0] != errs.shape[0]:
        n_obs = obs.shape[0]
        if errs.shape[0] > n_obs:
            observed_v2_err[label] = errs[:n_obs]
        else:
            pad_value = errs[-1] if errs.size>0 else 1e-6
            pad = np.full((n_obs - errs.shape[0],), pad_value)
            observed_v2_err[label] = np.concatenate([errs, pad])

# ---------------- plotting (left: Z+chi2, right: v2) ----------------
outdir = "fit_results_plots"
os.makedirs(outdir, exist_ok=True)

# layout: 2 rows x 2 cols but right column will have v2 spanning both rows
# ====================== FIGURE 1: pT SPECTRA + χ² ======================
# ====================== FIGURE 1: Spectra + Ratio ======================

fig1 = plt.figure(figsize=(8,8))
gs = fig1.add_gridspec(2, 1, height_ratios=[3,1], hspace=0.15)

axZ = fig1.add_subplot(gs[0,0])               # top panel: spectra
axZ_ratio = fig1.add_subplot(gs[1,0], sharex=axZ)  # bottom panel: ratio

colors = {"7.7":"tab:blue", "11.5":"tab:orange",
          "19.6":"tab:green", "27":"black", "39":"tab:red"}

v2_linestyles = {"7.7":"-", "11.5":"--",
                 "19.6":"-.", "27":"-", "39":":"}

results = {}

for label in ["7.7","11.5","19.6","27","39"]:

    params = systems[label]
    obs = observed_Z.get(label, np.array([]))

    if obs.size == 0:
        print(f"WARNING: no Z data for {label}")
        continue

    PT_obs = obs[:,0]
    Z_obs = obs[:,1]
    Z_err = observed_Z_err.get(label, np.ones_like(Z_obs)*1e-6)
    Z_err = np.maximum(Z_err, 1e-12)

    mu_val = params.get("mu")

    # Smooth model curve
    PT_plot = np.linspace(PT_obs.min()*0.9,
                          PT_obs.max()*1.1, 120)

    Z_plot = np.array([
        compute_Z_for_PT(pt, params, mu_val, N=N_INT)
        for pt in PT_plot
    ])

    # Model at data points
    Z_model_at_data = np.array([
        compute_Z_for_PT(pt, params, mu_val, N=N_INT)
        for pt in PT_obs
    ])

    # protect against division by zero
    Z_model_at_data = np.maximum(Z_model_at_data, 1e-12)

    # ----------- TOP PANEL (Spectra) -----------
    axZ.errorbar(
        PT_obs, Z_obs,
        yerr=Z_err,
        fmt='o',
        markersize=6,
        markeredgewidth=1.2,
        ecolor=colors[label],
        elinewidth=1.6,
        capsize=4,
        color=colors[label],
        label=f"{label} GeV data",
        alpha=0.95
    )

    axZ.plot(PT_plot, Z_plot,
             color=colors[label], lw=1.8)

    # ----------- BOTTOM PANEL (Ratio) -----------
    ratio_Z = Z_obs / Z_model_at_data
    ratio_Z_err = Z_err / Z_model_at_data

    axZ_ratio.errorbar(
        PT_obs,
        ratio_Z,
        yerr=ratio_Z_err,
        fmt='o',
        markersize=6,
        markeredgewidth=1.2,
        ecolor=colors[label],
        elinewidth=1.6,
        capsize=4,
        color=colors[label],
        alpha=0.95
    )

    results.setdefault(label, {})["ratio_Z"] = ratio_Z


# ----------- Formatting FIGURE 1 -----------

axZ.set_yscale("log")
axZ.set_ylabel(r"$\frac{1}{2\pi p_T}\,\frac{d^2N}{dp_T\,dy_p}$", fontsize=14)
axZ.grid(True, which='both', alpha=0.25)

axZ_ratio.set_xlabel(r"$p_T$ (GeV)", fontsize=14)
axZ_ratio.set_ylabel(r"Data / Model", fontsize=14)
axZ_ratio.axhline(1.0, color='black', linestyle='--', linewidth=1.5)
axZ_ratio.grid(True, alpha=0.25)

for a in [axZ, axZ_ratio]:
    a.tick_params(axis='both', which='major',
                  direction='in', length=8, width=2.5,
                  labelsize=14, right=True, top=True)
    a.tick_params(axis='both', which='minor',
                  direction='in', length=4, width=1.5,
                  labelsize=12, right=True, top=True)
    a.minorticks_on()
    for spine in a.spines.values():
        spine.set_linewidth(2.5)

leg1 = axZ.legend(fontsize=12, frameon=True)
leg1.get_frame().set_edgecolor('black')
leg1.get_frame().set_linewidth(1.5)
leg1.get_frame().set_alpha(0.2)

plt.tight_layout()
plt.savefig(os.path.join(outdir, "spectra_ratio.png"), dpi=300)
print("Saved spectra + ratio figure")


# ====================== FIGURE 2: v2 + Ratio ======================

fig2 = plt.figure(figsize=(8,8))
gs2 = fig2.add_gridspec(2, 1, height_ratios=[3,1], hspace=0.15)

axv2 = fig2.add_subplot(gs2[0,0])
axv2_ratio = fig2.add_subplot(gs2[1,0], sharex=axv2)

for label in ["7.7","11.5","19.6","27","39"]:

    params = systems[label]
    obs_v2 = observed_v2.get(label, np.array([]))
    mu_val = params.get("mu", 0.0)

    PT_v2_grid = np.linspace(0.0, 2, 80)

    v2_plot = np.array([
        compute_v2_for_PT(pt, params, mu_val, N=N_INT)
        for pt in PT_v2_grid
    ])

    # model curve
    axv2.plot(
        PT_v2_grid,
        v2_plot,
        label=f"{label} GeV model",
        color=colors[label],
        linestyle=v2_linestyles[label],
        lw=2.0
    )

    if obs_v2.size != 0:

        PT_v2_obs = obs_v2[:,0]
        v2_obs_vals = obs_v2[:,1]
        v2_err = observed_v2_err.get(label,
                                     np.ones_like(v2_obs_vals))
        v2_err = np.maximum(v2_err, 1e-12)

        # model at data
        v2_model_at_data = np.array([
            compute_v2_for_PT(pt, params, mu_val, N=N_INT)
            for pt in PT_v2_obs
        ])

        v2_model_at_data = np.maximum(v2_model_at_data, 1e-12)

        ratio_v2 = v2_obs_vals / v2_model_at_data
        ratio_v2_err = v2_err / v2_model_at_data

        # data points (top panel)
        axv2.errorbar(
            PT_v2_obs,
            v2_obs_vals,
            yerr=v2_err,
            fmt='x',
            markersize=7,
            markeredgewidth=1.5,
            ecolor=colors[label],
            elinewidth=1.6,
            capsize=4,
            color=colors[label],
            alpha=0.95
        )

        # ratio panel
        axv2_ratio.errorbar(
            PT_v2_obs,
            ratio_v2,
            yerr=ratio_v2_err,
            fmt='o',
            markersize=6,
            markeredgewidth=1.2,
            ecolor=colors[label],
            elinewidth=1.6,
            capsize=4,
            color=colors[label],
            alpha=0.95
        )


# ----------- Formatting FIGURE 2 -----------

axv2.set_ylabel(r"$v_2$", fontsize=14)
axv2.grid(True, alpha=0.2)

axv2_ratio.set_xlabel(r"$p_T$ (GeV)", fontsize=14)
axv2_ratio.set_ylabel(r"Data / Model", fontsize=14)
axv2_ratio.axhline(1.0, color='black', linestyle='--', linewidth=1.5)
axv2_ratio.grid(True, alpha=0.25)

for a in [axv2, axv2_ratio]:
    a.tick_params(axis='both', which='major',
                  direction='in', length=8, width=2.5,
                  labelsize=14, right=True, top=True)
    a.tick_params(axis='both', which='minor',
                  direction='in', length=4, width=1.5,
                  labelsize=12, right=True, top=True)
    a.minorticks_on()
    for spine in a.spines.values():
        spine.set_linewidth(2.5)

leg2 = axv2.legend(fontsize=12, frameon=True)
leg2.get_frame().set_edgecolor('black')
leg2.get_frame().set_linewidth(1.5)
leg2.get_frame().set_alpha(0.2)

plt.tight_layout()
plt.savefig(os.path.join(outdir, "v2_ratio.png"), dpi=300)
print("Saved v2 + ratio figure")

plt.show()

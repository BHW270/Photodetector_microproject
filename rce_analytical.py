"""
Resonant-cavity-enhanced (RCE) photodetector: LIVE transfer-matrix model
========================================================================

Run with:  python rce_photodetector_live.py
Drag the sliders and the plot updates immediately.

Structure (top -> bottom):

    air | (H L)^N_top | spacer | absorber | spacer | (L H)^N_bot | GaAs substrate
        \_ top DBR _/ \________ lambda/2 cavity ________/ \_ bottom DBR _/

Physics used (equation numbers match the comments in the code):

  (1) Quarter-wave Bragg mirror:      d = lam0 / (4 n)
  (2) Half-wave resonant cavity:      sum(n_i d_i) = m * lam0 / 2
  (3) Absorption -> extinction coeff: alpha = 4 pi k / lam   =>   k = alpha lam / (4 pi)
  (4) Complex refractive index:       N = n - i k            (Macleod sign convention)
  (5) Phase thickness of a layer:     delta = 2 pi N d / lam
  (6) Characteristic matrix of one layer (Macleod):
          M_j = [[ cos(delta),        i sin(delta) / N ],
                 [ i N sin(delta),    cos(delta)       ]]
  (7) Total stack matrix:             M = M_1 M_2 ... M_K
  (8) Fields at the top of the stack: [B, C]^T = M [1, Ys]^T
  (9) Reflection coefficient:         r = (Y0 B - C) / (Y0 B + C)
 (10) Reflectance:                    R = |r|^2
 (11) Transmittance:                  T = 4 Y0 Re(Ys) / |Y0 B + C|^2
 (12) Energy conservation:            A = 1 - R - T
 (13) Single-pass absorption (Beer-Lambert):   A_1 = 1 - exp(-alpha d)

For a non-magnetic medium the optical admittance Y equals the refractive
index, so n and Y are used interchangeably.

Speed note: the transfer matrices are computed for ALL wavelengths at once
(arrays of shape (n_wavelengths, 2, 2)) so the plot responds in real time.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button

# =============================================================================
# 1. FIXED MATERIAL PARAMETERS (not controlled by sliders)
# =============================================================================
n_air    = 1.0          # incident medium
n_H      = 3.57         # high-index mirror layer, Al0.1Ga0.9As
n_L      = 3.08         # low-index mirror layer,  Al0.9Ga0.1As
n_spacer = 3.40         # cavity spacer,           Al0.3Ga0.7As (approx.)
n_abs    = 3.65         # absorber,                GaAs
n_sub    = 3.65         # substrate,               GaAs

# Wavelength sweep (fixed x-axis so you can see the resonance move)
wavelengths = np.linspace(800e-9, 900e-9, 2000)   # m


# =============================================================================
# 2. BUILD THE LAYER STACK (top -> bottom)
# =============================================================================
def build_stack(lam, p):
    """
    Return the stack as a list of (complex index N, thickness d) tuples,
    ordered from the air side down to the substrate.

    lam : array of probe wavelengths (m)
    p   : dict of the slider-controlled design parameters

    Only the absorber's index depends on the probe wavelength (through k), so
    its N is an array; every other layer has a scalar N. All thicknesses are
    fixed by the DESIGN wavelength p["lam0"], not by the probe wavelength.
    """
    lam0, alpha, d_abs = p["lam0"], p["alpha"], p["d_abs"]

    # --- Eq. (3): extinction coefficient from absorption coefficient ---------
    #     alpha = 4 pi k / lam   =>   k = alpha * lam / (4 pi)
    k_abs = alpha * lam / (4 * np.pi)

    # --- Eq. (4): complex index of the absorber (Macleod: N = n - ik) --------
    n_abs_c = n_abs - 1j * k_abs

    # --- Eq. (1): quarter-wave Bragg mirror layers ---------------------------
    #     optical thickness n*d = lam0/4  =>  d = lam0 / (4 n)
    dH = lam0 / (4 * n_H)
    dL = lam0 / (4 * n_L)

    # --- Eq. (2): half-wave cavity -------------------------------------------
    # Total cavity optical thickness must be m * lam0 / 2:
    #     2 * n_spacer * d_sp  +  n_abs * d_abs  =  m * lam0 / 2
    # Solve for the spacer thickness (two equal spacers around the absorber):
    d_sp = (p["m_cav"] * lam0 / 2 - n_abs * d_abs) / (2 * n_spacer)
    if d_sp < 0:
        raise ValueError("Absorber too thick for this cavity order: "
                         "reduce thickness or increase m_cav")

    # --- Assemble: top DBR | spacer-absorber-spacer cavity | bottom DBR ------
    stack  = [(n_H, dH), (n_L, dL)] * p["N_top"]                  # (H L)^N_top, H touches air
    stack += [(n_spacer, d_sp), (n_abs_c, d_abs), (n_spacer, d_sp)]
    stack += [(n_L, dL), (n_H, dH)] * p["N_bot"]                  # (L H)^N_bot, H touches substrate
    return stack


# =============================================================================
# 3. TRANSFER-MATRIX CALCULATION (vectorised over wavelength)
# =============================================================================
def layer_matrix(N, d, lam):
    """
    Characteristic matrix of one homogeneous layer at normal incidence,
    returned with shape (len(lam), 2, 2).

    N   : complex refractive index (scalar, or array over lam)
    d   : physical thickness
    lam : array of probe wavelengths
    """
    # --- Eq. (5): phase thickness --------------------------------------------
    # For the absorber N is complex, so delta is complex too, and Im(delta)
    # produces the exponential decay of the field.
    delta = 2 * np.pi * N * d / lam

    # --- Eq. (6): Macleod characteristic matrix ------------------------------
    M = np.empty((len(lam), 2, 2), dtype=complex)
    M[:, 0, 0] = np.cos(delta)
    M[:, 0, 1] = 1j * np.sin(delta) / N
    M[:, 1, 0] = 1j * N * np.sin(delta)
    M[:, 1, 1] = np.cos(delta)
    return M


def RTA(lam, p):
    """Reflectance, transmittance and absorptance of the full stack."""

    # --- Eq. (7): multiply layer matrices in order, top to bottom ------------
    M = np.broadcast_to(np.eye(2, dtype=complex), (len(lam), 2, 2)).copy()
    for N, d in build_stack(lam, p):
        M = M @ layer_matrix(N, d, lam)

    # Admittances of the incident medium and substrate
    Y0 = n_air
    Ys = n_sub

    # --- Eq. (8): fold the substrate into the stack ---------------------------
    #     [B]   [M00 M01] [ 1  ]
    #     [C] = [M10 M11] [ Ys ]
    # B and C are (proportional to) the total tangential E and H fields at the
    # top surface. The ratio Y = C / B is the effective admittance the
    # incident wave "sees".
    B = M[:, 0, 0] + M[:, 0, 1] * Ys
    C = M[:, 1, 0] + M[:, 1, 1] * Ys

    # --- Eq. (9): amplitude reflection coefficient ----------------------------
    # Fresnel-like form r = (Y0 - Y) / (Y0 + Y), with Y = C / B.
    r = (Y0 * B - C) / (Y0 * B + C)

    # --- Eq. (10): reflectance (power) ----------------------------------------
    R = np.abs(r) ** 2

    # --- Eq. (11): transmittance (power into the substrate) -------------------
    T = 4 * Y0 * np.real(Ys) / np.abs(Y0 * B + C) ** 2
    
    # --- Eq. (12): energy conservation ----------------------------------------
    # Only the absorber has a non-zero extinction coefficient, so everything
    # neither reflected nor transmitted is absorbed in it.
    A = 1 - R - T

    return R, T, A


# =============================================================================
# 4. INTERACTIVE PLOT
# =============================================================================

# --- Initial (default) slider values, in convenient units --------------------
init = dict(
    lam0_nm   = 850.0,    # design wavelength (nm)
    d_abs_nm  = 100.0,    # absorber thickness (nm)
    alpha_cm  = 1e4,      # absorption coefficient (cm^-1)
    N_top     = 4,        # top mirror pairs
    N_bot     = 15,       # bottom mirror pairs
    m_cav     = 1,        # cavity order
)

fig, ax = plt.subplots(figsize=(10, 7))
fig.subplots_adjust(left=0.10, right=0.95, top=0.93, bottom=0.36)

# Placeholder data; update() fills in the real curves straight away
x_nm = wavelengths * 1e9
(line_A,) = ax.plot(x_nm, np.zeros_like(x_nm), label="Absorption (A)", lw=2)
(line_R,) = ax.plot(x_nm, np.zeros_like(x_nm), label="Reflectivity (R)")
(line_T,) = ax.plot(x_nm, np.zeros_like(x_nm), label="Transmission (T)")
vline = ax.axvline(init["lam0_nm"], color="red", ls="--", label="Design wavelength")
hline = ax.axhline(0, color="gray", ls=":", label="Single-pass absorption")

ax.set_xlim(x_nm[0], x_nm[-1])
ax.set_ylim(0, 1.05)
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("Fraction")
ax.set_title("RCE photodetector: analytical model (live)")
ax.grid(True)
ax.legend(loc="upper right")

# Text boxes: numerical read-out and a warning for invalid designs
readout = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top",
                  family="monospace", fontsize=9,
                  bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))
warning = ax.text(0.5, 0.5, "", transform=ax.transAxes, ha="center", va="center",
                  color="red", fontsize=12, weight="bold")

# --- Sliders -----------------------------------------------------------------
def make_slider(row, label, vmin, vmax, vinit, step, fmt):
    """Create one slider; `row` is its vertical slot counted from the bottom."""
    sax = fig.add_axes([0.22, 0.04 + 0.045 * row, 0.60, 0.028])
    return Slider(sax, label, vmin, vmax, valinit=vinit, valstep=step, valfmt=fmt)

s_lam   = make_slider(5, "Design λ0 (nm)",           820, 880, init["lam0_nm"],  0.5,  "%.1f")
s_dabs  = make_slider(4, "Absorber thickness (nm)",   10, 400, init["d_abs_nm"], 5,    "%d")
s_alpha = make_slider(3, "α (cm$^{-1}$)",            1e3, 3e4, init["alpha_cm"], 500,  "%d")
s_ntop  = make_slider(2, "Top mirror pairs",           1,  12, init["N_top"],    1,    "%d")
s_nbot  = make_slider(1, "Bottom mirror pairs",        5,  25, init["N_bot"],    1,    "%d")
s_mcav  = make_slider(0, "Cavity order m",             1,   4, init["m_cav"],    1,    "%d")
sliders = [s_lam, s_dabs, s_alpha, s_ntop, s_nbot, s_mcav]


def read_params():
    """Convert slider values (nm, cm^-1) into SI units for the model."""
    return dict(
        lam0  = s_lam.val * 1e-9,        # nm    -> m
        d_abs = s_dabs.val * 1e-9,       # nm    -> m
        alpha = s_alpha.val * 100.0,     # cm^-1 -> m^-1
        N_top = int(s_ntop.val),
        N_bot = int(s_nbot.val),
        m_cav = int(s_mcav.val),
    )


def update(_=None):
    """Recompute the spectra from the current slider values and redraw."""
    p = read_params()
    try:
        R, T, A = RTA(wavelengths, p)
    except ValueError as err:            # e.g. absorber too thick for the cavity
        warning.set_text(str(err))
        fig.canvas.draw_idle()
        return
    warning.set_text("")

    # --- Eq. (13): Beer-Lambert absorption for one pass through the absorber --
    single_pass = 1 - np.exp(-p["alpha"] * p["d_abs"])

    i = np.argmax(A)
    line_A.set_ydata(A)
    line_R.set_ydata(R)
    line_T.set_ydata(T)
    vline.set_xdata([p["lam0"] * 1e9] * 2)
    hline.set_ydata([single_pass] * 2)

    readout.set_text(
        f"Peak A:        {A[i]:.3f} @ {x_nm[i]:.1f} nm\n"
        f"Single pass:   {single_pass:.3f}\n"
        f"Enhancement:   {A[i] / single_pass:.1f}x"
    )
    fig.canvas.draw_idle()


for s in sliders:
    s.on_changed(update)

# --- Reset button ------------------------------------------------------------
btn_ax = fig.add_axes([0.86, 0.04, 0.09, 0.04])
btn = Button(btn_ax, "Reset")
btn.on_clicked(lambda _: [s.reset() for s in sliders])

update()          # draw the initial curves
plt.show()
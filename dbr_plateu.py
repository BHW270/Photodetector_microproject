import numpy as np
import matplotlib.pyplot as plt

#For this simple model we are assuming lossless material and normal incidence.

# Optical parameters
wavelength = 850e-9  # metres

#DBR material: AlAs/Al0.2Ga0.8As assuming 850nm wavelength
n_H = 3.4922  # High refractive index (Al0.2Ga0.8As) (Calculate via https://www.batop.de/information/n_AlGaAs.html)
n_L = 2.9858  # Low refractive index (AlAs) (Taken from https://refractiveindex.info/?shelf=main&book=AlAs&page=Fern)
n_incident = 1  # Assume it enters from air for now, top DBR will be added later

# Absorber (GaAs) - placeholders, replace with values from a reliable source
n_abs = 3.6          # real index of GaAs at 850 nm
alpha = 1e4 * 100    # absorption coefficient in m^-1 (1e4 cm^-1)
n_substrate = n_abs  # Substrate is GaAs

# Quarter-wave layer thicknesses
d_H = wavelength / (4 * n_H)
d_L = wavelength / (4 * n_L)



def layer_matrix(n, d, wl=wavelength):
    #This function gets the layer matrix to describe the propogation of the EM wave, it uses the transfer matrix which comes from Maxwell's equation.
    #The transfer matrix general form is well known this is a function to find the values in a certain case.

    # Calculate the phase shift through the layer
    delta = 2 * np.pi * n * d / wl

    # Calculate the individual elements of the transfer matrix
    M11 = np.cos(delta)
    M12 = 1j * np.sin(delta) / n
    M21 = 1j * n * np.sin(delta)
    M22 = np.cos(delta)

    # Assemble the 2x2 transfer matrix
    M = np.array([
        [M11, M12],
        [M21, M22]
    ])

    return M


def build_stack(N):
    # This function creates a list to represent the DBR stack, cosndering the length and refractive indicies of each layer
    layers = []
    for _ in range(N):
        layers.append((n_L, d_L))
        layers.append((n_H, d_H))
    return layers


def absorber_index(wl):
    #Convert the absrobtion coeffeicent into a complex refractive index, this is the form the transfer matrix needs
    """Complex index of the absorber: n - ik, with k = alpha*wl/(4*pi)."""
    k = alpha * wl / (4 * np.pi)
    return n_abs - 1j * k


def build_cavity(N, d_top, d_abs, d_bot, wl=wavelength):
    #builds thee cavity top to bottom, in the structure spacer, absorber then bottom DBR stack, as mentioned above the DBR top layer will be considered later
    cavity = [
        (n_H, d_top),
        (absorber_index(wl), d_abs),
        (n_H, d_bot),
    ]
    return cavity + build_stack(N)


def calculate_RTA(layers, n_incident, n_substrate, wl=wavelength):
    #Calculate the reflectivity, transmision power and absorbtion
    M = np.eye(2, dtype=complex)
    for n, d in layers:
        M = M @ layer_matrix(n, d, wl)

    # Total tangential E and H fields at the top of the stack
    B = M[0, 0] + M[0, 1] * n_substrate
    C = M[1, 0] + M[1, 1] * n_substrate

    # Reflection: admittance mismatch between incident medium and the stack
    r = (n_incident * B - C) / (n_incident * B + C)
    R = abs(r)**2

    # Transmission: power flowing into the substrate
    T = 4 * n_incident * np.real(n_substrate) / abs(n_incident * B + C)**2

    # Whatever is neither reflected nor transmitted was absorbed, this is the light absorbed in the active region, aka the quantum efficency.
    A = 1 - R - T
    return R, T, A

#shorthand for getting relfectivity from the full RTA, maybe a bit computationally wasteful but that is not a big concern right now
def calculate_reflectivity(layers, n_incident, n_substrate, wl=wavelength):
    return calculate_RTA(layers, n_incident, n_substrate, wl)[0]



# Create one figure with all four plots on it
fig, axs = plt.subplots(2, 2, figsize=(14, 9))

# Investigate 1-30 DBR pairs
N_values = np.arange(20, 31)

reflectivity = [calculate_reflectivity(build_stack(N), n_incident, n_substrate) for N in N_values]

# Plot
axs[0, 0].plot(N_values, reflectivity, marker='o')

axs[0, 0].set_xlabel("Number of DBR pairs")
axs[0, 0].set_ylabel("Reflectivity")
axs[0, 0].set_title("DBR Reflectivity vs Number of Layer Pairs")

axs[0, 0].grid()

#Investigate the gain in reflectivity
gain = np.diff(reflectivity)
steps = np.arange(len(gain))
axs[0, 1].plot(steps, gain, marker='o')


axs[0, 1].set_xlabel("Number of DBR pairs")
axs[0, 1].set_ylabel("Reflectivity gain")
axs[0, 1].set_title("DBR Reflectivity vs Number of Layer Pairs")

axs[0, 1].grid()

# Investigate percentage improvement in reflectivity
percentage_gain = (np.diff(reflectivity) / reflectivity[:-1]) * 100

axs[1, 0].plot(N_values[1:], percentage_gain, marker='o')

axs[1, 0].set_xlabel("Number of DBR pairs")
axs[1, 0].set_ylabel("Reflectivity improvement (%)")
axs[1, 0].set_title("Percentage Improvement in DBR Reflectivity")

# 0.01% improvement threshold
axs[1, 0].axhline(y=0.01, color='red', linestyle='--', label='0.01% threshold')

axs[1, 0].grid()


#Wavelength and reflectivity sweep
design_wavelength = 850e-9

# Sweep wavelength and reflectivity
wavelengths_nm = np.arange(600, 1201, 1)
N = 30
reflectivities = [calculate_reflectivity(build_stack(N), n_incident, n_substrate, wl * 1e-9) for wl in wavelengths_nm]

axs[1, 1].plot(wavelengths_nm, reflectivities)
axs[1, 1].axvline(850, color='red', linestyle='--', label='Design wavelength')
axs[1, 1].set_xlabel("Wavelength (nm)")
axs[1, 1].set_ylabel("Reflectivity")
axs[1, 1].set_title(f"DBR Reflectivity vs Wavelength ({N} pairs)")
axs[1, 1].legend()
axs[1, 1].grid()

plt.tight_layout()


#tests
R, T, A = calculate_RTA(build_stack(26), n_incident, n_substrate)
print("R ",R,"T ",T,"A ",A)

# Lone absorber check: R should be close to 0 and A close to 1 - exp(-alpha*d)
d_abs = 120e-9  # absorber thickness from the paper
R0, T0, A0 = calculate_RTA([(absorber_index(wavelength), d_abs)], n_abs, n_abs)
print("Lone absorber: R", R0, "A", A0, "expected A", 1 - np.exp(-alpha * d_abs))


#Cavity: sweep top spacer thickness at the design wavelength
N_bot = 26
d_top_values = np.linspace(0, 300e-9, 301)

A_vs_dtop = [
    calculate_RTA(build_cavity(N_bot, d, d_abs, 0), n_incident, n_substrate, wavelength)[2]
    for d in d_top_values
]

best_d_top = d_top_values[np.argmax(A_vs_dtop)]
print("Best top spacer thickness (nm):", best_d_top * 1e9, " peak A:", max(A_vs_dtop))

#Cavity: spectral response at the best spacer thickness
cavity_wavelengths_nm = np.arange(750, 951, 0.5)
A_vs_wl = [
    calculate_RTA(build_cavity(N_bot, best_d_top, d_abs, 0, wl * 1e-9),
                  n_incident, n_substrate, wl * 1e-9)[2]
    for wl in cavity_wavelengths_nm
]

fig2, axs2 = plt.subplots(1, 2, figsize=(14, 5))

axs2[0].plot(d_top_values * 1e9, A_vs_dtop)
axs2[0].set_xlabel("Top spacer thickness (nm)")
axs2[0].set_ylabel("Absorption A")
axs2[0].set_title("Absorption vs Top Spacer Thickness (850 nm)")
axs2[0].grid()

axs2[1].plot(cavity_wavelengths_nm, A_vs_wl)
axs2[1].axvline(850, color='red', linestyle='--', label='Design wavelength')
axs2[1].set_xlabel("Wavelength (nm)")
axs2[1].set_ylabel("Absorption A")
axs2[1].set_title("Cavity Spectral Response")
axs2[1].legend()
axs2[1].grid()

plt.tight_layout()
plt.show()
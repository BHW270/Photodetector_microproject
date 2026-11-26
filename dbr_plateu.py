
import numpy as np
import matplotlib.pyplot as plt

#For this simple model we are assuming lossless material and normal incidence.

# Optical parameters
wavelength = 850-9  # metres

n_H = 3.5  # High refractive index (GaAs)
n_L = 2.9  # Low refractive index (AlAs)

n_incident = 3.5  # Cavity material
n_substrate = 3.5  # Substrate material

# Quarter-wave layer thicknesses
d_H = wavelength / (4 * n_H)
d_L = wavelength / (4 * n_L)



def layer_matrix(n, d, wavelength):
    #This function gets the layer matrix to describe the propogation of the EM wave, it uses the transfer matrix which comes from Maxwell's equation.
    #The transfer matrix general form is well known this is a function to find the values in a certain case.

    # Calculate the phase shift through the layer
    delta = 2 * np.pi * n * d / wavelength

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




def calculate_reflectivity(N):
    """Calculate DBR reflectivity for N layer pairs."""

    #intialise a 2x2 identity matrix
    M = np.eye(2, dtype=complex)

    #Use a for loop to create the stack of alternating layers
    for _ in range(N):
        M = M @ layer_matrix(n_L, d_L, wavelength) #each time we put another pair in the stack we multiply by its transfer matrix
        M = M @ layer_matrix(n_H, d_H, wavelength)

    # Effective optical admittance
    Y = (M[1, 0] + M[1, 1] * n_substrate) / (
        M[0, 0] + M[0, 1] * n_substrate
    )

    # Reflection coefficient calcuated by Fresnel equation
    r = (n_incident - Y) / (n_incident + Y)

    return abs(r)**2


# Investigate 1-30 DBR pairs
N_values = np.arange(20, 31)

reflectivity = [
    calculate_reflectivity(N) for N in N_values
]

# Plot
plt.figure(figsize=(8, 5))
plt.plot(N_values, reflectivity, marker='o')

plt.xlabel("Number of DBR pairs")
plt.ylabel("Reflectivity")
plt.title("DBR Reflectivity vs Number of Layer Pairs")

plt.grid()
plt.show()

#Investigate the gain in reflectivity
gain = np.diff(reflectivity)
steps = np.arange(len(gain))
plt.figure(figsize=(8, 5))
plt.plot(steps, gain, marker='o')


plt.xlabel("Number of DBR pairs")
plt.ylabel("Reflectivity gain")
plt.title("DBR Reflectivity vs Number of Layer Pairs")

plt.grid()
plt.show()

# Investigate percentage improvement in reflectivity
percentage_gain = (np.diff(reflectivity) / reflectivity[:-1]) * 100

plt.figure(figsize=(8, 5))
plt.plot(N_values[1:], percentage_gain, marker='o')

plt.xlabel("Number of DBR pairs")
plt.ylabel("Reflectivity improvement (%)")
plt.title("Percentage Improvement in DBR Reflectivity")

# 0.01% improvement threshold
plt.axhline(y=0.01, color='red', linestyle='--', label='0.01% threshold')

plt.grid()
plt.show()


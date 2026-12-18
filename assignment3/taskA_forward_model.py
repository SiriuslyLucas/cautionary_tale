"""Assignment 3 - Task A: forward model of K2-18 b with TauREx.

Follows the course quickstart notebook (TauREx 3.0) step by step,
only with K2-18 b parameters and H2O, CH4, CO2, CO at random abundances.

Run from the repository root:
    python assignment3/taskA_forward_model.py
"""

import numpy as np
import matplotlib.pyplot as plt

import taurex.log
taurex.log.disableLogging()

# ---- Loading cross-sections ----
xsec_path = "/Users/krishalishah/Downloads/taurex_data/atmosphere/xsecs"
cia_path = "/Users/krishalishah/Downloads/taurex_data/atmosphere/cia/hitran"
out = "/Users/krishalishah/cautionary_tale/assignment3/"   # where the results are saved

from taurex.cache import OpacityCache, CIACache
OpacityCache().clear_cache()
OpacityCache().set_opacity_path(xsec_path)
CIACache().set_cia_path(cia_path)

# ---- Profiles ----
# temperature: isothermal at the equilibrium temperature of K2-18 b
from taurex.temperature import Isothermal
T_star, R_star, a = 3457.0, 0.411, 0.1429           # K, R_sun, AU
T_eq = T_star * np.sqrt(R_star * 0.00465047 / (2 * a))
isothermal = Isothermal(T=round(T_eq))

# planet (radius in Jupiter radii, mass in Jupiter masses)
from taurex.planet import Planet
planet = Planet(planet_radius=2.37 * 6371.0 / 71492.0,   # 2.37 R_earth
                planet_mass=8.63 / 317.83)               # 8.63 M_earth

# star
from taurex.stellar import BlackbodyStar
star = BlackbodyStar(temperature=T_star, radius=R_star)

# chemistry: H2/He atmosphere + the four molecules with random abundances
from taurex.chemistry import TaurexChemistry, ConstantGas
chemistry = TaurexChemistry(fill_gases=['H2', 'He'], ratio=0.172)

np.random.seed(42)
molecules = ['H2O', 'CH4', 'CO2', 'CO']
abundances = 10 ** np.random.uniform(-8, -2, len(molecules))   # between 1e-8 and 1e-2
for mol, x in zip(molecules, abundances):
    chemistry.addGas(ConstantGas(mol, mix_ratio=x))

# ---- Building the model ----
from taurex.model import TransmissionModel
tm = TransmissionModel(planet=planet,
                       temperature_profile=isothermal,
                       chemistry=chemistry,
                       star=star,
                       atm_min_pressure=1e-4,
                       atm_max_pressure=1e6,
                       nlayers=100)

from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution
tm.add_contribution(AbsorptionContribution())
tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
tm.add_contribution(RayleighContribution())
tm.build()

# ---- Binning (logarithmic grid, 0.6 - 5.2 micron) ----
from taurex.binning import SimpleBinner
wngrid = np.sort(10000 / np.logspace(np.log10(0.6), np.log10(5.2), 200))
bn = SimpleBinner(wngrid=wngrid)
bin_wn, bin_rprs, _, _ = bn.bin_model(tm.model(wngrid=wngrid))

wl = 10000 / bin_wn
order = np.argsort(wl)
wl, rprs = wl[order], bin_rprs[order]
err = np.full_like(rprs, 1e-5)

# ---- Save spectrum, plot and parameters ----
np.savetxt(out + "K2-18b_assignment3_taskA_spectrum.dat",
           np.column_stack([wl, rprs, err]),
           header="wavelength_um  (Rp/Rs)^2  uncertainty")

plt.figure(figsize=(9, 4))
plt.errorbar(wl, rprs * 1e6, yerr=err * 1e6, fmt='.-', ms=3)
plt.xscale('log')
plt.xlabel('Wavelength (um)')
plt.ylabel('(Rp/Rs)$^2$ (ppm)')
plt.title('K2-18 b forward model (TauREx)')
plt.tight_layout()
plt.savefig(out + "K2-18b_assignment3_taskA_spectrum.png", dpi=150)

with open(out + "K2-18b_assignment3_taskA_parameters.txt", "w") as f:
    f.write("K2-18 b - Assignment 3 Task A forward model parameters\n\n")
    f.write("Planet radius: 2.37 R_earth\nPlanet mass: 8.63 M_earth\n")
    f.write("Star: blackbody, T = %.0f K, R = %.3f R_sun\n" % (T_star, R_star))
    f.write("Semi-major axis: %.4f AU\n" % a)
    f.write("Temperature profile: isothermal, T = %d K (equilibrium temperature)\n" % round(T_eq))
    f.write("Fill gases: H2 + He, He/H2 = 0.172\n")
    f.write("Atmosphere: 100 layers, 1e-4 - 1e6 Pa\n")
    f.write("Contributions: absorption, CIA (H2-H2, H2-He), Rayleigh\n")
    f.write("Wavelength grid: 200 log-spaced bins, 0.6 - 5.2 um\n")
    f.write("Uncertainty: 1e-5\n\n")
    f.write("Random abundances (log-uniform in [1e-8, 1e-2], seed 42):\n")
    for mol, x in zip(molecules, abundances):
        f.write("  %-4s %.4e  (log10 = %.3f)\n" % (mol, x, np.log10(x)))

for mol, x in zip(molecules, abundances):
    print(mol, "%.3e" % x)
print("T =", round(T_eq), "K")

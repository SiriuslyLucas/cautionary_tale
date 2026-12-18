"""Assignment 3 - Task C: retrieval of the synthetic K2-18 b spectrum from Task A.

Follows the "Retrievals" part of the course quickstart notebook (TauREx 3.0):
same forward model as Task A, ObservedSpectrum + NestleOptimizer.
Fitted: H2O, CH4, CO2, CO (log10 mixing ratios), T and planet radius.

Run (takes ~30-60 min):
    python assignment3/taskC_retrieval.py
or in Jupyter:
    %run /Users/krishalishah/cautionary_tale/assignment3/taskC_retrieval.py
"""
import numpy as np
import matplotlib.pyplot as plt

import taurex.log
taurex.log.disableLogging()

xsec_path = "/Users/krishalishah/Downloads/taurex_data/atmosphere/xsecs"
cia_path = "/Users/krishalishah/Downloads/taurex_data/atmosphere/cia/hitran"
out = "/Users/krishalishah/cautionary_tale/assignment3/"   # Task A files are read from here, results saved here

# ---- Loading cross-sections ----
from taurex.cache import OpacityCache, CIACache
OpacityCache().clear_cache()
OpacityCache().set_opacity_path(xsec_path)
CIACache().set_cia_path(cia_path)

# ---- Input (true) values from Task A ----
molecules = ['H2O', 'CH4', 'CO2', 'CO']
truth = {}
for line in open(out + "K2-18b_assignment3_taskA_parameters.txt"):
    parts = line.split()
    if len(parts) >= 2 and parts[0] in molecules:
        truth[parts[0]] = np.log10(float(parts[1]))
truth['T'] = 283.0
truth['planet_radius'] = 2.37 * 6371.0 / 71492.0        # Jupiter radii

# ---- Forward model (same as Task A, starting from a "wrong" guess) ----
from taurex.temperature import Isothermal
from taurex.planet import Planet
from taurex.stellar import BlackbodyStar
from taurex.chemistry import TaurexChemistry, ConstantGas
from taurex.model import TransmissionModel
from taurex.contributions import AbsorptionContribution, CIAContribution, RayleighContribution

isothermal = Isothermal(T=400.0)
planet = Planet(planet_radius=0.25, planet_mass=8.63 / 317.83)
star = BlackbodyStar(temperature=3457.0, radius=0.411)

chemistry = TaurexChemistry(fill_gases=['H2', 'He'], ratio=0.172)
for mol in molecules:
    chemistry.addGas(ConstantGas(mol, mix_ratio=1e-4))

tm = TransmissionModel(planet=planet,
                       temperature_profile=isothermal,
                       chemistry=chemistry,
                       star=star,
                       atm_min_pressure=1e-4,
                       atm_max_pressure=1e6,
                       nlayers=100)
tm.add_contribution(AbsorptionContribution())
tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
tm.add_contribution(RayleighContribution())
tm.build()
tm.model()

# ---- Observation: the Task A spectrum ----
from taurex.data.spectrum.observed import ObservedSpectrum
obs = ObservedSpectrum(out + "K2-18b_assignment3_taskA_spectrum.dat")
obin = obs.create_binner()

# ---- Retrieval ----
from taurex.optimizer.nestle import NestleOptimizer
opt = NestleOptimizer(num_live_points=50)
opt.set_model(tm)
opt.set_observed(obs)

for mol in molecules:
    opt.enable_fit(mol)
    opt.set_boundary(mol, [1e-12, 1e-1])        # fitted in log10: -12 to -1
opt.enable_fit('T')
opt.set_boundary('T', [150, 600])
opt.enable_fit('planet_radius')
opt.set_boundary('planet_radius', [0.15, 0.30])

solution = opt.fit()
taurex.log.disableLogging()

# ---- Posteriors: weighted median and 68% interval ----
fit_names = list(opt.fit_names)                       # e.g. ['planet_radius', 'T', 'log_H2O', ...]
names = [n.replace('log_', '') for n in fit_names]    # gases are fitted in log10
samples = opt.get_samples(0)
weights = opt.get_weights(0)
np.savetxt(out + "assignment3_taskC_samples.txt", np.column_stack([weights, samples]),
           header="weight  " + "  ".join(fit_names))

def weighted_quantiles(x, w, q):
    idx = np.argsort(x)
    cw = np.cumsum(w[idx]) / np.sum(w)
    return np.interp(q, cw, x[idx])

results = {}
for i, name in enumerate(names):
    q16, q50, q84 = weighted_quantiles(samples[:, i], weights, [0.16, 0.5, 0.84])
    results[name] = (q50, q84 - q50, q50 - q16)

# best-fit (median) model spectrum
opt.update_model(np.array([results[name][0] for name in names]))
bin_wn, best_model, _, _ = obin.bin_model(tm.model(obs.wavenumberGrid))

labels = {'planet_radius': 'R$_p$ (R$_J$)', 'T': 'T (K)', 'H2O': 'log H$_2$O',
          'CH4': 'log CH$_4$', 'CO2': 'log CO$_2$', 'CO': 'log CO'}

# ---- Plot 1: posterior distributions ----
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, (i, name) in zip(axes.flat, enumerate(names)):
    lo, hi = weighted_quantiles(samples[:, i], weights, [0.001, 0.999])
    lo, hi = min(lo, truth[name]), max(hi, truth[name])
    pad = 0.1 * (hi - lo)
    ax.hist(samples[:, i], bins=40, weights=weights, range=(lo - pad, hi + pad),
            color='tab:blue', alpha=0.7)
    med, ep, em = results[name]
    ax.axvline(med, color='k', ls='-', label='median')
    ax.axvline(med - em, color='k', ls=':')
    ax.axvline(med + ep, color='k', ls=':')
    ax.axvline(truth[name], color='tab:red', lw=2, label='input')
    ax.set_xlabel(labels.get(name, name))
    ax.set_yticks([])
axes.flat[0].legend(fontsize=8)
fig.suptitle('Task C: posterior distributions (synthetic K2-18 b spectrum)')
fig.tight_layout()
fig.savefig(out + "assignment3_taskC_posteriors.png", dpi=150)

# ---- Plot 2: input spectrum vs retrieved model ----
plt.figure(figsize=(10, 4.5))
plt.errorbar(obs.wavelengthGrid, obs.spectrum * 1e6, obs.errorBar * 1e6, fmt='.', ms=3,
             color='k', label='Task A synthetic spectrum')
plt.plot(obs.wavelengthGrid, best_model * 1e6, color='tab:red', label='Retrieved model (median)')
plt.xscale('log')
plt.xlabel('Wavelength (um)')
plt.ylabel('(Rp/Rs)$^2$ (ppm)')
plt.legend()
plt.title('Task C: input vs retrieved spectrum')
plt.tight_layout()
plt.savefig(out + "assignment3_taskC_spectrum.png", dpi=150)

# ---- Plot 3 (assignment3_taskC.png): input vs retrieved values ----
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={'width_ratios': [2, 1, 1]})
ax = axes[0]
colors = {'H2O': 'tab:blue', 'CH4': 'tab:green', 'CO2': 'tab:red', 'CO': 'tab:orange'}
for mol in molecules:
    med, ep, em = results[mol]
    ax.errorbar(truth[mol], med, yerr=[[em], [ep]], fmt='o', ms=7, capsize=3,
                color=colors[mol], label=mol)
ax.plot([-9, -1], [-9, -1], 'k--', lw=1, label='1:1')
ax.set_xlabel('Input log$_{10}$(mixing ratio)')
ax.set_ylabel('Retrieved log$_{10}$(mixing ratio)')
ax.legend()
for ax, name in zip(axes[1:], ['T', 'planet_radius']):
    med, ep, em = results[name]
    ax.errorbar(truth[name], med, yerr=[[em], [ep]], fmt='s', ms=7, capsize=3, color='k')
    lo, hi = sorted([truth[name], med])
    pad = max(3 * max(ep, em), 0.05 * truth[name])
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k--', lw=1)
    ax.set_xlabel('Input ' + labels[name])
    ax.set_ylabel('Retrieved ' + labels[name])
fig.suptitle('Task C: input vs retrieved parameters')
fig.tight_layout()
fig.savefig(out + "assignment3_taskC.png", dpi=150)

# ---- Text file ----
with open(out + "assignment3_taskC.txt", "w") as f:
    f.write("Assignment 3 - Task C: retrieval of the synthetic K2-18 b spectrum (Task A)\n\n")
    f.write("Optimizer: Nestle (nested sampling), 50 live points\n")
    f.write("Forward model: same as Task A (isothermal, H2/He fill He/H2=0.172, 100 layers 1e-4-1e6 Pa,\n")
    f.write("               absorption + CIA (H2-H2, H2-He) + Rayleigh; star and planet mass fixed)\n")
    f.write("Priors: log10 X in [-12, -1] for H2O, CH4, CO2, CO;  T in [150, 600] K;  Rp in [0.15, 0.30] R_jup\n\n")
    f.write("%-15s %12s %12s %12s %12s\n" % ("parameter", "input", "retrieved", "+err", "-err"))
    for name in names:
        med, ep, em = results[name]
        f.write("%-15s %12.4f %12.4f %12.4f %12.4f\n" % (
            name + (" (log10)" if name in molecules else ""), truth[name], med, ep, em))
    f.write("\nUnits: T in K, planet_radius in Jupiter radii (input 2.37 R_earth = %.4f R_jup)\n" % truth['planet_radius'])
    f.write("Retrieved = weighted median of the posterior; errors = 84th - 50th and 50th - 16th percentiles.\n")
    f.write("\n95% upper limits (log10 mixing ratio):\n")
    for i, name in enumerate(names):
        if name in molecules:
            f.write("  %-4s < %.2f\n" % (name, weighted_quantiles(samples[:, i], weights, 0.95)))

for name in names:
    med, ep, em = results[name]
    print("%-14s input %9.4f   retrieved %9.4f +%.4f -%.4f" % (name, truth[name], med, ep, em))

"""Assignment 3 - Task D: retrieval of the real JWST spectrum of K2-18 b (Task B).

Same set-up as Task C (course quickstart notebook: ObservedSpectrum + NestleOptimizer),
now fitted to the NIRISS + NIRSpec spectrum of Madhusudhan et al. 2023.
Retrieved: H2O, CH4, CO2, CO (log10 mixing ratios), T and planet radius.
Fixed: star, planet mass, He/H2 ratio, pressure grid; no clouds, no instrument offsets.

Run (takes ~30-60 min):
    python assignment3/taskD_retrieval.py
or in Jupyter:
    %run /Users/krishalishah/cautionary_tale/assignment3/taskD_retrieval.py
"""
import numpy as np
import matplotlib.pyplot as plt

import taurex.log
taurex.log.disableLogging()

xsec_path = "/Users/krishalishah/Downloads/taurex_data/atmosphere/xsecs"
cia_path = "/Users/krishalishah/Downloads/taurex_data/atmosphere/cia/hitran"
out = "/Users/krishalishah/cautionary_tale/assignment3/"   # Task B spectrum is read from here, results saved here

# ---- Loading cross-sections ----
from taurex.cache import OpacityCache, CIACache
OpacityCache().clear_cache()
OpacityCache().set_opacity_path(xsec_path)
CIACache().set_cia_path(cia_path)

molecules = ['H2O', 'CH4', 'CO2', 'CO']

# ---- Published values (Madhusudhan et al. 2023, one-offset case, Tables 2 and 3) ----
# (median, +err, -err) for detections; ('<', value) for 95% upper limits
published = {'CH4': (-1.74, 0.59, 0.69),
             'CO2': (-2.09, 0.51, 0.94),
             'H2O': ('<', -3.06),
             'CO': ('<', -3.50),
             'T': (242.0, 79.0, 57.0),                         # temperature at 10 mbar
             'planet_radius': (2.61 * 6371.0 / 71492.0, 0.09 * 6371.0 / 71492.0,
                               0.09 * 6371.0 / 71492.0)}       # 2.61 +/- 0.09 R_earth

# ---- Forward model (same as Tasks A and C) ----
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

# ---- Observation: the real JWST spectrum from Task B ----
from taurex.data.spectrum.observed import ObservedSpectrum
obs = ObservedSpectrum(out + "K2-18b_spectrum_assignment3_taskB.dat")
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
opt.set_boundary('T', [100, 600])
opt.enable_fit('planet_radius')
opt.set_boundary('planet_radius', [0.15, 0.30])

solution = opt.fit()
taurex.log.disableLogging()

# ---- Posteriors: weighted median and 68% interval ----
fit_names = list(opt.fit_names)                       # e.g. ['planet_radius', 'T', 'log_H2O', ...]
names = [n.replace('log_', '') for n in fit_names]    # gases are fitted in log10
samples = opt.get_samples(0)
weights = opt.get_weights(0)
np.savetxt(out + "assignment3_taskD_samples.txt", np.column_stack([weights, samples]),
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
chi2_red = np.sum(((obs.spectrum - best_model) / obs.errorBar) ** 2) / (len(obs.spectrum) - len(names))

labels = {'planet_radius': 'R$_p$ (R$_J$)', 'T': 'T (K)', 'H2O': 'log H$_2$O',
          'CH4': 'log CH$_4$', 'CO2': 'log CO$_2$', 'CO': 'log CO'}

# ---- Plot 1: posterior distributions with published values ----
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, (i, name) in zip(axes.flat, enumerate(names)):
    lo, hi = weighted_quantiles(samples[:, i], weights, [0.001, 0.999])
    pub = published[name]
    pub_val = pub[1] if pub[0] == '<' else pub[0]
    lo, hi = min(lo, pub_val), max(hi, pub_val)
    pad = 0.1 * (hi - lo)
    ax.hist(samples[:, i], bins=40, weights=weights, range=(lo - pad, hi + pad),
            color='tab:blue', alpha=0.7)
    med, ep, em = results[name]
    ax.axvline(med, color='k', ls='-', label='median (this work)')
    ax.axvline(med - em, color='k', ls=':')
    ax.axvline(med + ep, color='k', ls=':')
    if pub[0] == '<':
        ax.axvline(pub[1], color='tab:red', lw=2, ls='--', label='published 95% upper limit')
    else:
        ax.axvspan(pub[0] - pub[2], pub[0] + pub[1], color='tab:red', alpha=0.15)
        ax.axvline(pub[0], color='tab:red', lw=2, label='published (1$\\sigma$ band)')
    ax.set_xlabel(labels.get(name, name))
    ax.set_yticks([])
    ax.legend(fontsize=7)
fig.suptitle('Task D: posterior distributions (K2-18 b, JWST NIRISS + NIRSpec)')
fig.tight_layout()
fig.savefig(out + "assignment3_taskD_posteriors.png", dpi=150)

# ---- Plot 2: observed spectrum vs retrieved model (binned for display) ----
def bin_spectrum(wl, y, err, R):
    edges = np.exp(np.arange(np.log(wl.min()), np.log(wl.max()) + 1 / R, 1 / R))
    wb, yb, eb = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (wl >= lo) & (wl < hi)
        if m.sum() == 0:
            continue
        w = 1 / err[m] ** 2
        wb.append(np.mean(wl[m]))
        yb.append(np.sum(w * y[m]) / np.sum(w))
        eb.append(1 / np.sqrt(np.sum(w)))
    return np.array(wb), np.array(yb), np.array(eb)

wl = obs.wavelengthGrid
order = np.argsort(wl)
wl_s, obs_s, err_s, mod_s = wl[order], obs.spectrum[order], obs.errorBar[order], best_model[order]
wb, ob, eb = bin_spectrum(wl_s, obs_s, err_s, 40)
_, mb, _ = bin_spectrum(wl_s, mod_s, err_s, 40)

plt.figure(figsize=(10, 4.5))
plt.plot(wl_s, obs_s * 1e6, '.', ms=1.5, color='gray', alpha=0.25, label='JWST data (native)')
plt.errorbar(wb, ob * 1e6, eb * 1e6, fmt='o', ms=4, color='k', capsize=2, label='JWST data (binned, R~40)')
plt.plot(wl_s, mod_s * 1e6, color='tab:red', lw=0.5, alpha=0.5)
plt.plot(wb, mb * 1e6, color='tab:red', lw=2, label='Retrieved model (median)')
plt.xscale('log')
plt.ylim(2500, 3400)
plt.xlabel('Wavelength (um)')
plt.ylabel('(Rp/Rs)$^2$ (ppm)')
plt.legend(fontsize=8)
plt.title('Task D: observed vs retrieved spectrum of K2-18 b')
plt.tight_layout()
plt.savefig(out + "assignment3_taskD_spectrum.png", dpi=150)

# ---- Text file ----
with open(out + "assignment3_taskD.txt", "w") as f:
    f.write("Assignment 3 - Task D: retrieval of the real JWST transmission spectrum of K2-18 b\n")
    f.write("Data: Madhusudhan et al. 2023 (ApJL 956, L13), NIRISS SOSS + NIRSpec G395H, 4411 points, 0.85-5.17 um\n")
    f.write("Optimizer: Nestle (nested sampling), 50 live points\n\n")
    f.write("FIXED parameters\n")
    f.write("  Star: blackbody, T_eff = 3457 K, R_s = 0.411 R_sun\n")
    f.write("  Planet mass: 8.63 M_earth\n")
    f.write("  Fill gases: H2 + He, He/H2 = 0.172\n")
    f.write("  Temperature profile: isothermal (only T retrieved)\n")
    f.write("  Atmosphere: 100 layers, 1e-4 - 1e6 Pa\n")
    f.write("  Contributions: absorption (H2O, CH4, CO2, CO), CIA (H2-H2, H2-He), Rayleigh\n")
    f.write("  No clouds/hazes, no offset between NIRISS and NIRSpec\n\n")
    f.write("RETRIEVED parameters (priors: log10 X in [-12, -1]; T in [100, 600] K; Rp in [0.15, 0.30] R_jup)\n")
    f.write("%-15s %12s %10s %10s   %s\n" % ("parameter", "retrieved", "+err", "-err", "published (Madhusudhan+2023)"))
    for name in names:
        med, ep, em = results[name]
        pub = published[name]
        pub_txt = ("< %.2f (95%%)" % pub[1]) if pub[0] == '<' else ("%.4g +%.3g -%.3g" % pub)
        f.write("%-15s %12.4f %10.4f %10.4f   %s\n" % (
            name + (" (log10)" if name in molecules else ""), med, ep, em, pub_txt))
    f.write("\n95% upper limits (log10 mixing ratio) from this retrieval:\n")
    for i, name in enumerate(names):
        if name in molecules:
            f.write("  %-4s < %.2f\n" % (name, weighted_quantiles(samples[:, i], weights, 0.95)))
    f.write("\nReduced chi^2 of the median model: %.3f\n" % chi2_red)
    f.write("Units: T in K, planet_radius in Jupiter radii (1 R_earth = 0.0891 R_jup).\n")
    f.write("Retrieved = weighted median of the posterior; errors = 84th - 50th and 50th - 16th percentiles.\n")
    f.write("Published T is the temperature at 10 mbar; published Rp (2.61 R_earth, Benneke et al. 2019)\n")
    f.write("is the reference radius of the paper, computed with a different stellar radius.\n")

for name in names:
    med, ep, em = results[name]
    print("%-14s retrieved %9.4f +%.4f -%.4f" % (name, med, ep, em))
print("reduced chi2 = %.3f" % chi2_red)

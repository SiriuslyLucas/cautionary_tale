import numpy as np
import matplotlib.pyplot as plt

import taurex.log
taurex.log.disableLogging()

import os

class ForwardModel:
    """
    TauREx Forward Model Class
    Builds a transmission spectroscopy model using given stellar and planetary parameters, including molecular
    abundances
    Currently only supports an isothermal atmospheric model, calculates and uses planetary equilibrium temperature

    Code largely adapted from Examples and Guides in the TauREx Documentation
    """
    def __init__(self, params={}):
        """
        Initializes ForwardModel class

        Parameters
        ----------
        params: dict
            Dictionary of stellar, planetary, and atmospheric parameters
        """
        self.pl_name = params.get("pl_name", 'Planet')
        self.random_state = params.get("random_state", 42)

        self.xsec_path = params.get("xsec_path")
        self.cia_path = params.get("cia_path")
        self.out_path = params.get("out_path", 'output/')
        if self.out_path[-1] != '/':
            self.out_path += '/'

        if not os.path.exists(self.out_path):
            os.makedirs(self.out_path)

        self.add_cia = params.get("add_cia", False)
        self.t_star = params.get("st_teff", 3457)
        self.r_star = params.get("st_rad", 0.411)
        self.a = params.get("a", 0.1429)
        # Calculate planet equilibrium temperature, for use in Isothermal model
        self.t_eq = self.t_star * np.sqrt(self.r_star * 0.00465047 / (2 * self.a))

        # Planet radius and mass must be in Jupiter units
        self.pl_r = params.get("pl_radj", 0.211)
        self.pl_mass = params.get("pl_massj", 0.02807)
        self.fill_gasses = params.get("fill_gasses", ['H2', 'He'])
        self.fill_ratio = params.get("fill_gasses_ratio", 0.172)

        self.start_wavelength = params.get("starting_wavelength", 0.6)
        self.end_wavelength = params.get("ending_wavelength", 5.2)
        self.num_of_points = params.get("num_of_points", 100)

        self.molecules = params.get("molecules", ['H2O', 'CH4', 'CO2', 'CO'])
        # Option for randomizing abundances, will implement later
        self.rand_abundances = params.get("randomize_abundances", False)
        # Default abundances for testing
        self.abundances = params.get("abundances", [1.0e-02, 1.0e-02, 1.0e-04, 1.0e-05])

        np.random.seed(self.random_state)
        if self.rand_abundances:
            self.abundances = 10 ** np.random.uniform(-8, -2, len(self.molecules))  # between 1e-8 and 1e-2

        # Can choose to add gaussian noise to data
        self.add_gaussian_noise = params.get('add_gaussian_noise', False)
        self.noise_level = params.get("noise_level", 1.0e-5)

        from taurex.cache import OpacityCache, CIACache
        OpacityCache().clear_cache()
        OpacityCache().set_opacity_path(self.xsec_path)
        CIACache().set_cia_path(self.cia_path)

        print('List of molecular cross sections found: ')
        print(OpacityCache().find_list_of_molecules())
        for mol in self.molecules:
            if mol not in OpacityCache().find_list_of_molecules():
                print('Molecule %s not found in cross section folder' % mol)

    def build_model(self):
        """
        Builds isothermal model from given parameters
        """
        # Isothermal temperature model
        from taurex.temperature import Isothermal
        isothermal = Isothermal(T=round(self.t_eq))

        # Planet
        from taurex.planet import Planet
        planet = Planet(planet_radius=self.pl_r,  # 2.37 R_earth
                        planet_mass=self.pl_mass)  # 8.63 M_earth

        # star
        from taurex.stellar import BlackbodyStar
        star = BlackbodyStar(temperature=self.t_star, radius=self.r_star)

        # chemistry: H2/He atmosphere + the four molecules with random abundances
        from taurex.chemistry import TaurexChemistry, ConstantGas
        chemistry = TaurexChemistry(fill_gases=self.fill_gasses, ratio=self.fill_ratio)

        # Add molecules, following given abundances or using randomly generated ones
        for mol, x in zip(self.molecules, self.abundances):
            chemistry.addGas(ConstantGas(mol, mix_ratio=x))

        # --- Building the model ---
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
        if self.add_cia:
            tm.add_contribution(CIAContribution(cia_pairs=['H2-H2', 'H2-He']))
        tm.add_contribution(RayleighContribution())
        tm.build()

        self.transmission_model = tm

    def output_model(self):
        """
        Outputs files for built transmission model, saving .dat file of model spectrum, .txt file of model parameters,
        and .png image of model spectrum
        """
        # ---- Binning (logarithmic grid, 0.6 - 5.2 micron) ----
        from taurex.binning import SimpleBinner
        wngrid = np.sort(10000 / np.logspace(np.log10(self.start_wavelength), np.log10(self.end_wavelength),
                                             self.num_of_points))
        bn = SimpleBinner(wngrid=wngrid)
        bin_wn, bin_rprs, _, _ = bn.bin_model(self.transmission_model.model(wngrid=wngrid))

        wl = 10000 / bin_wn
        order = np.argsort(wl)
        wl, rprs = wl[order], bin_rprs[order]

        # Fake error bars, for data completeness
        rng = np.random.default_rng(self.random_state)
        err = np.full_like(rprs, self.noise_level)
        # Optionally add gaussian noise to data
        if self.add_gaussian_noise:
            rprs = rprs + rng.normal(0, self.noise_level, size=rprs.shape)
            err = np.full_like(rprs, self.noise_level)

        np.savetxt(self.out_path + self.pl_name + "_model_spectrum.dat",
                   np.column_stack([wl, rprs, err]),
                   header="wavelength_um  (Rp/Rs)^2  uncertainty")
        show_figs = False
        plt.figure(figsize=(9, 4))
        plt.errorbar(wl, rprs, yerr=err, fmt='.-', ms=3)
        plt.xscale('log')
        plt.xlabel('Wavelength (um)')
        plt.ylabel('(Rp/Rs)$^2$')
        plt.title(self.pl_name + ' forward model (TauREx)')
        plt.tight_layout()
        plt.savefig(self.out_path + self.pl_name + "_model_spectrum.png", dpi=150)
        if show_figs:
            plt.show()
        plt.close()

        with open(self.out_path + self.pl_name + "_model_parameters.txt", "w") as f:
            f.write(self.pl_name + " - forward model parameters\n\n")
            f.write("Planet radius: {0:3f} R_Jupiter\nPlanet mass: {1:3f} M_Jupiter\n".format(self.pl_r, self.pl_mass))
            f.write("Star: blackbody, T = %.0f K, R = %.3f R_sun\n" % (self.t_star, self.r_star))
            f.write("Semi-major axis: %.4f AU\n" % self.a)
            f.write("Temperature profile: isothermal, T = %d K (equilibrium temperature)\n" % round(self.t_eq))
            f.write("Fill gases: H2 + He, Fill Ratio = %.3f\n" % self.fill_ratio) # Should change this to display other fill gasses
            f.write("Atmosphere: 100 layers, 1e-4 - 1e6 Pa\n")
            f.write("Contributions: absorption,")
            if self.add_cia:
                f.write(" CIA (H2-H2, H2-He),")
            f.write(" Rayleigh\n")
            f.write("Wavelength grid: %d log-spaced bins, %.2f - %.2f um\n" % (self.num_of_points, self.start_wavelength, self.end_wavelength))
            f.write("Uncertainty: 1e-5\n\n")
            if self.rand_abundances:
                f.write("Random abundances (log-uniform in [1e-8, 1e-2], seed 42):\n")
            for mol, x in zip(self.molecules, self.abundances):
                f.write("  %-4s %.4e  (log10 = %.3f)\n" % (mol, x, np.log10(x)))

        for mol, x in zip(self.molecules, self.abundances):
            print(mol, "%.3e" % x)
        print("T =", round(self.t_eq), "K")

    def run(self):
        self.build_model()
        self.output_model()

class Retriever:
    """
    TauREx Retrieval Class
    """
    def __init__(self, params={}):
        self.data_path = params.get("data_path")
        self.out_path = params.get("out_path", 'output/')
        # output path needs final / to work
        if self.out_path[-1] != '/':
            self.out_path += '/'

        if not os.path.exists(self.out_path):
            os.makedirs(self.out_path)

        self.random_state = params.get("random_state", 42)
        self.num_live_points = params.get("num_live_points", 50)
        self.dump_model = params.get("dump_model", False)

        # Include parameters for forward model generation, just in case
        self.xsec_path = params.get("xsec_path")
        self.cia_path = params.get("cia_path")
        self.use_cia = params.get("use_cia", False)

        self.pl_name = params.get("pl_name", 'Planet')
        self.t_star = params.get("st_teff", 3457)
        self.r_star = params.get("st_rad", 0.411)
        self.a = params.get("a", 0.1429)
        # Calculate planet equilibrium temperature, for use in Isothermal model
        self.t_eq = self.t_star * np.sqrt(self.r_star * 0.00465047 / (2 * self.a))

        # Planet radius and mass must be in Jupiter units
        self.pl_r = params.get("pl_radj", 0.211)
        self.pl_mass = params.get("pl_massj", 0.02807)
        self.fill_gasses = params.get("fill_gasses", ['H2', 'He'])
        self.fill_ratio = params.get("fill_gasses_ratio", 0.172)

        self.start_wavelength = params.get("starting_wavelength", 0.6)
        self.end_wavelength = params.get("ending_wavelength", 5.2)
        self.num_of_points = params.get("num_of_points", 100)

        self.molecules = params.get("molecules", ['H2O', 'CH4', 'CO2', 'CO'])
        self.fit_molecules = params.get("fit_molecules", self.molecules)
        self.rand_abundances = params.get("randomize_abundances", False)
        self.abundances = params.get("abundances", [1.767e-06, 5.062e-03, 2.466e-04, 3.908e-05])

        for mol in self.fit_molecules:
            if mol not in self.molecules:
                print(mol + ' not included in forward model')

        np.random.seed(self.random_state)
        if self.rand_abundances:
            self.abundances = 10 ** np.random.uniform(-8, -2, len(self.molecules))  # between 1e-8 and 1e-2

        # Prior values
        self.mol_bounds = params.get("prior_molecular_boundaries", list(zip(np.asarray(self.abundances)/10,
                                                                            np.asarray(self.abundances)*10)))
        if len(self.fit_molecules) != len(self.mol_bounds):
            raise ValueError('Error getting prior molecular boundaries — size mismatch between fit_molecules and '
                             'prior_abundance_boundaries')
        self.rad_bounds = params.get("prior_radius_boundaries", [self.pl_r - 0.01, self.pl_r + 0.01])
        self.t_eq_bounds = params.get("prior_t_eq_boundaries", [self.t_eq - 10, self.t_eq + 10])

    def load_model(self, forward_model=False):
        # ---- Observation: the Task A spectrum ----
        from taurex.data.spectrum.observed import ObservedSpectrum
        self.obs = ObservedSpectrum(self.data_path)
        self.obin = self.obs.create_binner()

        # ---- Retrieval ----
        from taurex.optimizer.nestle import NestleOptimizer
        opt = NestleOptimizer(num_live_points=50)

        # If no model given, initialize a default forward model
        self.fm = forward_model
        if not forward_model:
            print("No forward model given, attempting to create one...")
            self.fm = ForwardModel({"pl_name": "Default"})

        opt.set_model(self.fm.transmission_model)
        opt.set_observed(self.obs)

        # Set starting boundaries
        if True:
            for i, mol in enumerate(self.fit_molecules):
                opt.enable_fit(mol)
                opt.set_boundary(mol, [self.mol_bounds[i][0], self.mol_bounds[i][1]])  # fitted in log10: -12 to -1
        opt.enable_fit('T')
        opt.set_boundary('T', [self.t_eq_bounds[0], self.t_eq_bounds[1]])  # was 150-600
        opt.enable_fit('planet_radius')
        opt.set_boundary('planet_radius', [self.rad_bounds[0], self.rad_bounds[1]])  # was 0.1-0.3

        self.optim = opt
        #print(opt.fitting_parameters)


    def plot_data(self):
        """
        Method to plot transmission spectrum alongside any loaded foward model
        :return:
        """
        from taurex.data.spectrum.observed import ObservedSpectrum
        from taurex.binning import SimpleBinner

        obs = ObservedSpectrum(self.data_path)
        # Make a logarithmic grid or a linear in the wavelength
        try:
            size = self.fm.num_of_points
            if len(obs.wavelengthGrid) < size:
                size = len(obs.wavelengthGrid)
            wngrid = np.sort(10000 / np.linspace(obs.wavelengthGrid[0], obs.wavelengthGrid[-1], size))
        except AttributeError:  # If no forward model given, just plot data
            size = len(obs.wavelengthGrid)
            if size > 100:
                size = 100
            wngrid = np.sort(
                10000 / np.linspace(obs.wavelengthGrid[0], obs.wavelengthGrid[-1], size))
        bn = SimpleBinner(wngrid=wngrid)

        bin_obs = bn.bindown(obs.wavenumberGrid, obs.spectrum)
        errorbars = bn.bindown(obs.wavenumberGrid, obs.errorBar)

        plt.figure()
        plt.errorbar(1e4 / wngrid, bin_obs[1], yerr=errorbars[1], label='Obs')
        try:
            plt.plot(1e4 / wngrid, bn.bin_model(self.fm.transmission_model.model(obs.wavenumberGrid))[1],label='TM')
            plotting_synth = True
        except AttributeError:
            plotting_synth = False
            print('No forward model loaded, plotting only data...')

        plt.xlabel('Wavelength (um)')
        plt.ylabel('(Rp/Rs)$^2$')
        if plotting_synth:
            plt.title('Observed vs. Synthetic Spectra')
        else:
            plt.title('Observed Spectrum')
        plt.legend()
        plt.show()

    def optimize(self):
        """
        Run atmospheric retrieval and output relevant results, as a text file containing retrieved parameters and
        posterior distribution plots
        """
        solution = self.optim.fit()
        taurex.log.disableLogging()

        if self.dump_model:
            import pickle
            pickle.dump(solution, open("retrieval_output_dump.p", "wb"))

        # ---- Posteriors: weighted median and 68% interval ----
        fit_names = list(self.optim.fit_names)  # e.g. ['planet_radius', 'T', 'log_H2O', ...]
        names = [n.replace('log_', '') for n in fit_names]  # gases are fitted in log10
        samples = self.optim.get_samples(0)
        weights = self.optim.get_weights(0)
        np.savetxt(self.out_path + "test_samples.txt", np.column_stack([weights, samples]),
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
        self.optim.update_model(np.array([results[name][0] for name in names]))
        bin_wn, best_model, _, _ = self.obin.bin_model(self.fm.transmission_model.model(self.obs.wavenumberGrid))

        labels = {'planet_radius': 'R$_p$ (R$_J$)', 'T': 'T (K)'}
        if 'H20' in self.fit_molecules:
            labels['H2O'] = 'log H$_2$O'
        if 'CH4' in self.fit_molecules:
            labels['CH4'] = 'log CH$_4$'
        if 'CO2' in self.fit_molecules:
            labels['CO2'] = 'log CO$_2$'
        if 'CO' in self.fit_molecules:
            labels['CO'] = 'log CO'
        if 'O2' in self.fit_molecules:
            labels['O2'] = 'log O$_2$'
        for mol in self.fit_molecules:
            if mol not in labels:
                labels[mol] = 'log ' + str(mol)

        # ---- Plot 1: posterior distributions ----
        if len(names) > 6:
            print('Posterior distribution plots may not appear correctly with >6 fitting parameters')

        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
        for ax, (i, name) in zip(axes.flat, enumerate(names)):
            lo, hi = weighted_quantiles(samples[:, i], weights, [0.001, 0.999])
            pad = 0.1 * (hi - lo)
            ax.hist(samples[:, i], bins=40, weights=weights, range=(lo - pad, hi + pad),
                    color='tab:blue', alpha=0.7)
            med, ep, em = results[name]
            ax.axvline(med, color='k', ls='-', label='median')
            ax.axvline(med - em, color='k', ls=':')
            ax.axvline(med + ep, color='k', ls=':')
            ax.set_xlabel(labels.get(name, name))
            ax.set_yticks([])
        axes.flat[0].legend(fontsize=8)
        fig.suptitle('Posterior distributions (synthetic spectrum)')
        fig.tight_layout()
        fig.savefig(self.out_path + "posteriors.png", dpi=150)

        # ---- Plot 2: input spectrum vs retrieved model ----
        plt.figure(figsize=(10, 4.5))
        plt.errorbar(self.obs.wavelengthGrid, self.obs.spectrum * 1e6, self.obs.errorBar * 1e6, fmt='.', ms=3,
                     color='k', label='Synthetic spectrum')
        plt.plot(self.obs.wavelengthGrid, best_model * 1e6, color='tab:red', label='Retrieved model (median)')
        plt.xscale('log')
        plt.xlabel('Wavelength (um)')
        plt.ylabel('(Rp/Rs)$^2$ (ppm)')
        plt.legend()
        plt.title('Input vs retrieved spectrum')
        plt.tight_layout()
        plt.savefig(self.out_path + "spectrum.png", dpi=150)

        # Dictionary for storing input values:
        inputs = {}
        inputs['T'] = self.t_eq
        inputs['planet_radius'] = self.pl_r
        for mol, abund in zip(self.fit_molecules, self.abundances):
            inputs[mol] = np.log10(abund)
        # ---- Text file ----
        with open(self.out_path + "retrieval_parameters.txt", "w") as f:
            f.write("Retrieval Results\n\n")
            f.write("Optimizer: Nestle (nested sampling), %d live points\n" % self.num_live_points)
            f.write("Forward model: (isothermal, H2/He fill %0.2f, 100 layers 1e-4-1e6 Pa,\n" % self.fill_ratio)
            f.write("               absorption")
            if self.use_cia:
                f.write(" + CIA")
            f.write(" + Rayleigh; star and planet mass fixed)\n")

            mol_prior_parts = []
            for name, (low, high) in zip(self.fit_molecules, self.mol_bounds):
                if low > 0 and high > 0:
                    log_low, log_high = np.log10(low), np.log10(high)
                    mol_prior_parts.append(f"{name}: log10 X in [{log_low:.2f}, {log_high:.2f}]")
                else:
                    mol_prior_parts.append(f"{name}: X in [{low:.3e}, {high:.3e}]")

            f.write("Priors:" + ", ".join(mol_prior_parts))
            f.write(" For:")
            for name in self.fit_molecules:
                f.write(" " + name)
            f.write("; ")
            f.write("T in [%d, %d] K;  Rp in [%0.2f, %0.2f] R_jup\n\n" % (self.t_eq_bounds[0], self.t_eq_bounds[1],
                                                                          self.rad_bounds[0], self.rad_bounds[1]))
            f.write("%-15s %12s %12s %12s %12s\n" % ("parameter", "input", "retrieved", "+err", "-err"))
            for name in names:
                med, ep, em = results[name]
                f.write("%-15s %12.4f %12.4f %12.4f %12.4f\n" % (
                    name + (" (log10)" if name in self.fit_molecules else ""), inputs[name], med, ep, em))
            f.write("\nUnits: T in K, planet_radius in Jupiter radii\n")
            f.write("Retrieved = weighted median of the posterior; errors = 84th - 50th and 50th - 16th percentiles.\n")
            f.write("\n95% upper limits (log10 mixing ratio):\n")
            for i, name in enumerate(names):
                if name in self.fit_molecules:
                    f.write("  %-4s < %.2f\n" % (name, weighted_quantiles(samples[:, i], weights, 0.95)))

        # ---- Save output spectrum ----
        best_wl = 10000 / bin_wn
        order = np.argsort(best_wl)
        best_wl, best_model = best_wl[order], best_model[order]

        # Fake error bars, for data completeness
        noise_level = 1e-5
        best_err = np.full_like(best_model, noise_level)

        np.savetxt(self.out_path + self.pl_name + "_retrieved_spectrum.dat",
                   np.column_stack([best_wl, best_model, best_err]), header="wavelength_um  (Rp/Rs)^2  uncertainty")


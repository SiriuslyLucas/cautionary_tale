"""Build the Task B spectrum from the two NASA archive IPAC tables."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.table import Table

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("niriss")
    parser.add_argument("nirspec")
    args = parser.parse_args()
    output = Path(__file__).parent
    fig, ax = plt.subplots(figsize=(9, 4.5))
    datasets = []
    for path, label, count, color in [(args.niriss, "NIRISS SOSS", 1010, "#087a78"),
                                      (args.nirspec, "NIRSpec G395H", 3401, "#935429")]:
        table = Table.read(path, format="ascii.ipac")
        wave, depth, plus, minus = [np.asarray(table[name]) for name in
            ["CENTRALWAVELNG", "PL_TRANDEP", "PL_TRANDEPERR1", "PL_TRANDEPERR2"]]
        assert len(wave) == count and np.allclose(plus, -minus) and (plus > 0).all()
        data = np.column_stack((wave, depth / 100, plus / 100))
        assert np.isfinite(data).all()
        datasets.append(data)
        # Keep native data in the file. Bin each instrument independently for display.
        for i, group in enumerate(np.unique(np.floor(np.log(wave) * 40))):
            mask = np.floor(np.log(wave) * 40) == group
            weights = data[mask, 2] ** -2
            ax.errorbar(np.average(wave[mask], weights=weights),
                        1e6 * np.average(data[mask, 1], weights=weights),
                        yerr=1e6 / np.sqrt(weights.sum()), fmt="o", ms=3, color=color,
                        label=label if i == 0 else None)
    all_data = np.vstack(datasets)
    np.savetxt(output / "K2-18b_spectrum_assignment3_taskB.dat", all_data[np.argsort(all_data[:, 0])],
               fmt="%.10g", header="wavelength_um transit_depth_fraction uncertainty_fraction")
    ax.set(xlabel="Wavelength (µm)", ylabel="Transit depth (ppm)", title="K2-18 b observed by JWST")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "K2-18b_spectrum_assignment3.png", dpi=180)

if __name__ == "__main__":
    main()

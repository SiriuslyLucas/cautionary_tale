# Daneel — Computational Astrophysics 2026–27

A teaching package for modelling exoplanet transits and building detection
pipelines. The repository contains the course example code, a runnable CLI,
and Sphinx documentation.

Documentation: <https://tiziano1590.github.io/comp_astro_26/>.

## Installation

### Prerequisites

- Python >= 3.10

### Install from source

```bash
git clone https://github.com/tiziano1590/comp_astro_26.git
cd comp_astro_26
pip install .
```

### Development installation

```bash
pip install -e '.[dev,docs]'
```

## Usage

After installation, you can run daneel from the command line:

```bash
daneel -i <input_file> --transit [--output lightcurve.png]
```

Daneel can only be run from the command line after proper installation. Alternatively, daneel can be run with the command:

```bash
python [PATH TO DANEEL SRC]/src/daneel/__main__.py -i <input_file> --transit [--output lightcurve.png]
```

### Command-line options

- `-i, --input`: Input parameter file (required)
- `-t, --transit`: Generate a transit light curve from the YAML input
- `-d, --detect`: Reserved for the course detection exercise
- `-a, --atmosphere`: Reserved for the course atmosphere exercise
- `-o, --output`: Output path for the transit plot (default: `lc.png`)
-`-dm, -detection_mode`: Detection modality, either train (to train a CNN/RF) or evaluate
-`-of, --output_folder`: Output folder for training a CNN/RF/DT model (default: `model`)
- `--dream`: Train a GAN on TESS light curves and generate synthetic transits (see below)
-`-a, --atmosphere:` Build a forward model of a transmission spectrum and/or run an atmospheric retrieval on a given spectrum, using TauREx
-`-am`: Modality for atmospheric modeling/retrieval, either model or retrieve

### Examples

```bash
# Plot light curve of K2-18b from parameter file
daneel -i examples/K2-18b.yaml --transit --output K2-18b_lightcurve.png
# Can run this command with a parameter file outside of the github repository, if path is provided

# Run exoplanet detection
daneel -i examples/params.yaml --transit --output lightcurve.png

# Train a CNN Model to recognize transits in TESS flux data
daneel -i examples/CNN.yaml --detect -m cnn -dm train -of cnn_model

# Evaluate transit data using a trained RF model
daneel -i examples/RF.yaml --d -m rf -dm evaluate

# Generate synthetic transit light curves with a GAN (needs PyTorch)
daneel -i examples/dream.yaml --dream

# Generate forward model from included K2-18b parameter file
daneel -i examples/K2-18b.yaml --atmosphere -am model

# Run atmospheric retrieval (includes forward model generation using given parameters)
daneel -i examples/K2-18b.yaml --atmosphere -am retrieve
```

## Dreaming new worlds (`--dream`)

`daneel.dream` trains a Generative Adversarial Network on TESS light curves and
generates new, synthetic ones. The code is the
[PyTorch DCGAN tutorial](https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
(also used in `Machine_learning_theoretical_lecture.ipynb`), with the image size changed
from 64 × 64 colour images to 44 × 44 images with one channel, a smaller batch size
(32) and label smoothing (real label 0.9). It needs PyTorch:

```bash
pip install torch
daneel -i examples/dream.yaml --dream
```

The training data path, output folder and number of epochs are set in
`examples/dream.yaml`; the network settings are at the top of
`src/daneel/dream/gan.py`, as in the tutorial.

How it works:

1. Each light curve in `tess_data.csv` has 1000 flux values and 1000 flux errors.
   Together they form a 2000-sample curve, which is truncated to
   1936 = 44 × 44 points and reshaped row by row into a 44 × 44 image.
   Only planet light curves are used, without the noisiest 20% of stars, and the
   bottom of the transit dips is not clipped, so the GAN can learn them.
2. The generator turns a random vector `z` into a 44 × 44 image; the
   discriminator learns to tell real images from generated ones.
3. Generated images are flattened back (row by row) into 1D light curves and
   plotted next to real ones.

Outputs in `output_dir`: `dream_generated_lightcurves.png` (real vs generated
curves in 1D), `dream_images_44x44.png` (real vs generated images),
`dream_losses.png` and `dream_samples.npy` (64 generated curves).

### Limitations of the 44 × 44 representation

- **Fake neighbours:** the pixel below point *i* is point *i* + 44, so the 2D
  convolutions combine fluxes 44 time steps apart as if they were adjacent.
- **Seams:** points 43 and 44 are consecutive in time but sit on opposite edges
  of the image, so generated curves can jump every 44 points.
- **Split transits:** a dip longer than 44 points is cut across several rows.
- **Wrong symmetry:** one row down is a 44-point shift, one column right is a
  1-point shift, but the convolutions treat both directions the same way.
- **Mixed quantities and truncation:** half of each image is flux errors, and the
  last 64 values are thrown away.
- **Small data set:** transit dips are a tiny fraction of the pixels, so the GAN
  mostly learns the noise.

A 1D GAN working directly on the flux curve would avoid the first four problems.

## Input File Format

The input file should be a YAML file containing the necessary parameters for the analysis.

## Development

Run the test suite and style checks with:

```bash
pytest
ruff check .
```

Build the documentation with `make -C docs html`.

## License

This project is licensed under the GNU General Public License v3.0.

## Author

Tiziano Zingales (tiziano.zingales@unipd.it)

# daneel.dream - generate synthetic transit light curves with a GAN.
#
# Code from the PyTorch DCGAN tutorial (also used in
# Machine_learning_theoretical_lecture.ipynb):
# https://pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html
#
# Changes from the tutorial:
#  - image_size 64 -> 44 and nc 3 -> 1 (one channel: flux), so the
#    Generator and Discriminator have fewer layers
#  - the face images are replaced by TESS light curves, each truncated to
#    44 x 44 = 1936 points and reshaped to a 44 x 44 image
#  - the noisiest 20% of stars are removed and the transit dips are not clipped
#    (otherwise the GAN does not learn the dips)
#  - batch_size 128 -> 32 and real_label 1 -> 0.9 (label smoothing)
#  - at the end, the generated images are flattened back into 1D light curves

import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data

# Inputs (same as the tutorial, except image_size and nc)
workers = 0         # Number of workers for dataloader
batch_size = 32     # Batch size during training (tutorial: 128)
image_size = 44     # Spatial size of training images (tutorial: 64)
nc = 1              # Number of channels in the training images (tutorial: 3)
nz = 100            # Size of z latent vector (i.e. size of generator input)
ngf = 64            # Size of feature maps in generator
ndf = 64            # Size of feature maps in discriminator
lr = 0.0002         # Learning rate for optimizers
beta1 = 0.5         # Beta1 hyperparameter for Adam optimizers
ngpu = 1            # Number of GPUs available. Use 0 for CPU mode.


# custom weights initialization called on ``netG`` and ``netD``
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


# Generator Code
class Generator(nn.Module):
    def __init__(self, ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is Z, going into a convolution
            nn.ConvTranspose2d(nz, ngf * 2, 11, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # state size. ``(ngf*2) x 11 x 11``
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # state size. ``(ngf) x 22 x 22``
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. ``(nc) x 44 x 44``
        )

    def forward(self, input):
        return self.main(input)


class Discriminator(nn.Module):
    def __init__(self, ngpu):
        super(Discriminator, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is ``(nc) x 44 x 44``
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. ``(ndf) x 22 x 22``
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. ``(ndf*2) x 11 x 11``
            nn.Conv2d(ndf * 2, 1, 11, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, input):
        return self.main(input)


def load_light_curves(dataroot, label=1):
    """Replaces the tutorial's ImageFolder: light curves -> 44 x 44 images in [-1, 1]."""
    df = pd.read_csv(dataroot)
    if label is not None:
        df = df[df['label'] == label]          # planets only
    flux = df[[c for c in df.columns if c.startswith('flux_') and not c.startswith('flux_err')]].values
    flux_err = df[[c for c in df.columns if c.startswith('flux_err_')]].values

    # relative flux and errors, so both are small numbers around 0
    median = np.nanmedian(flux, axis=1, keepdims=True)
    curves = np.hstack([flux / median - 1, flux_err / median])   # 2000-sample curve
    curves = np.nan_to_num(curves)[:, :image_size * image_size]  # truncate to 1936 points

    # drop the noisiest 20% of stars: their transits are buried in the noise
    flux_part = curves[:, :flux.shape[1]]
    scatter = 1.4826 * np.median(np.abs(flux_part - np.median(flux_part, 1, keepdims=True)), 1)
    curves = curves[scatter <= np.percentile(scatter, 80)]

    # scale to [-1, 1] like transforms.Normalize(0.5, 0.5) in the tutorial
    # (upward outliers above the 99th percentile are clipped; the low limit is the
    #  0.05th percentile, so the bottom of the transit dips is kept)
    lo, hi = np.percentile(curves, [0.05, 99])
    curves = np.clip(curves, lo, hi)
    images = ((curves - lo) / (hi - lo) - 0.5) / 0.5
    images = images.reshape(-1, nc, image_size, image_size)     # row by row
    return torch.tensor(images, dtype=torch.float32), lo, hi


def dream(params):
    dataroot = params['data_path']                  # Root directory for dataset
    num_epochs = params.get('num_epochs', 200)      # Number of training epochs
    output_dir = params.get('output_dir', 'dream_output')
    os.makedirs(output_dir, exist_ok=True)

    # Set random seed for reproducibility
    manualSeed = 999
    print("Random Seed: ", manualSeed)
    random.seed(manualSeed)
    np.random.seed(manualSeed)
    torch.manual_seed(manualSeed)
    torch.use_deterministic_algorithms(True)  # Needed for reproducible results

    # Create the dataset and the dataloader
    images, lo, hi = load_light_curves(dataroot, params.get('label', 1))
    print(f"{len(images)} light curves -> {image_size} x {image_size} images")
    dataset = torch.utils.data.TensorDataset(images)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                             shuffle=True, num_workers=workers)

    # Decide which device we want to run on
    device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")

    # Create the generator
    netG = Generator(ngpu).to(device)
    if (device.type == 'cuda') and (ngpu > 1):
        netG = nn.DataParallel(netG, list(range(ngpu)))
    netG.apply(weights_init)
    print(netG)

    # Create the Discriminator
    netD = Discriminator(ngpu).to(device)
    if (device.type == 'cuda') and (ngpu > 1):
        netD = nn.DataParallel(netD, list(range(ngpu)))
    netD.apply(weights_init)
    print(netD)

    # Initialize the ``BCELoss`` function
    criterion = nn.BCELoss()

    # Create batch of latent vectors that we will use to visualize
    #  the progression of the generator
    fixed_noise = torch.randn(64, nz, 1, 1, device=device)

    # Establish convention for real and fake labels during training
    real_label = 0.9   # label smoothing (tutorial: 1.)
    fake_label = 0.

    # Setup Adam optimizers for both G and D
    optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(beta1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(beta1, 0.999))

    # Training Loop

    # Lists to keep track of progress
    G_losses = []
    D_losses = []
    iters = 0

    print("Starting Training Loop...")
    # For each epoch
    for epoch in range(num_epochs):
        # For each batch in the dataloader
        for i, data in enumerate(dataloader, 0):

            ############################
            # (1) Update D network: maximize log(D(x)) + log(1 - D(G(z)))
            ###########################
            ## Train with all-real batch
            netD.zero_grad()
            # Format batch
            real_cpu = data[0].to(device)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            # Forward pass real batch through D
            output = netD(real_cpu).view(-1)
            # Calculate loss on all-real batch
            errD_real = criterion(output, label)
            # Calculate gradients for D in backward pass
            errD_real.backward()
            D_x = output.mean().item()

            ## Train with all-fake batch
            # Generate batch of latent vectors
            noise = torch.randn(b_size, nz, 1, 1, device=device)
            # Generate fake image batch with G
            fake = netG(noise)
            label.fill_(fake_label)
            # Classify all fake batch with D
            output = netD(fake.detach()).view(-1)
            # Calculate D's loss on the all-fake batch
            errD_fake = criterion(output, label)
            # Calculate the gradients for this batch, accumulated (summed) with previous gradients
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            # Compute error of D as sum over the fake and the real batches
            errD = errD_real + errD_fake
            # Update D
            optimizerD.step()

            ############################
            # (2) Update G network: maximize log(D(G(z)))
            ###########################
            netG.zero_grad()
            label.fill_(real_label)  # fake labels are real for generator cost
            # Since we just updated D, perform another forward pass of all-fake batch through D
            output = netD(fake).view(-1)
            # Calculate G's loss based on this output
            errG = criterion(output, label)
            # Calculate gradients for G
            errG.backward()
            D_G_z2 = output.mean().item()
            # Update G
            optimizerG.step()

            # Output training stats
            if i % 50 == 0:
                print('[%d/%d][%d/%d]\tLoss_D: %.4f\tLoss_G: %.4f\tD(x): %.4f\tD(G(z)): %.4f / %.4f'
                      % (epoch, num_epochs, i, len(dataloader),
                         errD.item(), errG.item(), D_x, D_G_z1, D_G_z2))

            # Save Losses for plotting later
            G_losses.append(errG.item())
            D_losses.append(errD.item())

            iters += 1

    # Results: loss versus training iteration
    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(G_losses, label="G")
    plt.plot(D_losses, label="D")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(output_dir, 'dream_losses.png'), dpi=200)
    plt.close()

    # Fake images from the trained generator
    with torch.no_grad():
        fake = netG(fixed_noise).detach().cpu().numpy()

    # Real Images vs. Fake Images
    plt.figure(figsize=(15, 6))
    for k in range(6):
        plt.subplot(2, 6, k + 1)
        plt.axis("off")
        plt.imshow(images[k, 0], cmap='gray', vmin=-1, vmax=1)
        plt.subplot(2, 6, k + 7)
        plt.axis("off")
        plt.imshow(fake[k, 0], cmap='gray', vmin=-1, vmax=1)
    plt.suptitle("Top: Real Images  -  Bottom: Fake Images")
    plt.savefig(os.path.join(output_dir, 'dream_images_44x44.png'), dpi=200)
    plt.close()

    # New: flatten the images back (row by row) into 1D light curves and undo the scaling
    real_curves = (images[:6].numpy().reshape(6, -1) * 0.5 + 0.5) * (hi - lo) + lo
    fake_curves = (fake.reshape(len(fake), -1) * 0.5 + 0.5) * (hi - lo) + lo
    np.save(os.path.join(output_dir, 'dream_samples.npy'), fake_curves)

    fig, axes = plt.subplots(6, 2, figsize=(14, 13), sharex=True, sharey=True)
    for k in range(6):
        axes[k, 0].plot(real_curves[k], '.', ms=1.5, color='C0')
        axes[k, 1].plot(fake_curves[k], '.', ms=1.5, color='C3')
        for ax in axes[k]:
            ax.axvline(1000, color='k', ls='--', lw=0.8)   # flux | flux errors
        axes[k, 0].set_ylabel('Relative flux')
    axes[0, 0].set_title('Real light curves')
    axes[0, 1].set_title('Generated light curves')
    for ax in axes[-1]:
        ax.set_xlabel('Point (left of dashed line: flux, right: flux errors)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dream_generated_lightcurves.png'), dpi=200)
    plt.close()

    print(f"Saved figures and generated curves to {output_dir}/")

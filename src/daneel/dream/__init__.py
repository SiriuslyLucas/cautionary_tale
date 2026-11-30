"""daneel.dream -- generate synthetic transit light curves with a GAN."""

from .gan import dream, Generator, Discriminator

__all__ = ["dream", "Generator", "Discriminator"]

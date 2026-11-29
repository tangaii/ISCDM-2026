"""CTA-GAN trainer package.

The upstream repository eagerly imported every historical trainer here.  That
made importing the reusable registration module fail when optional Visdom and
LPIPS dependencies were absent.  The experiment adapter imports the official
``trainer.reg`` module directly, so keep package import side effects empty.
The original entry points remain available by importing their modules
explicitly, as in the upstream source.
"""

__all__ = []

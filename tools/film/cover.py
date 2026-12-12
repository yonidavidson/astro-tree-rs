"""Generate the hero from the same spectral data and camera as the movie."""
from render import cloud, gas
cloud(1.4, gas, -.38, .37, 17.4, 485)[0].save('docs/l1448.webp',quality=95)

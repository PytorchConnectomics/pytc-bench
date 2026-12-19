"""SNEMI3D Grand Challenge evaluation region."""

import math


def gc_snemi_crop(shape: tuple[int, int, int]) -> tuple[slice, slice, slice]:
    """Snemi3d.slice in PytorchConnectomics/snemi3d-gc@63b2c142a57f3bdacf7741395bd077e1e29f6cde."""
    z, y, x = shape
    new_z = z / 2
    width = int(math.sqrt(z * y * x * 0.33 / new_z))
    z0, z1 = int(new_z // 2), int(new_z / 2 + new_z)
    y0, x0 = y // 2 - width // 2, x // 2 - width // 2
    return slice(z0, z1), slice(y0, y0 + width), slice(x0, x0 + width)

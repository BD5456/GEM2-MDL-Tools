# -*- coding: utf-8 -*-
"""Alpha helpers shared by texture export (no bpy)."""
from __future__ import annotations


def transparent_is_border_padding(alpha, thresh=2.0 / 255.0, border_frac=0.02):
    """True when every transparent texel sits in a thin atlas-edge band.

    GFA/Unity clothing atlases often keep a fully transparent strip on the
    image bottom. After GEM writes ``v' = 1-v``, hem UVs land in that strip
    and ``{blend test}`` punches a crack along the skirt edge.
    """
    import numpy as np

    alpha = np.asarray(alpha)
    if alpha.ndim != 2 or alpha.size == 0:
        return False
    height, width = alpha.shape
    transparent = alpha <= float(thresh)
    if not transparent.any():
        return True
    band_y = max(1, int(np.ceil(height * float(border_frac))))
    band_x = max(1, int(np.ceil(width * float(border_frac))))
    interior = transparent[band_y:height - band_y, band_x:width - band_x]
    return not bool(interior.any())


def dilate_opaque_alpha(pixels, radius=2, thresh=0.5):
    """Expand opaque alpha by ``radius`` texels (max filter). In-place RGBA."""
    import numpy as np

    if radius <= 0:
        return
    alpha = pixels[:, :, 3]
    opaque = alpha >= float(thresh)
    grown = opaque.copy()
    for dy in range(-int(radius), int(radius) + 1):
        for dx in range(-int(radius), int(radius) + 1):
            if dy == 0 and dx == 0:
                continue
            grown |= np.roll(np.roll(opaque, dy, axis=0), dx, axis=1)
    pixels[:, :, 3] = np.where(grown, np.maximum(alpha, 1.0), alpha)

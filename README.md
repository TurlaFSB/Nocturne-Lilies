# NOCTURNE / AURORA

Procedural stargazer lilies woven from 3D geometry and luminous optical fibers. No external image assets or AI-generated imagery are used.

[![Render Nocturne](https://github.com/TurlaFSB/Nocturne-Lilies/actions/workflows/render.yml/badge.svg)](https://github.com/TurlaFSB/Nocturne-Lilies/actions/workflows/render.yml)

<p align="center">
  <img src="assets/aurora.png" alt="Aurora procedural stargazer lilies" width="650">
</p>

[Animated optical shimmer](assets/aurora.gif) · [Full-resolution artwork](assets/aurora.png)

The workflow generates both files automatically. The new images will be available after its first successful run.

## Rendering pipeline

- Over one million triangles of parametric flower geometry.
- Over 32,000 geometry-anchored 3D fiber curves at the default HD render settings.
- Cubic Bézier silk bridges, depth-tested subpixel light accumulation, diffraction spikes.
- Procedural pigmentation, soft shadow sampling, approximate translucency and multi-scale bloom.
- A 60-frame seamless shimmer for the README; the animation modulates emitted light, not flower growth.

## Reproduce locally

```bash
python -m pip install -r requirements.txt
python aurora.py --width 2000 --height 2200 --supersample 1 --output aurora.png
python aurora_motion.py --input aurora.png --output aurora.gif --width 560 --frames 60
```

Increase supersampling for smoother edges at greater memory cost. This is a custom software rasterizer with stylized optical effects, not a physically based path tracer.

## Embed on a profile

After the workflow publishes the assets:

```html
<img src="https://raw.githubusercontent.com/TurlaFSB/Nocturne-Lilies/main/assets/aurora.gif" width="560" alt="Nocturne Aurora">
```

The earlier Gossamer post-processing renderer remains available in `sparkle.py`.

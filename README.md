# NOCTURNE / PRISM

Procedural stargazer lilies with multi-light deferred shading and geometry-anchored optical fibers. No external image assets or AI-generated imagery are used.

[![Render Nocturne](https://github.com/TurlaFSB/Nocturne-Lilies/actions/workflows/render.yml/badge.svg)](https://github.com/TurlaFSB/Nocturne-Lilies/actions/workflows/render.yml)

<p align="center">
  <img src="assets/prism.gif" alt="PRISM procedural luminous stargazer lilies" width="560">
</p>

[Full-resolution artwork](assets/prism.png) · [Render workflow](https://github.com/TurlaFSB/Nocturne-Lilies/actions)

The workflow generates both assets. They appear after its first successful run.

## PRISM V6

- 1,075,060 procedural mesh triangles and 31,676 optical fiber curves in the default 2000 × 2400 render.
- Deferred geometry buffers, microfacet GGX highlights, three independently shadow-mapped directional lights, and screen-space ambient occlusion.
- Approximate thin-sheet light transmission, procedural pigment, irregular speckles, and fine surface normal perturbations.
- Geometry-anchored fibers, diffraction glints, and optical bloom.
- 60-frame looping shimmer, not a growth simulation.

The renderer uses software rasterization, not full path tracing.

## Reproduce locally

```bash
python -m pip install -r requirements.txt
python prism.py --width 2000 --height 2400 --supersample 1 --output prism.png
python aurora_motion.py --input prism.png --output prism.gif --width 560 --frames 60
```

For a quick preview, use 850 × 1020. Higher supersampling requires more memory.

## Embed on your profile

Once published:

```html
<img src="https://raw.githubusercontent.com/TurlaFSB/Nocturne-Lilies/main/assets/prism.gif" width="560" alt="Nocturne PRISM">
```

Earlier renderers remain available in `aurora.py` and `sparkle.py`.

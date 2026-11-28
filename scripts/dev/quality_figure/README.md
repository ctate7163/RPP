# Station quality figure (prototype, 27 Nov 2026)

`qfig.py <station folder> <label> <out.png> [dpi, default 200]` - one page per station: the horizon band with frame seams, sky fill and
clean-sky edges (A), seam steps (B), range by azimuth (C), the full 3D file rendered as in the viewer from the pivot and
1 m off it (D, E), from above (F), close-ups of the largest terrain anomalies (G) and of the horizon (H), and numbers.

Renders: `r.html` + `rshot.mjs` (three.js r170 with GLTFLoader in headless Chrome through Playwright; the viewer's
vendor folder plus GLTFLoader.js and BufferGeometryUtils.js). Paths are the cloud workspace's; to run on the PC it
needs Node, Playwright and Chrome, or a Python renderer in their place.

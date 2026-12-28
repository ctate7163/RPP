# The 3D assets of a station: terms and how each is made

This page fixes the words RPP and RPV use for a station's geometry, so code, logs, the viewer, paper 3 and the
LPSC abstract describe the same things the same way. The numbers of the cloud and of the reconstruction mesh are
Rockytop Sol0474 on RPP 1.1.2 (5–6 Dec 2026); the viewer terrain mesh and the full 3D model are described as 1.2.2 makes them.

## The chain

```
images + camera models + block alignment
        |  COLMAP patch-match stereo (per image)            -> MVS depth maps     (colmap/dense*/stereo/depth_maps)
        |  fusion of the depth maps (two views agree)       -> fused point cloud  (colmap/dense*/fused.ply)
        v
reconstruction mesh  (mesh.ply, `rpp mesh`)            full 3D, untextured, 75 m; never shown as a mesh
   + ground plane to 75-300 m + sky at infinity          = the ray-casting scene
        |-- ray cast from every image                   -> rendered depth maps (maps/, `rpp depthmaps`)
        |-- ray cast from the two ODS eye circles,
        |   each ray colored by blending the frames     -> ODS panoramas       (RPV modes 1-3)
        v
viewer terrain mesh  (`<label>_station_mesh_terrain.*`, rover_photogrammetry.ibr.station_mesh)   full 3D, simplified, textured, 40 m
   + rover model (posed CAD, Navcam texture)            -> `<label>_station_mesh.glb`     (RPV mode 4)
   + the far land, sewn to its rim, to the skyline      -> `<label>_station_scape.glb`    (RPV modes 5-6)
```

## The terms

**MVS depth maps.** COLMAP's per-image depth (`*.geometric.bin`) from patch-match stereo, kept for a station
where at least one other view agrees: often one stereo pair alone sees its far ground. Measured, per image, with gaps.

**Fused point cloud.** The MVS depth maps fused into one cloud for the block's terrain frames (Rockytop: 35.8 million
points from `dense_block_FN/fused.ply`, Navcam and front Hazcam). The measurement every later geometry is checked
against ("MVS support").

**Reconstruction mesh** (`mesh.ply`; in code "the mesh", "the station's mesh"). The fused points meshed and
cleaned: Poisson per range zone (0–4 m a height field with Poisson patches on steep faces; 4–12 m, 12–20 m, …
Poisson), floaters, rubber sheets across occlusion edges and unsupported triangles removed (with z84, also steep long
slivers no MVS point carries), the ground under the rover filled in the terrain-only variant. 3.5 million triangles
to 75 m from the mast axis, a fitted ground plane beyond, the sky at infinity past that. Full 3D: overhangs and
undercuts are kept. Untextured. It is the geometry the **panoramas** and the **rendered depth maps** are cast from;
the viewer never shows it as a mesh. (COLMAP's Delaunay mesher is used where its executable is configured; on the
current PC runs the report names Open3D Poisson.)

**Rendered depth maps** (`maps/<image>.npz`, `rpp depthmaps`). The reconstruction mesh ray-cast from each image:
depth, range, normal, incidence, shadow. Consistent with each other by construction. Not the MVS depth maps.

**ODS panoramas** (`<label>_ods_left/right`, `_360_3DTD`). Omnidirectional stereo: for each eye, rays from a circle
of the interpupillary radius about the pivot meet the ray-casting scene, and each is colored by blending the frames
that see that point. RPV modes 1–3 (terrain only; terrain with the rover projected; terrain with the 3D rover).

**Viewer terrain mesh** (`<label>_station_mesh_terrain.npz/.json/.jpg`; in code "the terrain"; in conversation it was
called "the surface"). Since 1.1.3 it is the reconstruction mesh itself, made lighter for viewing, within 40 m of the
mast axis:

1. its own triangles, overhangs and the sides of rocks included, **simplified** to 550,000, most of them near the mast.
   Small loose pieces are left out, and so is ground that had been filled in under a measured surface;
2. most **openings** in it are closed when the viewer's file is put together, each from its own rim, so that no black
   shows through. These triangles are not measured; the file's record counts them and their area.

Textured with one map, 8192 px a side, or 16384 px at a Mastcam-Z station and where the Navcam frames are at full
resolution. A texel is a direction from the pivot (azimuthal equidistant), so the near terrain gets the most texels;
faces that the pivot cannot see get their own cells. Colored by the same blend as the panoramas. Shown in RPV modes 4–6.

From 1.0.5 to 1.1.2 it was a height field on a 2.5 cm grid ("the sheet", "the top sheet" in the code) with the faces of
rocks put in from the mast's view; `RPP_STATION_SURFACE=sheet` still makes that one.

**Rover model.** The Perseverance CAD model posed on the station's deck targets (Navcam points), textured where the
Navcams see it from within 1 m of the pivot. In the panoramas (mode 3) and in the glTF files (modes 4–6).

**Full-3D model** (the glTF files). `<label>_station_mesh.glb` = viewer terrain mesh + rover model (mode 4, with the
terrain-only panorama as the backdrop beyond 40 m); `<label>_station_scape.glb` = the same with the far land and no
panorama behind (modes 5 and 6). Since 1.2.2 its terrain and far land are one surface, cut along the station's skyline
(`rover_photogrammetry.ibr.one_surface`); before that the far land was a shell of its own that began inside the terrain. A terrain without one closed
rim still gets the shell, and the model check says so.

**Small copies for the viewer.** `<file>_compact.glb` beside a station's `*_station_scape.glb` and `*_rover_surface.glb` is
what the page loads: the same triangles in a third of the size (`rover_photogrammetry.ibr.compact`; points rounded to 0.06 mm, the rover's to
0.015 mm, pictures unchanged). `<file>_compact_8k.glb` is the one for headsets and phones where the terrain's picture is
16384 px. `<skin>_8k.jpg` is the same for the color views (enhanced and DCS). The files
without the suffix are the full ones: use these in Blender and other programs.

## Which asset a change reaches

| Change in | Reaches | Needs |
|---|---|---|
| fusion, cameras, masks | everything | the dense step again |
| `rover_photogrammetry/ibr/mesh.py` (reconstruction mesh) | panoramas, rendered depth maps, viewer terrain mesh | mesh + ods steps (a remake) |
| `rover_photogrammetry/ibr/station_mesh.py` (viewer terrain mesh) | modes 4–6 only | the full-3D model again (the heavy pass does it by code stamp) |
| ODS blending, sky, radiometry | panoramas and the textures of modes 4–6 | ods step |

## Words to avoid

- "the mesh" for the viewer terrain - say **viewer terrain mesh**; "the mesh" is `mesh.ply`.
- "surface" alone - say which mesh; reserve **surface** for the geometric idea (the rock's real surface).
- "station mesh" - the code's module and file names (`station_mesh.py`, `*_station_mesh.glb`) mean the full-3D model,
  not `mesh.ply`; the names stay (links depend on them), the prose says **full-3D model**.
- "depth maps" without a qualifier - say **MVS depth maps** or **rendered depth maps**.

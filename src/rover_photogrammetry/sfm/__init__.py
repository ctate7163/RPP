"""
rover_photogrammetry.sfm - the bridge from RPP-processed images to a COLMAP database and an
aligned reconstruction for error analysis (the ``error`` package).

Steps (notebook ``03_colmap_alignment``)::

    project  = SfmProject.create(metas, processed_dir, root)    # images, masks, cameras, rig, priors
    extract_features(project)                                    # SIFT at native resolution -> features.db
    build_database(project)                                      # -> database.db (full-resolution keypoints)
    match(project, mode="exhaustive" | "prior_pairs")            # matches + two-view geometries
    rec = reconstruct(project)                                   # CAHV-initialized, weighted BA
    report = assess_alignment(project, rec)                      # alignment health, before any analysis
    export_for_error(project, rec)                               # native-resolution text model + tables

Design (see ``docs/methods.md`` section 9):

* **One COLMAP camera per Navcam eye**, at full detector resolution (5120 x 3840), THIN_PRISM_FISHEYE from the
  promoted model (:mod:`rover_photogrammetry.calib`) at the block's median temperature and sol.  Half- and quarter-resolution
  frames are the same physical camera: their keypoints are scaled to full-resolution pixels (exact for binned,
  detector-frame-padded RPP images with a corner pixel origin), so every resolution shares one set of intrinsics.
* **Mastcam-Z**: one camera per eye, zoom, focus bin and backlash state (``ZL034_F02312``, bins of <= 30 focus
  motor counts), so focus breathing is refined as one focal length per bin, put back on the zoom's focus lines in
  the second stage (:mod:`rover_photogrammetry.sfm.zcam`).
* **One rig**: Navcam left is the reference sensor; the right camera's ``sensor_from_rig`` starts from the promoted
  rig at the block's median sol (the median left->right CAHV pose otherwise).  Because every resolution uses the
  same two cameras, the offset is the same for all stereo pairs.
* **Frames** = exposures (shared SCLK); left-only exposures are frames with one image.  Extrinsics are initialized
  from CAHV (``RPPImage.pose``).
* **Weighting**: a keypoint at downsample scale s has a full-resolution standard deviation sigma/s, which the custom
  bundle adjustment uses (COLMAP's own BA weights every residual equally, which would over-weight quarter-resolution
  frames 16x).
* **Temperature bins**: the final stage splits the Navcam cameras by camera temperature (:mod:`rover_photogrammetry.sfm.thermal`),
  each bin started from the promoted model at its temperature.
"""
# 1.1.3: the names load on first use (PEP 562): ``rover_photogrammetry.sfm.backlash``, which ``rpp cmod build`` reads, must not load
# OpenCV, pycolmap or torch with the package.
_LAZY = {
    "SfmProject": "project",
    "select_best_products": "project",
    "extract_features": "database",
    "build_database": "database",
    "prior_overlap_pairs": "pairs",
    "match": "matching",
    "reconstruct": "reconstruction",
    "bundle_adjust": "reconstruction",
    "initial_reconstruction": "reconstruction",
    "export_for_error": "export",
    "plot_camera_shifts": "export",
    "pose_residual_table": "export",
    "check_ba_environment": "gpu",
    "check_gpu_python": "gpu",
    "assess_alignment": "health",
    "health_table": "health",
    "write_health": "health",
    "focus_breathing_table": "zcam",
    "write_focus_breathing": "zcam",
}
__all__ = sorted(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib
        value = getattr(importlib.import_module(f"{__name__}.{_LAZY[name]}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY))

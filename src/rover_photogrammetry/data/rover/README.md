# perseverance_rmech.npz

A model of the Perseverance rover in the rover mechanical frame (RMECH: x forward, y right, z down,
z = 0 at the deck top; meters), loaded by `rover_photogrammetry.ibr.rover_model`.

Derived from NASA's "Mars Perseverance Rover, 3D Model" (file `25042_Perseverance.glb`),
https://science.nasa.gov/resource/mars-perseverance-rover-3d-model/ . **Credit: NASA/JPL-Caltech.**

Modified by RPP (`scripts/build_rover_model.py`): NASA's triangles as they are (197,539; not simplified since 0.97.7); placed by seven deck fiducial discs; the arm turned
to its stowed pose from the joint angles in the image labels; the rear deck block, the high-gain antenna and the UHF
antenna can adjusted to the Navcam images; the camera head kept as a part of its own (turned by the mast angles for shadows), the parts under the belly left out. NASA has not
reviewed or endorsed this version. The changes are described in `docs/rover-model.md`
(https://ctate7163.github.io/RPP/rover-model/).

# perseverance_rmech_refined.npz (1.0.9)

The same model refined on five stations' own Navcam frames (pieces moved, surfaces raised or lowered where the
hardware stands off NASA's, the stowed arm's right-hand group moved onto the stowed-arm VFs); made by
`scripts/dev/rover_model_study/build_refined.py`, taken by `rover_photogrammetry.ibr.rover_model` when its "base" key matches.
See `docs/rover-model.md`, "Refined on the stations' own frames".

# rover_vf_points.json (1.0.9)

The rigid rover points in RNAV that `rover_photogrammetry.ibr.rover_fit` checks its placement against: the surveyed deck targets,
TDF4 and the vicarious fiducials VF01-VF88 (from the deck-joint chain, tied to the survey).

# perseverance_arm_chain.npz (1.1.0)

The arm's joint chain from NASA's model (`scripts/build_arm_chain.py`): the five chain nodes' local transforms, the
transform to RMECH and points of each link in the stow pose. `rover_photogrammetry.ibr.rover_model.arm_posed` gives the arm faces
of `perseverance_rmech.npz` to their links by nearest point and turns them to the joint angles of a frame's label
(for the frame's shadows and its rover pictures). Credit: NASA/JPL-Caltech.

# perseverance_added_hardware.npz (1.1.1)

Deck cables and connectors that NASA's model lacks, as closed meshes in RMECH (`v_<key>`, `f_<key>`; "meta" lists
the items), measured from the Navcam stereo of several stations' deck pairs by
`scripts/dev/rover_model_study/added_hardware.py`; joined to the body by `rover_photogrammetry.ibr.rover_model` (`PART_ADD` kind
"mesh", `ADDED_KEYS`). Derived from NASA/JPL-Caltech images.

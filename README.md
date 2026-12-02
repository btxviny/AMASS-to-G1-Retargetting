# AMASS → Unitree G1, 29 DOF

For the detailed explanation of shape fitting, sequence IK, coordinate frames,
URDF meshes, and Open3D playback, see the [retargeting guide](docs/retargeting-guide.md).

A working kinematic implementation of the two-stage procedure described in
[BFM, section III-B](https://arxiv.org/html/2509.13780#S3.SS2), which cites
[H2O](https://github.com/LeCAR-Lab/human2humanoid).

This is an independent implementation of that procedure, extended to all 29 G1
body joints. The paper does not specify the complete retargeting loss or weights;
the defaults here are engineering choices, not a claim of exact reproduction.

## Setup

### Download the dataset and human models

Both sites require an account and acceptance of their license terms.

| Download | Select | Archive expected at the project root |
|---|---|---|
| [AMASS motion dataset](https://amass.is.tue.mpg.de/download.php) | **ACCAD → SMPL+H → G** (gendered) | `ACCAD.tar.bz2` |
| [SMPL+H human body models](https://mano.is.tue.mpg.de/download.php) | **SMPLH model version ready to load by the smplx python package**, with **16 beta shape components** | `smplx.zip` |

The body-model archive should contain `smplx/smplh/SMPLH_FEMALE.pkl` and
`smplx/smplh/SMPLH_MALE.pkl`. Place both downloaded archives in the project root
before running `scripts/prepare_assets.py` below.

### Install and prepare assets

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage Python,
dependencies, and the project-local `.venv`. Python 3.10 is pinned in
`.python-version`; project metadata supports Python 3.10–3.12.

```bash
uv sync --locked
uv run python scripts/prepare_assets.py
```

`uv sync --locked` creates/synchronizes `.venv` from `uv.lock`, including the
default development group (pytest, SMPL+H reference loader, and Pinocchio for
validation). Use `uv sync --locked --no-dev` for runtime dependencies only.
PyTorch uses the explicit CPU wheel index on Linux x86-64. No separate pip or
manual venv activation is needed. Use `uv add PACKAGE` or `uv add --dev PACKAGE`
for dependency changes, and commit both `pyproject.toml` and `uv.lock`.

The preparation script expects `ACCAD.tar.bz2` and `smplx.zip` at the project
root. It extracts the downloaded inputs and fetches the official
`unitree_ros/robots/g1_description/g1_29dof.urdf`, recording its exact commit in
`assets/g1_description/UPSTREAM.json`. Meshes are not needed for skeletal FK;
the supplied viewer renders the robot's kinematic skeleton.

```text
data/amass/ACCAD/                       252 AMASS motion sequences
data/body_models/smplh/SMPLH_FEMALE.pkl
data/body_models/smplh/SMPLH_MALE.pkl
assets/g1_description/g1_29dof.urdf
outputs/shapes/{female,male}.json       Fitted robot-specific human shapes
```

Inputs and generated assets are ignored by Git. The downloaded body models,
motions, and robot description retain their upstream license terms; the ACCAD
archive's license is preserved at `data/amass/LICENSE.txt`.

## 1. Inspect a recording

```bash
uv run python -m retargeting inspect \
  "data/amass/ACCAD/Female1Walking_c3d/B3 - walk1_poses.npz"
```

AMASS SMPL+H supplies 52 axis-angle joint rotations, translation, subject shape,
gender, frame rate, and optional soft-tissue deformation parameters. This
pipeline uses the skeletal rotations and translation, replacing the source
subject's shape with the robot-fitted shape in stage 1. DMPL surface deformation
and finger motion are not robot targets.

## 2. Fit human shape to G1

```bash
uv run python -m retargeting fit-shape --gender female --output outputs/shapes/female.json
uv run python -m retargeting fit-shape --gender male --output outputs/shapes/male.json
```

Optimizes all **16 shape coefficients** and one uniform scale to minimize
weighted distances between 13 pelvis-centered T-pose landmarks. Shape and scale
regularization discourage extreme proportions; coefficients are bounded to
[-5, 5]. Male and female fits use the same robot reference pose.

The G1 T-pose requires shoulder rolls of ±90° **and elbows of +90°**: its forearms
point forward at zero elbow angle. Reference poses and asset hashes are saved
with each shape fit. `LANDMARKS` and `ORIENTATIONS` in `retargeting/pipeline.py`
define the correspondence; approximate anatomical landmarks use robot link
origins and can be refined for a particular embodiment.

The custom human skeleton regresses joints from the shaped template and applies
the SMPL+H joint hierarchy. This avoids unnecessary mesh skinning and preserves
16 beta components, which `smplx` 0.1.28 otherwise caps to 10 for these assets.
Tests compare its skeletal output against a 16-beta `smplx.SMPLH` loader.

## 3. Retarget one sequence

```bash
uv run python -m retargeting retarget \
  "data/amass/ACCAD/Female1Walking_c3d/B3 - walk1_poses.npz" \
  --output outputs/walk.npz
```

For a quick clip, add `--duration 3`. Use `--start 2` to begin two seconds into
the recording. Output defaults to 30 FPS; joint rotations are resampled with
SLERP and translation with linear interpolation.

Stage 2 optimizes floating-base position, rotation, and all 29 joint positions:

- Weighted 3D landmark tracking.
- Reference-calibrated pelvis, torso, foot, and hand orientation tracking.
  Hand orientation provides targets for wrist DOFs; wrist position alone does not.
- A small joint-pose prior.
- Joint/root velocity and acceleration regularization, with continuous
  rotation-matrix differences for root rotation.
- Soft URDF velocity-limit penalties and hard joint-position bounds.
- A soft ground-penetration penalty on four sole corners per foot.

Default windows are 240 frames with 30-frame overlaps. Already-fitted overlap
frames are held fixed in the next window, retaining position continuity and
cross-boundary regularization. A whole-sequence fit can be requested with
`--window` greater than the number of frames. Window boundaries should still be
inspected for velocity/acceleration artifacts.

Tuning options include `--iterations`, `--lr`, `--velocity-weight`,
`--acceleration-weight`, `--orientation-weight`, and `--ground-weight`.
Global options such as `--device cuda` and `--threads 4` go **before** the
subcommand. The installed PyTorch build is CPU-only; CUDA needs a matching build.

## 4. Visualize

### Actual G1 URDF and meshes (native Open3D window)

```bash
uv run python scripts/download_meshes.py
uv run python scripts/visualize_robot.py outputs/walk.npz
```

The viewer opens a native desktop window rendering the actual URDF visual
meshes. Controls (with the window focused):

| Key | Action |
|---|---|
| Space | Play / pause |
| A / D | Previous / next frame, pausing playback |
| + / - | Faster / slower |
| I | Toggle in-place / world travel |
| T | Toggle human-target markers |
| R | Reset camera |
| H | Print controls and current frame/speed |
| Q / Esc | Close |

Drag to orbit and scroll to zoom. In-place playback is enabled initially. Use
`--world-view` to preserve horizontal travel, `--paused --frame 100` to inspect
a particular pose, or `--speed 0.5` for half speed. A desktop session with
working OpenGL is required.
On Linux with both Wayland and an XWayland display, the launcher selects
XWayland for compatibility with Open3D's GLFW/GLEW window.
Meshes are fetched at the same recorded revision as the URDF. No ROS or physics
simulator is required. Open3D and URDF-loader dependencies are included in
`pyproject.toml`, with exact resolutions in `uv.lock`.

### Skeleton comparison

```bash
uv run python scripts/visualize.py outputs/walk.npz
MPLBACKEND=Agg uv run python scripts/visualize.py outputs/walk.npz --frame 100 --save outputs/walk_frame100.png
MPLBACKEND=Agg uv run python scripts/visualize.py outputs/walk.npz --save outputs/walk.gif
```

Blue shows G1 links/landmarks; orange shows fitted human targets. The camera
follows the pelvis; use `--world-view` to see the full traveled path.

## 5. Process ACCAD

After inspecting sample outputs:

```bash
uv run python -m retargeting retarget data/amass/ACCAD \
  --output outputs/ACCAD --skip-existing
```

Directory structure is preserved. Each result gets a quality-report JSON.
Failures are recorded in `outputs/ACCAD/failures.json`; the process exits nonzero
if any sequence fails. This command can take substantial CPU time.

## Output format and coordinates

NPZ results include:

| Field | Convention |
|---|---|
| `joint_positions`, `joint_velocities` | `(T,29)`, radians and rad/s |
| `joint_names` | Explicit column order, taken from URDF document order |
| `root_translation` | `(T,3)`, meters, pelvis-link origin |
| `root_quaternion_xyzw` | `(T,4)`, active link-to-world rotation, XYZW |
| `root_linear_velocity` | World-frame m/s |
| `link_positions`, `link_names` | Robot-link world positions and their order |
| `target_landmark_positions`, `robot_landmark_positions` | Correspondence visualization |
| `source_times`, `fps` | Original sample times and output rate |
| `shape_json`, `optimizer_options_json`, `metrics_json` | Reproducibility and quality information |

The world is AMASS **Z-up**. The first pelvis XY location is translated to zero;
original heading is preserved. Native SMPL's X-left/Y-up/Z-forward axes are
mapped to robot X-forward/Y-left/Z-up **for reference-pose calibration only**;
AMASS root orientations already orient the human in its world frame. Translation
and pelvis offsets are uniformly scaled; a constant floor-height shift is
applied for the full selected sequence, preserving jumps.

Pinocchio may internally reorder joints. Always map by `joint_names` when using
these trajectories with Pinocchio, a simulator, or the Unitree SDK. The SDK's
motor order must be verified separately.

## Verified sample results

| Sample | Frames at 30 FPS | Mean landmark error | Position/speed violations |
|---|---:|---:|---:|
| Female1Walking / B3 - walk1 | 229 | 26.2 mm | 0 / 0 |
| Male1General / General A1 - Stand, first 3 s | 91 | 24.7 mm | 0 / 0 |

The stand sample also exercised two overlapping windows. Shape-fit mean
reference-pose error is 31.5 mm (female) / 30.5 mm (male).
Errors are against the **reshaped human targets**, not the original subject or
the paper's policy-tracking metrics. The walk sample has about 5.5 mm maximum
sole penetration; ground/velocity terms are soft, so inspect reported violations.

These are **kinematic references**. Contact locking, self-collision avoidance,
balance, torque feasibility, and a physics-based tracking policy are not
implemented. BFM's motion-imitation stage follows retargeting and learns dynamic
execution; the saved floating-base trajectory is a reference, not a directly
actuated quantity.

## Validation

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest -q
```

Tests check every robot link against Pinocchio with random joint values and
floating-base transforms, both human models against 16-beta SMPL+H output, and
rotation gradients at zero/nonzero angles. Disabling external pytest plugin
autoload avoids unrelated ROS plugins inherited from the shell environment.

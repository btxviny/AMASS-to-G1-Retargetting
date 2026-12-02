# How AMASS motion becomes G1 motion

## Purpose and scope

This guide explains the implementation in this repository: its human body
model, two-stage fitting procedure, inverse kinematics (IK), robot description,
meshes, and Open3D playback.

The result is a **kinematic reference trajectory** for the Unitree G1 with all
29 body joints active. It contains robot joint angles and a floating-base pose
for each frame. It does not contain a balance controller or motor commands.

The high-level procedure follows the two-stage retargeting description in
[Behavior Foundation Model for Humanoid Robots, section III-B][bfm], which cites
[H2O][h2o]. The landmark selection, loss terms, numerical weights, windowing,
and implementation here are project-specific choices. They are not a claim of
reproducing the authors' exact retargeting implementation.

## 1. The pipeline at a glance

```text
AMASS .npz                   Licensed SMPL+H model
rotations + translation      template + shape directions + joint hierarchy
          \                         /
           └──── human skeleton ───┘
                       │
      Stage 1: match human proportions to G1 in a reference pose
                       │
             fitted human shape + uniform scale
                       │
      reconstruct each recording with those fitted proportions
                       │
       human landmark positions and orientation targets
                       │
                       ├──────── G1 URDF: joint axes, offsets, limits
                       │
      Stage 2: optimize robot poses over a sequence/window
                       │
          G1 joint angles + root position/orientation
                       │
                       ├──────── G1 visual meshes (.STL)
                       │
                 Open3D playback
```

There are two different fitting problems:

1. **Shape fitting:** change the human model's proportions to better match the
   fixed robot geometry. Run once per body-model variant and robot configuration.
2. **Motion fitting / IK:** change the robot's pose at every frame to follow the
   reshaped human motion. Run for each recording.

## 2. What the inputs contain

### 2.1 AMASS recordings

The downloaded ACCAD collection contains 252 recordings represented as AMASS
SMPL+H sequences. Typical fields are:

| Field | Typical shape | Meaning |
|---|---|---|
| `poses` | `(T, 156)` | 52 joint rotations × 3 axis-angle components |
| `trans` | `(T, 3)` | Model translation in meters |
| `betas` | `(16,)` | Original subject's body-shape coefficients |
| `gender` | Scalar string | Body-model variant used for the recording |
| `mocap_framerate` | Scalar | Original samples per second |
| `dmpls` | `(T, 8)` in these samples | Soft-tissue deformation coefficients |

An axis-angle vector gives an axis through its direction and an angle in
radians through its length. Most joint rotations are local to the parent joint;
the first rotation is the global root orientation.

These are human-model parameters, not robot joint angles. The loader expects
exactly the SMPL+H `(T,156)` pose format; SMPL-X files need a separate adapter.

This implementation uses the recording's rotations and translation, but
**replaces its original `betas` with the robot-fitted shape**. DMPLs are not
needed because the fitting targets are skeletal joints, not skin deformation.

### 2.2 The SMPL+H body-model files

The licensed male/female `.pkl` files provide the geometry that makes the motion
parameters meaningful. Important arrays include:

- `v_template`: reference mesh vertex positions.
- `shapedirs`: how vertices change for each shape coefficient.
- `J_regressor`: weights that calculate skeletal joint centers from vertices.
- `kintree_table`: the parent-child hierarchy of the 52 joints.
- Skinning and pose-deformation data, which would be needed to render the full
  deforming human surface but are not used in this skeletal pipeline.

The files in this project contain **16 shape directions**. `HumanSkeleton`
retains all 16. The reference `smplx` 0.1.28 loader otherwise caps this model's
short shape space to 10 by default; the tests use an explicit 16-beta subclass
when comparing outputs.

There is no training of a new SMPL model. We optimize a small coefficient vector
inside an already learned body model.

SMPL+H includes articulated fingers, but the G1 configuration here has 29 body
DOFs and no actuated finger targets. Human wrist orientation is used for the
robot wrists; finger rotations are not mapped to motors. Plain SMPL also has
wrist rotations, so articulated finger modeling is not itself required for
robot wrist control.

### 2.3 The G1 robot description

The official [Unitree URDF][unitree] specifies:

- Links and their parent-child relationships.
- Joint origin translations and rotations.
- Joint rotation axes.
- Lower/upper joint positions and velocity limits.
- Visual and collision geometry references.
- Inertial properties and effort limits.

The 29 actuated DOFs comprise:

| Part | DOF |
|---|---:|
| Left leg / right leg | 6 + 6 |
| Waist | 3 |
| Left arm including wrist / right arm including wrist | 7 + 7 |
| **Total** | **29** |

The floating base contributes another six configuration freedoms: three for
translation and three for orientation. They are not additional actuated motors.
The optimizer supplies this base transform separately from the URDF joint tree.

The kinematic parser uses the link/joint geometry and position/velocity limits.
It does **not** use link mass, inertia, effort limits, or collision meshes in
the fitting objective. The current parser expects a 29-DOF bounded-revolute
robot tree; it is not a general loader for arbitrary robots.

## 3. Forward kinematics: the common building block

**Forward kinematics (FK)** answers:

> Given a robot's root pose and joint angles, where are its links?

For a robot child link, the transform chain is:

```text
world_from_child = world_from_parent
                 × parent_from_joint_origin
                 × joint_axis_rotation(q)
```

The URDF's origin rotation must be applied before the actuated rotation. Joint
axes are interpreted in the joint frame. Fixed joints contribute their origin
transform but have no optimized angle.

`RobotSkeleton.forward()` computes all positions and orientations in PyTorch.
That makes its results differentiable with respect to the root pose and joint
angles, which is essential for the optimizer.

### Human FK and shape-dependent joints

Using column-vector notation, the shaped reference surface is:

$$
V(\beta) = V_0 + \sum_i \beta_i S_i.
$$

The reference joint centers are:

$$
J(\beta) = \mathcal{J}V(\beta),
$$

where $\mathcal{J}$ is the joint regressor. Because this expression is linear in
shape, the code precomputes the joint-level shape directions and avoids
reconstructing all 6,890 vertices on every optimization iteration.

The human skeleton is then posed recursively. For child $j$ and parent $a$:

$$
p_j = p_a + R_a(J_j-J_a), \qquad R_j = R_a R_j^{local}.
$$

`HumanSkeleton.forward()` returns pelvis-centered positions and globally
oriented joint frames. It does not render or skin a human mesh.

### Why Pinocchio is present

Pinocchio is an **independent FK validation reference** in this project. The
tests compare every link against it under random joint configurations and
floating-base transforms. Pinocchio is not the IK solver used by the fitting
pipeline; PyTorch provides the differentiable FK and gradients.

## 4. Stage 1: fit human proportions to G1

### 4.1 Why a shape fit is necessary

Humans and G1 have different torso lengths, shoulder widths, hip geometry, and
limb proportions. Copying joint angles does not preserve landmark positions.
Matching the original human's absolute positions may also ask the robot to
reach points outside its workspace.

We adapt the human target before solving the robot motion. The G1 geometry
stays fixed.

### 4.2 Reference poses

The human reference is the SMPL+H zero-rotation pose. The G1 reference uses:

- Left shoulder roll: +90°.
- Right shoulder roll: −90°.
- Both elbows: +90°.
- All other joint angles: zero.

The elbow setting matters: G1's forearms point forward at elbow zero; +90°
approximately aligns them with the raised upper arms for this reference pose.
Robot and human landmarks are compared relative to their pelvis origins.

### 4.3 Coordinate alignment

Native SMPL reference axes are X-left, Y-up, Z-forward. The robot's reference
axes are X-forward, Y-left, Z-up. The calibration rotation is:

$$
C = \begin{bmatrix}0&0&1\\1&0&0\\0&1&0\end{bmatrix}.
$$

Thus a native human reference point $p$ becomes $Cp$ in the robot reference
convention. This is a **reference-pose calibration**, not an instruction to
rotate the entire AMASS recording again: AMASS global root rotations already
place the human in its Z-up world.

### 4.4 Landmark correspondences

The same 13 positional correspondences are used in both fitting stages:

| Human landmark | SMPL+H index | Robot link origin | Weight |
|---|---:|---|---:|
| Pelvis | 0 | `pelvis` | 2 |
| Left / right hip | 1 / 2 | `left/right_hip_pitch_link` | 1 |
| Left / right knee | 4 / 5 | `left/right_knee_link` | 1.5 |
| Left / right ankle | 7 / 8 | `left/right_ankle_roll_link` | 3 |
| Left / right shoulder | 16 / 17 | `left/right_shoulder_roll_link` | 1 |
| Left / right elbow | 18 / 19 | `left/right_elbow_link` | 1.5 |
| Left / right wrist | 20 / 21 | `left/right_wrist_yaw_link` | 2 |

The left/right notation abbreviates two separate robot link names.
These correspondences are approximate: robot multi-axis joints have spatially
separated axes, while human anatomical joint centers are modeled differently.
In particular, a link origin is not necessarily the best anatomical landmark.
The current implementation uses those origins without additional landmark
offsets. The pelvis term contributes zero in pelvis-centered stage 1 but anchors
global translation in stage 2.

### 4.5 Shape objective and solver

Optimize 16 coefficients $\beta$ and a positive scale $s=\exp(\ell)$:

$$
L_{shape} = \frac{1}{K}\sum_k w_k
\left\|s C p_k^{human}(\beta)-p_k^{G1}(q^{ref})\right\|_2^2
+10^{-4}\operatorname{mean}(\beta^2)+10^{-3}\ell^2.
$$

Adam runs for 600 iterations by default with learning rate 0.03. Coefficients
are clamped to [−5, 5]; scale is bounded to [0.3, 1.5]. An ankle-distance ratio
initializes scale.

Separate `female.json` and `male.json` fits are saved under `outputs/shapes/`.
Each includes the fitted coefficients, scale, reference robot angles, residual
errors, and SHA-256 hashes of the URDF and body-model file. Motion fitting rejects
a shape file if those asset hashes or its body-model variant do not match.

## 5. Turn a recording into targets

Before robot IK, `load_motion()` and `make_targets()` perform these steps:

1. **Select the time interval.** `--start` and `--duration` choose the clip.
2. **Resample.** Rotations are interpolated per joint with SLERP; translation is
   linearly interpolated. The default output rate is 30 FPS.
3. **Reconstruct the reshaped human.** Apply the original motion rotations to
   the fitted body proportions from stage 1.
4. **Build global positions.** Uniformly scale both the articulated skeleton and
   root translation. The shaped reference pelvis offset is included, matching
   the body model's translation convention.
5. **Center the path horizontally.** Subtract the first pelvis XY location.
   Preserve the recording's heading and horizontal trajectory thereafter.
6. **Estimate a floor offset.** Across the selected clip, find the lowest human
   ankle and shift the entire sequence vertically so this ankle is at 0.035 m.
   This is a constant sequence-wide shift, not per-frame grounding or contact
   detection. It preserves vertical motion, but a clip without floor contact
   can produce a poor floor estimate.
7. **Build calibrated orientation targets.** Use a fixed reference-pose offset
   to convert human joint-frame orientations into corresponding robot-link
   orientations.

For orientation correspondence $k$, the calibration is:

$$
A_k=(R_{h,k}^{ref})^T C^T R_{r,k}^{ref},\qquad
\widehat R_{r,t,k}=R_{h,t,k}A_k.
$$

Orientation targets are assigned to the pelvis, torso, both feet, and both hands.
The human feet use indices 10/11, while ankle **position** targets use indices
7/8. Hand targets use wrist frames 20/21.

## 6. Stage 2: whole-body sequence IK

### 6.1 What “IK” means here

**Inverse kinematics** reverses FK:

> Given desired link positions and orientations, what root pose and joint angles
> put the robot close to them?

This project solves numerical, optimization-based whole-body IK. It jointly
fits multiple frames so temporal penalties can connect them. It does not use a
closed-form arm solver, a trained IK network, or a separately implemented
Jacobian pseudoinverse solver.

For each frame $t$, the variables are:

- $q_t\in\mathbb{R}^{29}$: robot joint positions in radians.
- $x_t\in\mathbb{R}^{3}$: pelvis translation in meters.
- $r_t\in\mathbb{R}^{3}$: an axis-angle parameter for the pelvis rotation.

That is 35 scalar parameters per frame. The first window starts with zero joint
angles, root translations from the targets, and calibrated human root rotations.
The shape-fit T-pose is used for calibration, not as the motion optimizer's
initial joint configuration.

### 6.2 Iteration loop

```text
initialize q[t], root_position[t], root_rotation_vector[t]

repeat for the configured number of iterations:
    convert root rotation vectors to rotation matrices
    evaluate robot FK for every frame in the window
    measure landmark, orientation, smoothness, and ground errors
    backpropagate the total loss through FK
    update variables using Adam
    clamp joint positions to URDF limits
    restore any frozen overlap frames

return the lowest-loss evaluated state
```

Autograd computes derivatives such as “how does rotating this shoulder change
the wrist error?” through the transform chain. A stable Rodrigues formula with
`torch.sinc` keeps the rotation calculation differentiable at zero rotation.
The optimizer does not explicitly construct a full stacked Jacobian matrix.

The problem is nonlinear and can have multiple local minima. Smoothness and a
small pose prior help choose among alternative poses, but do not guarantee a
globally optimal or dynamically executable solution.

### 6.3 Position and orientation tracking

The positional term is:

$$
L_{pos}=\frac{1}{TK}\sum_{t,k}w_k
\left\|p^{G1}_{t,k}(q_t,x_t,r_t)-\widehat p_{t,k}\right\|_2^2.
$$

Weights multiply each squared distance and the result is averaged over frames
and landmarks; the implementation does not divide by the sum of weights.

The orientation term uses a squared matrix difference:

$$
L_{ori}=\operatorname{mean}_{t,k}
\left\|R^{G1}_{t,k}-\widehat R_{t,k}\right\|_F^2.
$$

This is a chordal rotation loss, not an angle-axis/geodesic loss. The reported
orientation error is nevertheless calculated as the angle of the relative
rotation and is given in radians.

Wrist position alone leaves wrist rotations poorly constrained. Hand-frame
orientation targets guide the wrist motors, while arm position targets also
constrain shoulder and elbow configurations. Orientation matching still allows
residual error when robot joint limits or anatomy prevent an exact match.

### 6.4 Temporal regularization

At output rate $f$, joint velocity is approximated by:

$$
v_t=f(q_{t+1}-q_t).
$$

Joint acceleration uses the difference of those velocities times $f$ again.
Root translation uses the same finite-difference construction. Root rotation
regularization uses differences of **rotation matrices**, avoiding artificial
jumps when axis-angle vectors change representation near a branch cut.

These rotation-matrix derivatives are smoothness surrogates, not physical
angular velocity or angular acceleration vectors.

### 6.5 Limits and ground penalty

**Joint positions:** after each Adam step, joint angles are projected into their
URDF lower/upper limits. This is a hard bound on the optimized angles.

**Joint speeds:** squared excess over the URDF speed limit is penalized. This
is a soft penalty, so violations can remain and are reported.

**Feet:** four approximate sole corners are attached to each ankle-roll link,
at local Z = −0.035 m. The penalty is the mean squared negative world height of
these points. It encourages the soles to stay above the plane Z = 0.

The sole points are hand-specified proxies. They are not extracted from the
STL meshes or evaluated against full collision geometry. There is no foot-contact
classification, planted-foot locking, or tangential sliding loss.

### 6.6 Default weights

The implemented total objective is:

| Component | Multiplier |
|---|---:|
| Weighted landmark squared distances | 1 |
| Orientation matrix squared distances | 0.01 |
| Mean squared joint angles | 0.0001 |
| Joint + root translation + rotation-matrix velocity penalties | 0.00001 |
| Corresponding acceleration penalties | 0.00000001 |
| Mean squared joint-speed limit excess | 0.01 |
| Mean squared sole penetration | 2 |

Velocity and acceleration components are each averaged separately before being
summed. These terms mix different units and are tuned numerical regularizers;
their multipliers are not physical constants.

The default motion solve runs Adam for 500 iterations with learning rate 0.035.
`--orientation-weight`, `--velocity-weight`, `--acceleration-weight`,
`--ground-weight`, `--lr`, and `--iterations` expose the main tuning controls.

### 6.7 Windowing long recordings

The default window has 240 frames and a 30-frame overlap. At 30 FPS this means
8-second fitting windows sharing 1 second.

After the first window, the next window copies and freezes the existing overlap
poses. Its new joint-angle frames are initialized from the last overlap pose;
new root variables start from their human targets. The overlap supplies context
for finite-difference losses at the transition.

This is a sequential approximation to a whole-recording optimization. It does
not blend two independently optimized trajectories or revise earlier windows.
Position continuity is retained, but velocity and acceleration at transitions
still need inspection. Increase `--window` beyond the clip length for a single
joint solve across the selected clip.

## 7. Meshes, URDF, and visualization

### 7.1 Skeleton geometry versus visual geometry

These are separate layers:

| Layer | What it describes | Used by |
|---|---|---|
| URDF joint tree | Link relationships, offsets, axes, limits | FK and IK |
| Visual geometry | Triangles describing the visible robot surfaces | Open3D rendering |
| Collision geometry | Simplified or detailed contact shapes | Defined in URDF; not evaluated by this optimizer |
| Inertial data | Mass and inertia | Defined in URDF; not evaluated by this optimizer |

The retargeting optimizer can run with only the URDF and no STL files. The
mesh-based viewer needs the referenced visual geometry to draw the actual robot.
Changing only a mesh's appearance would not change the IK joint geometry.

### 7.2 Where meshes come from

`scripts/prepare_assets.py` downloads the G1 URDF from Unitree and records its
repository commit in `assets/g1_description/UPSTREAM.json`.
`scripts/download_meshes.py` reads the URDF mesh references and downloads them
from that same commit. The current model references 36 distinct STL files.
The mesh count exceeds the DOF count because fixed, decorative, and structural
links also have visible geometry.

STL files contain triangle surfaces, not a robot articulation or meaningful
joint hierarchy. The URDF supplies how those pieces move together. Material
colors come through the URDF/mesh-loader representation; a surface need not
carry its own texture to be rendered.

### 7.3 How Open3D animates the robot

`scripts/visualize_robot.py` uses:

- **yourdfpy/trimesh:** load URDF visual geometry and evaluate its scene graph.
- **Open3D:** display and update triangle meshes in a native desktop window.

At each displayed frame:

1. Read the stored joint names and reorder angles to the URDF loader's order.
2. Update the loader's FK with those angles.
3. Construct the world-from-pelvis transform from the saved root pose.
4. Obtain each visual mesh's base-relative scene-graph transform, including
   joint transforms and the mesh's visual origin.
5. Multiply those transforms and apply the result to the original mesh vertices.
6. Rotate the saved local vertex normals and refresh the Open3D geometry.

For a local mesh vertex $v$:

$$
v^{world}=T^{world}_{pelvis}\,T^{pelvis}_{visual}(q)\,v^{local}.
$$

Original local vertices are retained, so transforms do not accumulate on already
transformed geometry and introduce drift.

The viewer performs FK playback only. **It does not rerun IK or simulate
physics.** The floor grid is a visual reference, not a collision plane.

By default, in-place playback removes the current pelvis XY translation from
both the robot and displayed human targets. This changes only the display, not
the saved trajectory. Press **I** or use `--world-view` to show the actual path.
**T** toggles the reshaped human landmark targets, not a full human surface mesh.

On Linux, when both Wayland and an XWayland display are present, the launcher
selects XWayland before importing Open3D to avoid the observed GLFW/GLEW
initialization failure.

## 8. Saved results and how to interpret them

Each input recording produces one retargeted `.npz` plus a quality-report
`.json`. Directory processing preserves the recording's relative path.

| Output | Meaning |
|---|---|
| `joint_positions` | `(T,29)`, radians |
| `joint_velocities` | `(T,29)`, rad/s, calculated with `numpy.gradient` |
| `joint_names` | Explicit column order; never assume SDK motor order |
| `root_translation` | `(T,3)`, world pelvis-link position in meters |
| `root_quaternion_xyzw` | `(T,4)`, active pelvis-to-world rotation, XYZW order |
| `root_linear_velocity` | World-frame m/s |
| `link_positions`, `link_names` | Robot FK positions and associated names |
| `target_landmark_positions` | Reshaped human targets in world coordinates |
| `robot_landmark_positions` | Corresponding fitted robot points |
| `source_times`, `fps` | Original selected timestamps and output rate |
| `shape_json`, `optimizer_options_json` | Fitted shape, hashes, solver settings |
| `metrics_json`, `source_file` | Quality summary and original recording path |

Consecutive saved quaternions have their signs adjusted consistently. The
quaternions $q$ and $-q$ encode the same rotation, but arbitrary sign changes can
make interpolation or plotting confusing.

### Quality report

- `mpjpe_m`: unweighted mean Euclidean landmark error over all frames and the
  13 selected landmarks. It is not the weighted squared optimization objective.
- `per_landmark_error_m`: reveals which body regions fit poorly.
- `orientation_error_rad`: mean relative-rotation angle for each orientation
  target, rather than the matrix distance used during optimization.
- Position and velocity violation counts: count individual frame/joint entries
  or adjacent-frame/joint intervals, not failed recordings.
- `minimum_sole_height_m`: a negative value means one of the proxy sole corners
  goes below Z = 0.
- `window_losses`: best total objective for each fitting window.

Speed-limit reporting uses adjacent-frame finite differences; exported
`joint_velocities` uses `numpy.gradient`. These estimates need not agree exactly,
especially at sharp transitions and sequence endpoints.

### Initial validation examples

| Motion | Frames at 30 FPS | Mean landmark error | Position / speed violations |
|---|---:|---:|---:|
| Female1Walking / B3 - walk1 | 229 | 26.2 mm | 0 / 0 |
| Male1General / General A1 - Stand, first 3 s | 91 | 24.7 mm | 0 / 0 |

The walking sample's minimum proxy-sole height was approximately −5.5 mm.
These are sample measurements, not guarantees for all ACCAD recordings.
Errors are measured against the **robot-reshaped human targets**, not the
original human subject, and are not directly comparable to BFM policy-tracking
evaluation metrics.

## 9. Practical workflow

Run commands from the repository root. uv manages the local environment and
locked dependencies:

```bash
uv sync --locked

# Extract the user-downloaded archives and fetch the URDF.
uv run python scripts/prepare_assets.py
uv run python scripts/download_meshes.py

# Fit reusable human shapes for the robot.
uv run python -m retargeting fit-shape --gender female --output outputs/shapes/female.json
uv run python -m retargeting fit-shape --gender male --output outputs/shapes/male.json

# Retarget one recording.
uv run python -m retargeting retarget \
  "data/amass/ACCAD/Female1Walking_c3d/B3 - walk1_poses.npz" \
  --output outputs/walk.npz

# Play the robot meshes in Open3D.
uv run python scripts/visualize_robot.py outputs/walk.npz

# Process the extracted ACCAD collection.
uv run python -m retargeting retarget data/amass/ACCAD \
  --output outputs/ACCAD --skip-existing
```

The preparation script fetches the then-current upstream URDF and records its
revision. Re-running it can change that asset; refit shapes after a URDF change.
The mesh downloader uses the recorded revision.

Paths containing spaces must be quoted:

```bash
uv run python scripts/visualize_robot.py \
  "outputs/ACCAD/Female1General_c3d/A3 - Swing t2_poses.npz"
```

Global retargeting options go before the subcommand:

```bash
uv run python -m retargeting --threads 4 retarget \
  "data/amass/ACCAD/Female1Walking_c3d/B3 - walk1_poses.npz" \
  --duration 3 --iterations 500 --ground-weight 5 \
  --output outputs/walk_clip.npz
```

Increasing a weight is a tradeoff: stronger ground penalties can move feet away
from human targets; stronger smoothing can lose fast motion details. Inspect
both the animation and JSON metrics when tuning.

## 10. Verification and current limits

### What is checked

`tests/test_kinematics.py` verifies:

1. Every robot link matches Pinocchio FK under random bounded joint values and
   floating-base transforms.
2. Both male/female human skeletons match the 16-beta SMPL+H skeletal output.
3. The rotation conversion has correct numerical gradients at zero and nonzero
   rotations.

The Open3D mesh transform path was also checked against the saved trajectory,
and native-window playback was smoke-tested.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest -q
```

External pytest plugin autoload is disabled to avoid unrelated ROS plugins from
the host shell. Pinocchio, the SMPL+H reference loader, and pytest are in uv's
default development group; the runtime pipeline uses its own skeletal FK.

### What kinematic fitting does not establish

The current loss does not enforce:

- Self-collision or full robot/environment collision avoidance.
- Planted-foot contact, friction, or no-slip constraints.
- Dynamic balance or center-of-mass/support-polygon conditions.
- Torque/effort limits or actuator tracking bandwidth.
- A hard bound on acceleration or joint speed.

Consequently, a motion can look plausible and have small landmark errors while
still being impossible for the physical robot to execute. The torso may also
rotate or wrists may reach limits to compensate for imperfect correspondence.

In the paper's broader workflow, retargeting provides reference motions to a
physics-based motion-imitation policy. That subsequent controller learns
dynamic execution and supplies actions. This repository currently implements
the reference-generation stage and visualization.

## 11. Where to look in the code

| File / symbol | Responsibility |
|---|---|
| `retargeting/kinematics.py::HumanSkeleton` | Load shape-dependent human joints and compute skeletal FK |
| `retargeting/kinematics.py::RobotSkeleton` | Parse URDF kinematics/limits and provide differentiable FK |
| `retargeting/kinematics.py::rotation_matrix` | Stable axis-angle to matrix conversion |
| `retargeting/pipeline.py::LANDMARKS` / `ORIENTATIONS` | Human/robot correspondences |
| `retargeting/pipeline.py::fit_shape` | Stage 1 shape/scale optimization |
| `retargeting/pipeline.py::load_motion` | Clip selection and resampling |
| `retargeting/pipeline.py::make_targets` | Human reconstruction, frame calibration, and floor shift |
| `retargeting/pipeline.py::optimize_sequence` | Stage 2 IK objective and Adam iterations |
| `retargeting/pipeline.py::retarget` | Window scheduling, outputs, and quality metrics |
| `retargeting/__main__.py` | CLI, batch processing, and file persistence |
| `scripts/prepare_assets.py` | Archive extraction and URDF provenance |
| `scripts/download_meshes.py` | Download mesh references from the recorded revision |
| `scripts/visualize_robot.py::RobotMeshes` | Transform and render actual robot visual meshes |
| `scripts/visualize.py` | Skeleton/landmark comparison and GIF export |
| `tests/test_kinematics.py` | Independent FK and gradient validation |

## References

- [Behavior Foundation Model for Humanoid Robots][bfm], section III-B.
- [H2O / OmniH2O implementation and retargeting documentation][h2o].
- [AMASS dataset][amass].
- [SMPL+H / MANO body-model downloads][mano].
- [Official Unitree G1 robot descriptions][unitree].
- [Open3D documentation][open3d].

[bfm]: https://arxiv.org/html/2509.13780#S3.SS2
[h2o]: https://github.com/LeCAR-Lab/human2humanoid#motion-retargeting
[amass]: https://amass.is.tue.mpg.de/
[mano]: https://mano.is.tue.mpg.de/
[unitree]: https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description
[open3d]: https://www.open3d.org/docs/release/

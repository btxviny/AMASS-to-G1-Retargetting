"""Two-stage fitting inspired by BFM section III-B / H2O; tunable defaults."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from .kinematics import HumanSkeleton, RobotSkeleton, SMPL_TO_ROBOT, rotation_matrix, tensor


# Corresponding joint centers. Multi-axis robot joints are offset from each
# other; these are approximations that should be inspected on the target robot.
LANDMARKS = [
    ('pelvis', 0, 'pelvis', 2.),
    ('left_hip', 1, 'left_hip_pitch_link', 1.),
    ('right_hip', 2, 'right_hip_pitch_link', 1.),
    ('left_knee', 4, 'left_knee_link', 1.5),
    ('right_knee', 5, 'right_knee_link', 1.5),
    ('left_ankle', 7, 'left_ankle_roll_link', 3.),
    ('right_ankle', 8, 'right_ankle_roll_link', 3.),
    ('left_shoulder', 16, 'left_shoulder_roll_link', 1.),
    ('right_shoulder', 17, 'right_shoulder_roll_link', 1.),
    ('left_elbow', 18, 'left_elbow_link', 1.5),
    ('right_elbow', 19, 'right_elbow_link', 1.5),
    ('left_wrist', 20, 'left_wrist_yaw_link', 2.),
    ('right_wrist', 21, 'right_wrist_yaw_link', 2.),
]
ORIENTATIONS = [(0, 'pelvis'), (9, 'torso_link'), (10, 'left_ankle_roll_link'),
                (11, 'right_ankle_roll_link'), (20, 'left_wrist_yaw_link'),
                (21, 'right_wrist_yaw_link')]
SOLE_POINTS = [[-.05, .025, -.035], [-.05, -.025, -.035],
               [.12, .03, -.035], [.12, -.03, -.035]]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapping(robot):
    return ([m[1] for m in LANDMARKS], robot.indices([m[2] for m in LANDMARKS]),
            tensor([m[3] for m in LANDMARKS], robot.device, robot.dtype))


def fit_shape(human, robot, iterations=600, lr=.03):
    hi, ri, weights = mapping(robot)
    zero_pose = torch.zeros(1, 156, device=human.device)
    reference_q = robot.reference()
    with torch.no_grad():
        robot_pos, _ = robot.forward(reference_q[None])
        human_pos, _ = human.forward(zero_pose, torch.zeros(human.num_betas, device=human.device))
        initial_scale = float(torch.linalg.norm(robot_pos[0, ri[5]]) / torch.linalg.norm(human_pos[0, hi[5]]))
    betas = torch.nn.Parameter(torch.zeros(human.num_betas, device=human.device))
    log_scale = torch.nn.Parameter(tensor(np.log(initial_scale), human.device))
    optimizer = torch.optim.Adam([betas, log_scale], lr=lr)
    c = tensor(SMPL_TO_ROBOT, human.device)
    history = []
    for step in range(iterations):
        optimizer.zero_grad()
        hp, _ = human.forward(zero_pose, betas)
        difference = log_scale.exp() * (hp[:, hi] @ c.T) - robot_pos[:, ri]
        loss = (difference.square().sum(-1) * weights).mean() + 1e-4 * betas.square().mean() + 1e-3 * log_scale.square()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite shape objective')
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            betas.clamp_(-5, 5)
            log_scale.clamp_(np.log(.3), np.log(1.5))
        if step % 100 == 0 or step == iterations - 1:
            print(f'shape {step:4d}: loss={float(loss.detach()):.6f}')
        history.append(float(loss.detach()))
    with torch.no_grad():
        hp, _ = human.forward(zero_pose, betas)
        error = torch.linalg.norm(log_scale.exp() * (hp[:, hi] @ c.T) - robot_pos[:, ri], dim=-1)
    return {'gender': human.path.stem.split('_')[-1].lower(), 'betas': betas.detach().cpu().tolist(),
            'scale': float(log_scale.exp().detach()), 'reference_joint_positions': reference_q.cpu().tolist(),
            'urdf_sha256': fingerprint(robot.path), 'model_sha256': fingerprint(human.path),
            'landmarks': [list(m) for m in LANDMARKS], 'rest_mpjpe_m': float(error.mean()),
            'rest_errors_m': error[0].cpu().tolist(), 'loss_initial': history[0], 'loss_final': history[-1]}


def load_motion(path, fps=30., start=0., duration=None):
    with np.load(path, allow_pickle=False) as data:
        poses = np.asarray(data['poses'], dtype=np.float64)
        trans = np.asarray(data['trans'], dtype=np.float64)
        gender = data['gender'].item()
        gender = gender.decode() if isinstance(gender, bytes) else str(gender)
        source_fps = float(data['mocap_framerate'])
    if poses.ndim != 2 or poses.shape[1] != 156:
        raise ValueError(f'Expected SMPL+H poses (T,156); got {poses.shape}')
    if trans.shape != (len(poses), 3) or len(poses) < 2 or not np.isfinite(poses).all() or not np.isfinite(trans).all():
        raise ValueError('Invalid motion arrays')
    if source_fps <= 0 or fps <= 0 or start < 0 or (duration is not None and duration <= 0):
        raise ValueError('FPS/duration must be positive and start nonnegative')
    end = (len(poses) - 1) / source_fps
    if start >= end:
        raise ValueError('Start lies beyond the motion')
    if duration is not None:
        end = min(end, start + duration)
    times = start + np.arange(int(np.floor((end - start) * fps + 1e-8)) + 1) / fps
    if len(times) < 2:
        raise ValueError('Select at least two output frames')
    source_times = np.arange(len(poses)) / source_fps
    output = np.empty((len(times), 52, 3))
    for joint in range(52):
        output[:, joint] = Slerp(source_times, Rotation.from_rotvec(poses.reshape(-1, 52, 3)[:, joint]))(times).as_rotvec()
    translation = np.stack([np.interp(times, source_times, trans[:, axis]) for axis in range(3)], -1)
    return {'poses': output.reshape(-1, 156), 'trans': translation, 'gender': gender.lower(),
            'fps': fps, 'source_fps': source_fps, 'times': times}


def make_targets(motion, shape, human, robot):
    if shape['urdf_sha256'] != fingerprint(robot.path) or shape['model_sha256'] != fingerprint(human.path):
        raise ValueError('Shape file was fitted to different robot/body model assets; refit it')
    if shape['gender'] != motion['gender']:
        raise ValueError('Motion gender and fitted model do not match')
    betas = tensor(shape['betas'], human.device)
    poses = tensor(motion['poses'], human.device)
    scale = shape['scale']
    with torch.no_grad():
        hp, hr = human.forward(poses, betas)
        root = scale * (tensor(motion['trans'], human.device) + human.shaped_joints(betas)[0])
        root[:, :2] -= root[0, :2].clone()
        hp = scale * hp + root[:, None]
        # A single sequence-wide floor shift preserves jumps and root motion.
        floor = hp[:, [7, 8], 2].amin() - .035
        hp[:, :, 2] -= floor
        root[:, 2] -= floor
        c = tensor(SMPL_TO_ROBOT, human.device)
        _, reference_hr = human.forward(torch.zeros(1, 156, device=human.device), betas)
        _, reference_rr = robot.forward(tensor(shape['reference_joint_positions'], human.device)[None])
        orientation_targets = []
        for human_joint, link in ORIENTATIONS:
            # Fixed calibration from native human T-pose axes to robot T-pose axes.
            offset = reference_hr[0, human_joint].T @ c.T @ reference_rr[0, robot.link_names.index(link)]
            orientation_targets.append(hr[:, human_joint] @ offset)
        root_rotation = hr[:, 0] @ c.T
    return hp, torch.stack(orientation_targets, 1), root, root_rotation


def soles(position, rotation, robot):
    indices = robot.indices(['left_ankle_roll_link', 'right_ankle_roll_link'])
    corners = tensor(SOLE_POINTS, robot.device, robot.dtype)
    return position[:, indices, None] + torch.einsum('tfij,kj->tfki', rotation[:, indices], corners)


def optimize_sequence(hp, orientation_targets, initial_root, initial_rotation, robot, fps,
                      iterations=500, lr=.035, velocity_weight=1e-5,
                      acceleration_weight=1e-8, orientation_weight=.01,
                      ground_weight=2., fixed_prefix=None):
    hi, ri, weights = mapping(robot)
    oi = robot.indices([link for _, link in ORIENTATIONS])
    n = len(hp)
    q0 = torch.zeros(n, 29, device=robot.device)
    r0 = tensor(Rotation.from_matrix(initial_rotation.cpu().numpy().astype(np.float64)).as_rotvec(), robot.device)
    p0 = initial_root.clone()
    prefix = 0
    if fixed_prefix is not None:
        prefix = len(fixed_prefix[0])
        q0[:prefix], p0[:prefix], r0[:prefix] = fixed_prefix
        q0[prefix:] = q0[prefix - 1]
    q = torch.nn.Parameter(q0.clone())
    p = torch.nn.Parameter(p0.clone())
    r = torch.nn.Parameter(r0.clone())
    optimizer = torch.optim.Adam([q, p, r], lr=lr)
    best_loss, best = float('inf'), None

    def evaluate():
        rotations = rotation_matrix(r)
        rp, rr = robot.forward(q, p, rotations)
        position_loss = ((rp[:, ri] - hp[:, hi]).square().sum(-1) * weights).mean()
        orientation_loss = (rr[:, oi] - orientation_targets).square().sum((-1, -2)).mean()
        loss = position_loss + orientation_weight * orientation_loss + 1e-4 * q.square().mean()
        velocity = (q[1:] - q[:-1]) * fps
        root_velocity = (p[1:] - p[:-1]) * fps
        # Rotation-matrix differences are continuous across the axis-angle branch cut.
        angular_step = (rotations[1:] - rotations[:-1]) * fps
        loss = loss + velocity_weight * (velocity.square().mean() + root_velocity.square().mean() + angular_step.square().mean())
        loss = loss + .01 * torch.relu(velocity.abs() - robot.velocity).square().mean()
        if n > 2:
            acceleration = (velocity[1:] - velocity[:-1]) * fps
            root_acceleration = (root_velocity[1:] - root_velocity[:-1]) * fps
            angular_acceleration = (angular_step[1:] - angular_step[:-1]) * fps
            loss = loss + acceleration_weight * (acceleration.square().mean() + root_acceleration.square().mean() + angular_acceleration.square().mean())
        loss = loss + ground_weight * torch.relu(-soles(rp, rr, robot)[..., 2]).square().mean()
        return loss, rp, rr

    for step in range(iterations):
        optimizer.zero_grad()
        loss, _, _ = evaluate()
        value = float(loss.detach())
        if not np.isfinite(value):
            raise RuntimeError(f'Non-finite retargeting objective at iteration {step}')
        if value < best_loss:
            best_loss = value
            best = (q.detach().clone(), p.detach().clone(), r.detach().clone())
        loss.backward()
        if prefix:
            for parameter in (q, p, r):
                parameter.grad[:prefix] = 0
        optimizer.step()
        with torch.no_grad():
            q.copy_(torch.maximum(torch.minimum(q, robot.upper), robot.lower))
            if prefix:
                q[:prefix], p[:prefix], r[:prefix] = fixed_prefix
        if step % 100 == 0 or step == iterations - 1:
            print(f'motion {step:4d}: loss={value:.6f}')
    # Include the final optimizer step in best-state selection.
    with torch.no_grad():
        loss, _, _ = evaluate()
        if float(loss) < best_loss:
            best_loss = float(loss)
            best = (q.detach().clone(), p.detach().clone(), r.detach().clone())
    return best, best_loss


def retarget(motion, shape, human, robot, window=240, overlap=30, **options):
    if window < 3 or overlap < 2 or overlap >= window:
        raise ValueError('Require window >= 3 and 2 <= overlap < window')
    hp, ot, root, rotation = make_targets(motion, shape, human, robot)
    n = len(hp)
    result_q = torch.zeros(n, 29, device=robot.device)
    result_p = torch.zeros(n, 3, device=robot.device)
    result_r = torch.zeros(n, 3, device=robot.device)
    start, end = 0, 0
    losses = []
    while end < n:
        end = min(start + window, n)
        prefix = None if start == 0 else (result_q[start:start + overlap], result_p[start:start + overlap], result_r[start:start + overlap])
        print(f'Fitting frames {start}:{end} / {n}')
        (q, p, r), loss = optimize_sequence(hp[start:end], ot[start:end], root[start:end], rotation[start:end], robot, motion['fps'], fixed_prefix=prefix, **options)
        result_q[start:end], result_p[start:end], result_r[start:end] = q, p, r
        losses.append(loss)
        start = end - overlap
    with torch.no_grad():
        rp, rr = robot.forward(result_q, result_p, rotation_matrix(result_r))
        hi, ri, _ = mapping(robot)
        errors = torch.linalg.norm(rp[:, ri] - hp[:, hi], dim=-1)
        sole = soles(rp, rr, robot)
    q = result_q.cpu().numpy()
    p = result_p.cpu().numpy()
    quaternion = Rotation.from_rotvec(result_r.cpu().numpy()).as_quat()
    for t in range(1, n):
        if quaternion[t] @ quaternion[t - 1] < 0:
            quaternion[t] *= -1
    fps = motion['fps']
    velocity = np.gradient(q, 1 / fps, axis=0)
    interval_velocity = np.diff(q, axis=0) * fps
    orientation_errors = []
    for i, (_, link) in enumerate(ORIENTATIONS):
        relative = rr[:, robot.link_names.index(link)].transpose(-1, -2) @ ot[:, i]
        orientation_errors.append(Rotation.from_matrix(relative.cpu().numpy()).magnitude())
    metrics = {'frames': n, 'fps': fps, 'mpjpe_m': float(errors.mean()),
               'max_landmark_error_m': float(errors.max()),
               'per_landmark_error_m': dict(zip([m[0] for m in LANDMARKS], errors.mean(0).cpu().tolist())),
               'orientation_error_rad': dict(zip([link for _, link in ORIENTATIONS], np.mean(orientation_errors, axis=1).tolist())),
               'max_joint_speed_rad_s': float(np.abs(interval_velocity).max()),
               'joint_velocity_limit_violation_count': int((np.abs(interval_velocity) > robot.velocity.cpu().numpy() + 1e-5).sum()),
               'joint_position_limit_violation_count': int(((q < robot.lower.cpu().numpy() - 1e-5) | (q > robot.upper.cpu().numpy() + 1e-5)).sum()),
               'minimum_sole_height_m': float(sole[..., 2].min()), 'window_losses': losses}
    arrays = {'fps': np.array(fps), 'joint_names': np.asarray(robot.joint_names),
              'joint_positions': q, 'joint_velocities': velocity,
              'root_translation': p, 'root_quaternion_xyzw': quaternion,
              'root_linear_velocity': np.gradient(p, 1 / fps, axis=0),
              'link_names': np.asarray(robot.link_names), 'link_positions': rp.cpu().numpy(),
              'target_landmark_positions': hp[:, hi].cpu().numpy(),
              'robot_landmark_positions': rp[:, ri].cpu().numpy(),
              'landmark_names': np.asarray([m[0] for m in LANDMARKS]),
              'source_times': motion['times'], 'metrics_json': np.array(json.dumps(metrics))}
    return arrays, metrics

from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest
from scipy.spatial.transform import Rotation
import smplx
import torch

from retargeting.kinematics import HumanSkeleton, RobotSkeleton, rotation_matrix

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / 'assets/g1_description/g1_29dof.urdf'
MODELS = ROOT / 'data/body_models/smplh'


@pytest.mark.skipif(not URDF.exists(), reason='Run prepare_assets.py first')
def test_robot_fk_matches_pinocchio_with_floating_base():
    robot = RobotSkeleton(URDF, dtype=torch.float64)
    model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
    data = model.createData()
    rng = np.random.default_rng(42)
    values = rng.uniform(np.maximum(robot.lower.numpy(), -.4), np.minimum(robot.upper.numpy(), .4), (5, 29))
    roots = rng.normal(size=(5, 3))
    rotvecs = rng.normal(size=(5, 3))
    positions, rotations = robot.forward(torch.tensor(values), torch.tensor(roots), rotation_matrix(torch.tensor(rotvecs)))
    for sample in range(5):
        q = pin.neutral(model)
        q[:3] = roots[sample]
        q[3:7] = Rotation.from_rotvec(rotvecs[sample]).as_quat()
        for i, name in enumerate(robot.joint_names):
            q[model.joints[model.getJointId(name)].idx_q] = values[sample, i]
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        for i, name in enumerate(robot.link_names):
            frame = data.oMf[model.getFrameId(name)]
            np.testing.assert_allclose(positions[sample, i], frame.translation, atol=1e-10)
            np.testing.assert_allclose(rotations[sample, i], frame.rotation, atol=1e-10)


@pytest.mark.skipif(not MODELS.exists(), reason='Licensed model assets required')
@pytest.mark.parametrize('gender', ['male', 'female'])
def test_human_fk_matches_smplx_all_16_betas(gender):
    human = HumanSkeleton(MODELS, gender, dtype=torch.float64)
    assert human.num_betas == 16
    # The released smplx loader caps short shape spaces to 10. A subclass makes
    # the intended 16-dimensional space explicit without editing the package.
    class AMASSSMPLH(smplx.SMPLH):
        SHAPE_SPACE_DIM = 16
    model = AMASSSMPLH(str(MODELS), gender=gender, num_betas=16,
                      use_pca=False, flat_hand_mean=True, dtype=torch.float64)
    rng = np.random.default_rng(12)
    poses = torch.tensor(rng.normal(scale=.2, size=(2, 156)))
    betas = torch.tensor(rng.normal(size=(2, 16)))
    with torch.no_grad():
        output = model(betas=betas, global_orient=poses[:, :3], body_pose=poses[:, 3:66],
                       left_hand_pose=poses[:, 66:111], right_hand_pose=poses[:, 111:156])
        joints, _ = human.forward(poses, betas)
    # smplx's batch_rodrigues perturbs the norm by 1e-8, producing tiny
    # differences from the stable exact Rodrigues implementation used here.
    np.testing.assert_allclose(joints, output.joints[:, :52] - output.joints[:, :1], atol=1e-7)


def test_rodrigues_zero_and_nonzero_gradients():
    values = torch.tensor([[0., 0., 0.], [.2, -.4, .7]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(rotation_matrix, (values,))
    np.testing.assert_allclose(rotation_matrix(values).detach(), Rotation.from_rotvec(values.detach().numpy()).as_matrix(), atol=1e-12)

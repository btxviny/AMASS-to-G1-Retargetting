"""Differentiable skeletal forward kinematics, with explicit frame conventions."""
from pathlib import Path
import pickle
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch


def tensor(value, device='cpu', dtype=torch.float32):
    return torch.as_tensor(value, device=device, dtype=dtype)


def rotation_matrix(rotvec):
    """Stable Rodrigues formula, including a finite derivative at zero."""
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1)
    skew = skew.reshape(*rotvec.shape[:-1], 3, 3)
    angle = torch.linalg.vector_norm(rotvec, dim=-1)
    a = torch.sinc(angle / torch.pi)[..., None, None]
    b = (0.5 * torch.sinc(angle / (2 * torch.pi)).square())[..., None, None]
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    return eye + a * skew + b * (skew @ skew)


# Native SMPL: x left, y up, z forward. Robot reference: x forward, y left, z up.
# AMASS global root rotations already place the native model in a Z-up world.
SMPL_TO_ROBOT = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


class HumanSkeleton:
    """Exact SMPL+H skeletal FK; mesh skinning and DMPLs are unnecessary here.

    Shape-dependent joint centers are regressed from the shaped template.
    All 16 supplied shape directions are retained, unlike smplx's default cap.
    Only load trusted, licensed body-model pickle files.
    """

    def __init__(self, model_dir, gender, device='cpu', dtype=torch.float32):
        self.path = Path(model_dir) / f'SMPLH_{gender.upper()}.pkl'
        with self.path.open('rb') as stream:
            model = pickle.load(stream, encoding='latin1')
        regressor = model['J_regressor']
        regressor = regressor.toarray() if hasattr(regressor, 'toarray') else np.asarray(regressor)
        template = np.asarray(model['v_template'])
        directions = np.asarray(model['shapedirs'])
        self.rest = tensor(regressor @ template, device, dtype)
        self.directions = tensor(np.einsum('jv,vck->jck', regressor, directions), device, dtype)
        self.num_betas = directions.shape[-1]
        tree = model['kintree_table']
        ids = {int(value): i for i, value in enumerate(tree[1])}
        self.parents = [-1] + [ids[int(value)] for value in tree[0, 1:]]
        self.device, self.dtype = device, dtype

    def shaped_joints(self, betas):
        return self.rest + torch.einsum('...k,jck->...jc', betas, self.directions)

    def forward(self, poses, betas):
        """Return pelvis-centered joint positions and world joint orientations.

        Hand poses are full axis-angle rotations, not PCA coefficients. AMASS
        poses are passed directly, without adding the MANO hand mean.
        """
        rest = self.shaped_joints(betas)
        if rest.ndim == 2:
            rest = rest.expand(len(poses), -1, -1)
        local = rotation_matrix(poses.reshape(-1, 52, 3))
        positions = [torch.zeros_like(rest[:, 0])]
        rotations = [local[:, 0]]
        for j, parent in enumerate(self.parents[1:], 1):
            offset = rest[:, j] - rest[:, parent]
            positions.append(positions[parent] + (rotations[parent] @ offset[..., None]).squeeze(-1))
            rotations.append(rotations[parent] @ local[:, j])
        return torch.stack(positions, 1), torch.stack(rotations, 1)


class RobotSkeleton:
    """URDF FK in document joint order, independent of Pinocchio's ordering."""

    def __init__(self, urdf, device='cpu', dtype=torch.float32):
        self.path = Path(urdf)
        document = ET.parse(urdf).getroot()
        joints = document.findall('joint')
        movable = [j for j in joints if j.attrib['type'] != 'fixed']
        if any(j.attrib['type'] != 'revolute' for j in movable):
            raise ValueError('This pipeline expects bounded revolute joints')
        self.joint_names = [j.attrib['name'] for j in movable]
        if len(self.joint_names) != 29:
            raise ValueError(f'Expected G1 29 DOF, found {len(self.joint_names)}')
        self.lower = tensor([float(j.find('limit').attrib['lower']) for j in movable], device, dtype)
        self.upper = tensor([float(j.find('limit').attrib['upper']) for j in movable], device, dtype)
        self.velocity = tensor([float(j.find('limit').attrib['velocity']) for j in movable], device, dtype)
        children = {j.find('child').attrib['link'] for j in joints}
        roots = [l.attrib['name'] for l in document.findall('link') if l.attrib['name'] not in children]
        if len(roots) != 1:
            raise ValueError('Expected one URDF root')
        self.link_names = [roots[0]]
        self.edges = []
        pending = list(joints)
        while pending:
            progress = False
            for joint in list(pending):
                parent = joint.find('parent').attrib['link']
                if parent not in self.link_names:
                    continue
                child = joint.find('child').attrib['link']
                origin = joint.find('origin')
                xyz = np.fromstring(origin.attrib.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
                rpy = np.fromstring(origin.attrib.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
                axis = joint.find('axis')
                axis = np.fromstring(axis.attrib['xyz'], sep=' ') if axis is not None else np.array([1., 0., 0.])
                axis /= np.linalg.norm(axis)
                index = self.joint_names.index(joint.attrib['name']) if joint.attrib['type'] != 'fixed' else None
                self.edges.append((self.link_names.index(parent), index, tensor(xyz, device, dtype), tensor(Rotation.from_euler('xyz', rpy).as_matrix(), device, dtype), tensor(axis, device, dtype)))
                self.link_names.append(child)
                pending.remove(joint)
                progress = True
            if not progress:
                raise ValueError('Disconnected or cyclic URDF')
        self.device, self.dtype = device, dtype

    def reference(self):
        q = torch.zeros(29, device=self.device, dtype=self.dtype)
        q[self.joint_names.index('left_shoulder_roll_joint')] = torch.pi / 2
        q[self.joint_names.index('right_shoulder_roll_joint')] = -torch.pi / 2
        # G1 forearms point forward at elbow=0; +90 degrees straightens them
        # along the upper arms before the shoulder roll raises the T-pose.
        q[self.joint_names.index('left_elbow_joint')] = torch.pi / 2
        q[self.joint_names.index('right_elbow_joint')] = torch.pi / 2
        return q

    def forward(self, q, root_position=None, root_rotation=None):
        n = len(q)
        positions = [torch.zeros(n, 3, device=q.device, dtype=q.dtype) if root_position is None else root_position]
        rotations = [torch.eye(3, device=q.device, dtype=q.dtype).expand(n, -1, -1) if root_rotation is None else root_rotation]
        for parent, index, xyz, origin_rotation, axis in self.edges:
            positions.append(positions[parent] + (rotations[parent] @ xyz[:, None]).squeeze(-1))
            r = rotations[parent] @ origin_rotation
            if index is not None:
                r = r @ rotation_matrix(q[:, index, None] * axis)
            rotations.append(r)
        return torch.stack(positions, 1), torch.stack(rotations, 1)

    def indices(self, names):
        return [self.link_names.index(name) for name in names]

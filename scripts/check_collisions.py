"""Check retargeted G1 trajectories for self-collisions and flag clips to reject.

Uses the URDF collision meshes through Pinocchio/Coal. Pairs that can never be
a real collision are ignored: links within a few joints of each other in the kinematic tree, and pairs already in
contact in the zero configuration (e.g. hand-to-thigh in the default pose).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


class SelfCollisionChecker:
    def __init__(self, urdf, margin=0.0, ignore_hops=3):
        urdf = Path(urdf).resolve()
        self.model = pin.buildModelFromUrdf(str(urdf))  # fixed base: self-collision is root independent
        self.geometry = pin.buildGeomFromUrdf(self.model, str(urdf), pin.GeometryType.COLLISION, str(urdf.parent))
        self.geometry.addAllCollisionPairs()
        self.data = pin.Data(self.model)
        self.margin = margin
        parent = self.model.parents

        def ancestors(joint):
            chain = [joint]
            while joint:
                joint = parent[joint]
                chain.append(joint)
            return chain

        def hops(a, b):
            up_a, up_b = ancestors(a), ancestors(b)
            common = next(j for j in up_a if j in up_b)
            return up_a.index(common) + up_b.index(common)

        keep = []
        for index, pair in enumerate(self.geometry.collisionPairs):
            a = self.geometry.geometryObjects[pair.first].parentJoint
            b = self.geometry.geometryObjects[pair.second].parentJoint
            if a == b or hops(a, b) <= ignore_hops:
                continue
            keep.append(pair)
        self.geometry.removeAllCollisionPairs()
        for pair in keep:
            self.geometry.addCollisionPair(pair)
        self.geometry_data = pin.GeometryData(self.geometry)
        for request in self.geometry_data.collisionRequests:
            request.security_margin = margin
            request.enable_contact = True
        neutral = pin.neutral(self.model)
        pin.computeCollisions(self.model, self.data, self.geometry, self.geometry_data, neutral, False)
        always = [i for i, r in enumerate(self.geometry_data.collisionResults) if r.isCollision()]
        for i in reversed(always):
            self.geometry.removeCollisionPair(self.geometry.collisionPairs[i])
        self.geometry_data = pin.GeometryData(self.geometry)
        for request in self.geometry_data.collisionRequests:
            request.security_margin = margin
            request.enable_contact = True
        self.ignored_neutral = len(always)
        self.names = [o.name for o in self.geometry.geometryObjects]

    def q_from(self, joint_names, positions):
        q = pin.neutral(self.model)
        order = [self.model.joints[self.model.getJointId(str(n))].idx_q for n in joint_names]
        out = np.tile(q, (len(positions), 1))
        out[:, order] = positions
        return out

    def check(self, q):
        """Return (pairs in collision, max penetration depth) for one configuration."""
        pin.computeCollisions(self.model, self.data, self.geometry, self.geometry_data, q, False)
        hits, depth = [], 0.
        for pair, result in zip(self.geometry.collisionPairs, self.geometry_data.collisionResults):
            if result.isCollision():
                hits.append((pair.first, pair.second))
                depth = max(depth, max(abs(c.penetration_depth) for c in result.getContacts()))
        return hits, depth


def analyse(checker, path, stride):
    data = np.load(path)
    q = checker.q_from(data['joint_names'], data['joint_positions'].astype(np.float64))[::stride]
    colliding, worst, pairs = 0, 0., {}
    for row in q:
        hits, depth = checker.check(row)
        colliding += bool(hits)
        worst = max(worst, depth)
        for a, b in hits:
            key = f'{checker.names[a].rsplit("_", 1)[0]} <-> {checker.names[b].rsplit("_", 1)[0]}'
            pairs[key] = pairs.get(key, 0) + 1
    return {'frames_checked': len(q), 'frames_in_collision': colliding,
            'collision_fraction': colliding / max(len(q), 1), 'max_penetration_m': worst,
            'pairs': dict(sorted(pairs.items(), key=lambda kv: -kv[1]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='retargeted .npz or a directory of them')
    parser.add_argument('--urdf', type=Path, default=ROOT / 'assets/g1_description/g1_29dof.urdf')
    parser.add_argument('--ignore-hops', type=int, default=3,
                        help='ignore link pairs this close in the joint tree (shoulder links overlap the torso by design)')
    parser.add_argument('--stride', type=int, default=1, help='check every Nth frame')
    parser.add_argument('--max-fraction', type=float, default=0.02, help='reject if more frames collide than this')
    parser.add_argument('--max-depth', type=float, default=0.01, help='reject if penetration exceeds this (m)')
    parser.add_argument('--report', type=Path, help='write the full JSON report here')
    args = parser.parse_args()
    files = sorted(args.input.rglob('*_poses.npz')) if args.input.is_dir() else [args.input]
    checker = SelfCollisionChecker(args.urdf, ignore_hops=args.ignore_hops)
    print(f'{len(checker.geometry.collisionPairs)} link pairs checked '
          f'({checker.ignored_neutral} ignored: already in contact at zero pose)')
    report, rejected = {}, []
    for path in tqdm(files, desc='Collisions', unit='clip'):
        result = analyse(checker, path, args.stride)
        result['rejected'] = (result['collision_fraction'] > args.max_fraction
                              or result['max_penetration_m'] > args.max_depth)
        report[str(path)] = result
        if result['rejected']:
            rejected.append(str(path))
    print(f'{len(rejected)}/{len(files)} clips rejected '
          f'(> {args.max_fraction:.1%} frames colliding or > {args.max_depth * 1000:.0f} mm penetration)')
    for name in rejected:
        r = report[name]
        top = next(iter(r['pairs']), '-')
        print(f'  {name}: {r["collision_fraction"]:.1%} frames, {r["max_penetration_m"] * 1000:.1f} mm, worst pair {top}')
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({'rejected': rejected, 'clips': report}, indent=2))
        print(f'Saved {args.report}')


if __name__ == '__main__':
    main()

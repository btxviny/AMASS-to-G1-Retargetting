"""Plot or animate target landmarks and the retargeted robot skeleton."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from retargeting.kinematics import RobotSkeleton


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', type=Path)
    parser.add_argument('--urdf', type=Path, default=Path(__file__).resolve().parents[1] / 'assets/g1_description/g1_29dof.urdf')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--world-view', action='store_true', help='Show the full traveled path instead of following the pelvis')
    parser.add_argument('--save', type=Path, help='.png for one frame or .gif for animation')
    args = parser.parse_args()
    robot = RobotSkeleton(args.urdf)
    with np.load(args.motion) as data:
        positions = data['link_positions']
        targets = data['target_landmark_positions']
        landmarks = data['robot_landmark_positions']
        names = data['link_names'].tolist()
        fps = float(data['fps'])
    if names != robot.link_names:
        raise ValueError('Visualization URDF link order differs from saved motion')
    if not 0 <= args.frame < len(positions):
        parser.error('--frame outside sequence')
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection='3d')
    points = np.concatenate((positions.reshape(-1, 3), targets.reshape(-1, 3)))
    center = (points.min(0) + points.max(0)) / 2
    radius = max(.7, np.ptp(points, axis=0).max() / 2 + .1)

    def draw(frame):
        ax.clear()
        p = positions[frame]
        view_center = center if args.world_view else p[0] + np.array([0, 0, -.1])
        view_radius = radius if args.world_view else .85
        for child, (parent, *_) in enumerate(robot.edges, 1):
            ax.plot(*p[[parent, child]].T, color='tab:blue', linewidth=2)
        ax.scatter(*targets[frame].T, color='tab:orange', s=30, label='Human targets')
        ax.scatter(*landmarks[frame].T, color='tab:blue', s=20, label='G1 landmarks')
        for target, actual in zip(targets[frame], landmarks[frame]):
            ax.plot(*np.stack((target, actual)).T, color='gray', alpha=.4)
        ax.set(xlim=(view_center[0]-view_radius, view_center[0]+view_radius), ylim=(view_center[1]-view_radius, view_center[1]+view_radius),
               zlim=(view_center[2]-view_radius, view_center[2]+view_radius), xlabel='World X (m)', ylabel='World Y (m)', zlabel='Up Z (m)',
               title=f'G1 29 DOF — frame {frame}, t={frame/fps:.2f} s')
        ax.set_box_aspect((1, 1, 1))
        ax.legend()
    draw(args.frame)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if args.save.suffix == '.gif':
            animation = FuncAnimation(fig, draw, frames=range(0, len(positions), max(1, round(fps / 15))), interval=1000 / 15)
            animation.save(args.save, writer=PillowWriter(fps=min(fps, 15)))
        else:
            fig.savefig(args.save, dpi=150)
        print(f'Saved {args.save}')
    else:
        animation = FuncAnimation(fig, draw, frames=len(positions), interval=1000 / fps)
        plt.show()


if __name__ == '__main__':
    main()

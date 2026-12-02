"""Play a retargeted trajectory on the G1 URDF in a native Open3D window."""
import argparse
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
# Open3D's legacy GLFW/GLEW visualizer fails to initialize on some Wayland
# sessions. Prefer the available XWayland display before importing Open3D.
if sys.platform.startswith('linux') and os.environ.get('DISPLAY') and os.environ.get('WAYLAND_DISPLAY'):
    os.environ.pop('WAYLAND_DISPLAY')
    os.environ['XDG_SESSION_TYPE'] = 'x11'
import open3d as o3d
from scipy.spatial.transform import Rotation
import yourdfpy


def load_robot(urdf_path):
    for mesh in ET.parse(urdf_path).getroot().iter('mesh'):
        path = urdf_path.parent / mesh.attrib['filename']
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Run uv run python scripts/download_meshes.py')
    return yourdfpy.URDF.load(str(urdf_path), load_meshes=True, build_scene_graph=True,
                            load_collision_meshes=False)


class RobotMeshes:
    """Keep mesh vertices in local coordinates; apply absolute FK every frame."""

    def __init__(self, robot):
        self.robot = robot
        self.parts = []
        for node in robot.scene.graph.nodes_geometry:
            _, name = robot.scene.graph.get(node)
            source = robot.scene.geometry[name]
            mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(np.asarray(source.vertices).copy()),
                o3d.utility.Vector3iVector(np.asarray(source.faces).copy()))
            colors = np.asarray(source.visual.vertex_colors)
            if len(colors) == len(source.vertices):
                mesh.vertex_colors = o3d.utility.Vector3dVector(colors[:, :3] / 255.)
            else:
                mesh.paint_uniform_color([.65, .65, .68])
            mesh.compute_vertex_normals()
            self.parts.append((node, mesh, np.asarray(mesh.vertices).copy(),
                               np.asarray(mesh.vertex_normals).copy()))

    def update(self, configuration, root_transform):
        self.robot.update_cfg(configuration)
        for node, mesh, vertices, normals in self.parts:
            local, _ = self.robot.scene.graph.get(node)
            world = root_transform @ local
            mesh.vertices = o3d.utility.Vector3dVector(vertices @ world[:3, :3].T + world[:3, 3])
            mesh.vertex_normals = o3d.utility.Vector3dVector(normals @ world[:3, :3].T)


def ground_grid():
    points, lines = [], []
    for x in np.arange(-15., 15.01, .5):
        for pair in (([x, -15., 0.], [x, 15., 0.]), ([-15., x, 0.], [15., x, 0.])):
            index = len(points)
            points.extend(pair)
            lines.append([index, index + 1])
    grid = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points), o3d.utility.Vector2iVector(lines))
    grid.paint_uniform_color([.75, .77, .8])
    return grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion', type=Path)
    parser.add_argument('--urdf', type=Path, default=Path(__file__).resolve().parents[1] / 'assets/g1_description/g1_29dof.urdf')
    parser.add_argument('--paused', action='store_true')
    parser.add_argument('--world-view', action='store_true', help='Preserve horizontal root travel')
    parser.add_argument('--frame', type=int, default=0)
    parser.add_argument('--speed', type=float, default=1.)
    args = parser.parse_args()
    robot = load_robot(args.urdf.resolve())
    with np.load(args.motion, allow_pickle=False) as data:
        q = data['joint_positions'].copy()
        names = data['joint_names'].tolist()
        root_position = data['root_translation'].copy()
        root_xyzw = data['root_quaternion_xyzw'].copy()
        targets = data['target_landmark_positions'].copy() if 'target_landmark_positions' in data else None
        fps = float(data['fps'])
    if set(names) != set(robot.actuated_joint_names):
        raise ValueError('Trajectory joint names do not match the URDF')
    order = [names.index(name) for name in robot.actuated_joint_names]
    q = q[:, order]
    n = len(q)
    if (q.shape != (n, 29) or n < 2 or not np.isfinite(fps) or fps <= 0
            or root_position.shape != (n, 3) or root_xyzw.shape != (n, 4)
            or not all(np.isfinite(a).all() for a in (q, root_position, root_xyzw))):
        raise ValueError('Invalid trajectory dimensions or values')
    if not 0 <= args.frame < n or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error('Require a valid --frame and positive --speed')
    meshes = RobotMeshes(robot)
    visualizer = o3d.visualization.VisualizerWithKeyCallback()
    if not visualizer.create_window(window_name='G1 29 DOF | Space: play/pause | H: controls', width=1280, height=800):
        raise RuntimeError('Open3D could not create a window. Run in a desktop session with working OpenGL.')
    state = {'frame': args.frame, 'playing': not args.paused, 'speed': args.speed,
             'in_place': not args.world_view, 'targets': False, 'dirty': True,
             'next_tick': time.monotonic()}
    target_points = o3d.geometry.PointCloud()
    if targets is not None:
        target_points.points = o3d.utility.Vector3dVector(targets[args.frame])
        target_points.paint_uniform_color([1., .45, .05])
    options = visualizer.get_render_option()
    options.background_color = np.array([.94, .95, .97])
    options.point_size = 9.
    options.mesh_show_back_face = True

    def draw():
        index = state['frame']
        root = np.eye(4)
        root[:3, :3] = Rotation.from_quat(root_xyzw[index]).as_matrix()
        root[:3, 3] = root_position[index]
        shift = np.zeros(3)
        if state['in_place']:
            shift[:2] = root[:2, 3]
            root[:2, 3] = 0
        meshes.update(q[index], root)
        for _, mesh, _, _ in meshes.parts:
            visualizer.update_geometry(mesh)
        if targets is not None:
            target_points.points = o3d.utility.Vector3dVector(targets[index] - shift)
            if state['targets']:
                visualizer.update_geometry(target_points)
        state['dirty'] = False

    def reset_camera(_=None):
        look_at = root_position[state['frame']].copy()
        if state['in_place']:
            look_at[:2] = 0
        look_at[2] -= .05
        view = visualizer.get_view_control()
        view.set_lookat(look_at)
        view.set_front([1., 1., .5])
        view.set_up([0., 0., 1.])
        view.set_zoom(.7)
        return False

    def help_text(_=None):
        print('Space: play/pause | A/D: previous/next frame (pauses) | +/-: speed\n'
              'I: toggle in-place/world travel | T: human targets | R: reset camera\n'
              'H: help | Q/Esc: close | mouse drag: orbit | wheel: zoom\n'
              f'Frame {state["frame"]}/{n-1}, speed {state["speed"]:.2f}x', flush=True)
        return False

    def toggle_play(_):
        state['playing'] = not state['playing']
        state['next_tick'] = time.monotonic() + 1 / (fps * state['speed'])
        return False

    def step(amount):
        def callback(_):
            state['playing'] = False
            state['frame'] = (state['frame'] + amount) % n
            state['dirty'] = True
            print(f'Frame {state["frame"]}/{n-1}, t={state["frame"]/fps:.3f}s', flush=True)
            return False
        return callback

    def change_speed(factor):
        def callback(_):
            state['speed'] = float(np.clip(state['speed'] * factor, .1, 4.))
            print(f'Speed: {state["speed"]:.2f}x', flush=True)
            return False
        return callback

    def toggle_in_place(_):
        state['in_place'] = not state['in_place']
        state['dirty'] = True
        reset_camera()
        return False

    def toggle_targets(_):
        if targets is not None:
            state['targets'] = not state['targets']
            if state['targets']:
                visualizer.add_geometry(target_points, reset_bounding_box=False)
            else:
                visualizer.remove_geometry(target_points, reset_bounding_box=False)
            state['dirty'] = True
        return False

    # Initialize meshes before adding them so the camera bounds contain only
    # the posed robot, rather than the much larger ground grid.
    draw()
    for _, mesh, _, _ in meshes.parts:
        visualizer.add_geometry(mesh)
    visualizer.add_geometry(ground_grid(), reset_bounding_box=False)
    reset_camera()
    callbacks = {32: toggle_play, ord('A'): step(-1), ord('D'): step(1),
                 ord('='): change_speed(1.25), ord('+'): change_speed(1.25),
                 ord('-'): change_speed(.8), ord('I'): toggle_in_place,
                 ord('T'): toggle_targets, ord('R'): reset_camera, ord('H'): help_text}
    for key, callback in callbacks.items():
        visualizer.register_key_callback(key, callback)
    help_text()
    try:
        while visualizer.poll_events():
            now = time.monotonic()
            if state['playing'] and now >= state['next_tick']:
                interval = 1 / (fps * state['speed'])
                steps = max(1, int((now - state['next_tick']) / interval) + 1)
                state['frame'] = (state['frame'] + steps) % n
                state['next_tick'] = now + interval
                state['dirty'] = True
            if state['dirty']:
                draw()
            visualizer.update_renderer()
            time.sleep(.002)
    except KeyboardInterrupt:
        pass
    finally:
        visualizer.destroy_window()


if __name__ == '__main__':
    main()

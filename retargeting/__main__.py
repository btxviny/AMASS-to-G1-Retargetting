import argparse
import json
from pathlib import Path
from tqdm import tqdm 

import numpy as np
import torch

from .kinematics import HumanSkeleton, RobotSkeleton
from .pipeline import fit_shape, load_motion, retarget

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description='Two-stage AMASS SMPL+H → G1 29-DOF retargeting')
    parser.add_argument('--urdf', type=Path, default=ROOT / 'assets/g1_description/g1_29dof.urdf')
    parser.add_argument('--models', type=Path, default=ROOT / 'data/body_models/smplh')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect', help='Inspect an AMASS motion')
    inspect.add_argument('motion', type=Path)
    shape = commands.add_parser('fit-shape', help='Fit a reusable robot-specific human shape')
    shape.add_argument('--gender', choices=['male', 'female'], required=True)
    shape.add_argument('--output', type=Path, required=True)
    shape.add_argument('--iterations', type=int, default=600)
    motion = commands.add_parser('retarget', help='Retarget one motion or a directory of motions')
    motion.add_argument('input', type=Path)
    motion.add_argument('--shapes', type=Path, default=ROOT / 'outputs/shapes')
    motion.add_argument('--output', type=Path, required=True)
    motion.add_argument('--fps', type=float, default=30)
    motion.add_argument('--start', type=float, default=0)
    motion.add_argument('--duration', type=float)
    motion.add_argument('--iterations', type=int, default=500)
    motion.add_argument('--window', type=int, default=240)
    motion.add_argument('--overlap', type=int, default=30)
    motion.add_argument('--lr', type=float, default=.035)
    motion.add_argument('--velocity-weight', type=float, default=1e-5)
    motion.add_argument('--acceleration-weight', type=float, default=1e-8)
    motion.add_argument('--orientation-weight', type=float, default=.01)
    motion.add_argument('--ground-weight', type=float, default=2)
    motion.add_argument('--skip-existing', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    if args.command == 'inspect':
        with np.load(args.motion, allow_pickle=False) as data:
            for key in data.files:
                value = data[key]
                print(f'{key}: shape={value.shape}, dtype={value.dtype}' + (f', value={value}' if value.size < 20 else ''))
            print(f'Duration: {len(data["poses"]) / float(data["mocap_framerate"]):.3f} seconds')
        return
    if args.iterations < 1:
        parser.error('--iterations must be positive')
    robot = RobotSkeleton(args.urdf, args.device)
    if args.command == 'fit-shape':
        human = HumanSkeleton(args.models, args.gender, args.device)
        result = fit_shape(human, robot, iterations=args.iterations)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
        print(f'Saved {args.output}; rest-pose MPJPE={result["rest_mpjpe_m"] * 1000:.1f} mm')
        return
    directory = args.input.is_dir()
    files = sorted(args.input.rglob('*_poses.npz')) if directory else [args.input]
    if not files:
        parser.error('No *_poses.npz motions found')
    cache = {}
    failures = []
    for path in tqdm(files):
        destination = args.output / path.relative_to(args.input) if directory else args.output
        if destination.suffix != '.npz':
            parser.error('--output for one motion must end with .npz')
        if args.skip_existing and destination.exists():
            print(f'Skipping {destination}')
            continue
        try:
            clip = load_motion(path, fps=args.fps, start=args.start, duration=args.duration)
            gender = clip['gender']
            if gender not in cache:
                human = HumanSkeleton(args.models, gender, args.device)
                fitted = json.loads((args.shapes / f'{gender}.json').read_text())
                cache[gender] = human, fitted
            human, fitted = cache[gender]
            arrays, metrics = retarget(clip, fitted, human, robot, window=args.window, overlap=args.overlap,
                                      iterations=args.iterations, lr=args.lr, velocity_weight=args.velocity_weight,
                                      acceleration_weight=args.acceleration_weight, orientation_weight=args.orientation_weight,
                                      ground_weight=args.ground_weight)
            arrays['source_file'] = np.array(str(path.resolve()))
            arrays['shape_json'] = np.array(json.dumps(fitted))
            arrays['optimizer_options_json'] = np.array(json.dumps({key: getattr(args, key) for key in ('iterations', 'lr', 'window', 'overlap', 'velocity_weight', 'acceleration_weight', 'orientation_weight', 'ground_weight')}))
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, **arrays)
            destination.with_suffix('.json').write_text(json.dumps(metrics, indent=2))
            print(f'Saved {destination}; MPJPE={metrics["mpjpe_m"] * 1000:.1f} mm')
        except Exception as error:
            if not directory:
                raise
            print(f'FAILED {path}: {error}')
            failures.append({'file': str(path), 'error': str(error)})
    if directory:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'failures.json').write_text(json.dumps(failures, indent=2))
    if failures:
        raise SystemExit(f'{len(failures)} motion(s) failed; see failures.json')


if __name__ == '__main__':
    main()

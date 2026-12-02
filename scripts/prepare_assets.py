"""Extract user-provided inputs and fetch the official G1 kinematic model."""
import argparse
import json
from pathlib import Path
import tarfile
import urllib.request
import zipfile


def fetch(url):
    with urllib.request.urlopen(url) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    amass = root / 'data/amass'
    models = root / 'data/body_models'
    assets = root / 'assets/g1_description'
    for directory in (amass, models, assets):
        directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(root / 'ACCAD.tar.bz2') as archive:
        for member in archive.getmembers():
            destination = (amass / member.name).resolve()
            if not destination.is_relative_to(amass) or not (member.isfile() or member.isdir()):
                raise ValueError(f'Unexpected archive member: {member.name}')
        archive.extractall(amass)
    with zipfile.ZipFile(root / 'smplx.zip') as archive:
        for gender in ('FEMALE', 'MALE'):
            name = f'SMPLH_{gender}.pkl'
            destination = models / 'smplh' / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(f'smplx/smplh/{name}'))
    commit = json.loads(fetch('https://api.github.com/repos/unitreerobotics/unitree_ros/commits/master'))['sha']
    base = f'https://raw.githubusercontent.com/unitreerobotics/unitree_ros/{commit}'
    for name in ('g1_29dof.urdf', 'README.md'):
        (assets / name).write_bytes(fetch(f'{base}/robots/g1_description/{name}'))
    (assets / 'UPSTREAM.json').write_text(json.dumps({'repository': 'https://github.com/unitreerobotics/unitree_ros', 'commit': commit, 'path': 'robots/g1_description/g1_29dof.urdf'}, indent=2))
    print(f'Extracted {len(list(amass.rglob("*_poses.npz")))} motions')
    print(f'Body models: {models / "smplh"}')
    print(f'G1 URDF: {assets / "g1_29dof.urdf"} (commit {commit})')


if __name__ == '__main__':
    main()

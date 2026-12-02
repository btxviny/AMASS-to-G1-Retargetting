"""Download visual/collision meshes at the revision of the existing G1 URDF."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET


def download_meshes(urdf):
    urdf = Path(urdf).resolve()
    upstream = json.loads((urdf.parent / 'UPSTREAM.json').read_text())
    directory = Path(upstream['path']).parent.as_posix()
    base = f'https://raw.githubusercontent.com/unitreerobotics/unitree_ros/{upstream["commit"]}/{directory}'
    names = sorted({mesh.attrib['filename'] for mesh in ET.parse(urdf).getroot().iter('mesh')})

    def download(name):
        destination = (urdf.parent / name).resolve()
        if not destination.is_relative_to(urdf.parent):
            raise ValueError(f'Unexpected mesh path: {name}')
        if destination.exists():
            return
        destination.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f'{base}/{name}', timeout=60) as response:
            content = response.read()
        destination.write_bytes(content)
        print(f'Downloaded {name}', flush=True)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, names))
    print(f'{len(names)} mesh files available in {urdf.parent}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urdf', type=Path, default=Path(__file__).resolve().parents[1] / 'assets/g1_description/g1_29dof.urdf')
    download_meshes(parser.parse_args().urdf)

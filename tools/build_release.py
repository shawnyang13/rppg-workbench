"""Create a source-only archive from an explicit allowlist, never from the full workspace."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
ROOT_FILES = [
    '.gitignore', 'pyproject.toml', 'README.md', 'RESEARCH.md', 'LICENSE',
    'THIRD_PARTY_NOTICES.md', 'CHANGELOG.md', 'VALIDATION.md', 'requirements-windows.lock.txt',
    'requirements-neural.lock.txt', 'setup-windows.ps1', 'setup-neural.ps1',
    'run-windows.ps1', 'run-windows.cmd',
    'docs/images/comparison-redacted.png',
]


def main():
    version = '0.1.0'
    prefix = f'video-heart-beat-{version}'
    files = [ROOT / name for name in ROOT_FILES]
    for folder in ('heartbeat', 'tests', 'tools'):
        files.extend(sorted((ROOT / folder).glob('*.py')))
    for path in files:
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise RuntimeError(f'Invalid release input: {path.name}')
    output_dir = ROOT / 'dist'
    output_dir.mkdir(exist_ok=True)
    archive = output_dir / f'{prefix}-source.zip'
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = {'version': version, 'type': 'source-only', 'files_sha256': hashes,
                'excludes': ['environments', 'model weights', 'recordings', 'research samples',
                             'legacy references', 'local shortcuts', 'unredacted personal screenshots']}
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as output:
        for path in files:
            output.write(path, f'{prefix}/{path.relative_to(ROOT).as_posix()}')
        output.writestr(f'{prefix}/SOURCE_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix('.zip.sha256').write_text(f'{sha}  {archive.name}\n', encoding='ascii')
    print(json.dumps({'archive': str(archive), 'files': len(files), 'sha256': sha}))


if __name__ == '__main__':
    main()

"""Project upstream dependency declarations onto the PPU runtime; uv owns resolution."""

import hashlib
import importlib.metadata as md
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name as canonical

ROOT = Path('/opt/ppu-ci-venv/ppu-dependencies')


def read(path):
    return tomllib.loads(path.read_text())


def bootstrap():
    profile = read(Path('/build/ppu-dependencies.toml'))['tools']
    with urllib.request.urlopen(profile['uv-wheel'], timeout=60) as response:
        wheel = response.read()
    if hashlib.sha256(wheel).hexdigest() != profile['uv-sha256']:
        raise ValueError('Official uv bootstrap wheel digest mismatch')
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        names = [name for name in archive.namelist() if name.endswith('.data/scripts/uv')]
        if len(names) != 1:
            raise ValueError('Expected one uv binary in the verified wheel')
        path = Path('/build/uv-bootstrap/uv')
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(archive.read(names[0]))
        path.chmod(0o755)


def run(*args, root=ROOT):
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=sys.prefix, UV_PYTHON_DOWNLOADS='never')
    env.pop('UV_NO_SYNC', None)
    subprocess.run(['uv', *args], cwd=root, env=env, check=True)


def selection(profile):
    return ['--no-default-groups'] + [
        value
        for key, flag in (('extras', '--extra'), ('groups', '--group'))
        for name in profile['tools'][key]
        for value in (flag, name)
    ]


def validate_requirements(project):
    """Keep direct URLs in the reviewed source map, not arbitrary requirement strings."""
    uv = project['tool']['uv']
    groups = [
        project['project']['dependencies'],
        *project['project']['optional-dependencies'].values(),
        *project['dependency-groups'].values(),
        uv.get('override-dependencies', []),
        uv.get('constraint-dependencies', []),
        *(entry.get('requires-dist', []) for entry in uv.get('dependency-metadata', [])),
    ]
    for requirements in groups:
        for requirement in requirements:
            if isinstance(requirement, str) and Requirement(requirement).url is not None:
                raise ValueError('Direct dependency URLs bypass the approved sources')


def validate_lock(lock, profile):
    """Check resolved origins before uv downloads or builds packages."""
    registries = {profile['adaptation'][key] for key in ('ppu-index', 'pypi-index')}
    for package in lock['package']:
        source = package['source']
        if source == {'virtual': '.'}:
            continue
        if 'git' in source:
            url = urlsplit(source['git'])
            origin = url._replace(query='', fragment='').geturl()
            if origin not in profile['sources']['git'] or not re.fullmatch(
                '[0-9a-f]{40}', url.fragment
            ):
                raise ValueError(f'Unapproved resolved Git source: {source}')
        elif source.get('registry') not in registries:
            raise ValueError(f'Unapproved resolved package source: {source}')
        for artifact in package.get('wheels', []) + (
            [package['sdist']] if 'sdist' in package else []
        ):
            url = urlsplit(artifact['url'])
            if (
                url.scheme != 'https'
                or url.hostname not in ('files.pythonhosted.org', 'pkg.flytiger-eco.com')
                or url.username
                or url.password
                or url.port not in (None, 443)
                or not re.fullmatch('sha256:[0-9a-f]{64}', artifact.get('hash', ''))
            ):
                raise ValueError(f'Unapproved package artifact: {artifact}')


def prepare(upstream, profile_path, root=ROOT):
    import tomlkit

    root.mkdir(parents=True, exist_ok=True)
    profile = read(profile_path)
    project = tomlkit.parse((upstream / 'pyproject.toml').read_text())
    validate_requirements(project)
    pins = profile['versions']
    uv = project['tool']['uv']
    # A virtual projection needs no source checkout to evaluate setuptools' dynamic version.
    # This root is never installed; the real MCore wheel retains its source version.
    project['project']['version'] = '0'
    project['project'].pop('dynamic', None)
    project['project'].pop('readme', None)
    project.pop('build-system', None)
    project['tool'].pop('setuptools', None)
    uv['package'] = False
    project['project']['requires-python'] = '==3.12.*'
    uv['environments'] = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]
    excluded = set(profile['adaptation']['exclude'])
    uv['exclude-dependencies'] = sorted(excluded)
    uv['override-dependencies'] = [
        r for r in uv.get('override-dependencies', []) if canonical(Requirement(r).name) not in pins
    ] + [f'{name}=={version}' for name, version in pins.items()]
    uv['constraint-dependencies'] = (
        list(uv.get('constraint-dependencies', []))
        + profile['adaptation']['constraints']
        + profile['ci']['constraints']
    )
    groups = project['dependency-groups']
    groups['ppu'] = [f'{name}=={version}' for name, version in pins.items()]
    groups['ppu-ci-support'] = profile['ci']['requirements'] + profile['tools']['requirements']
    # The excluded CUDA implementations must not introduce alternate package services.
    sources = {
        canonical(n): s
        for n, s in uv.get('sources', {}).items()
        if canonical(n) not in excluded | pins.keys()
    }
    for source in sources.values():
        if not isinstance(source, dict) or source.get('git') not in profile['sources']['git']:
            raise ValueError(f'Unapproved upstream dependency source: {source}')
    uv['sources'] = sources
    uv['index'] = [
        {'name': 'pypi', 'url': profile['adaptation']['pypi-index'], 'default': True},
        {'name': 'ppu', 'url': profile['adaptation']['ppu-index'], 'explicit': True},
    ]
    metadata = [m for m in uv.get('dependency-metadata', []) if canonical(m['name']) not in pins]
    for name, version in pins.items():
        dist = md.distribution(name)
        if dist.version != version:
            raise ValueError(f'PPU package mismatch: {name}: {dist.version} != {version}')
        uv['sources'][name] = {'index': 'ppu'}
        entry = {
            'name': name,
            'version': version,
            'requires-dist': dist.requires or [],
            'provides-extra': dist.metadata.get_all('Provides-Extra') or [],
        }
        if dist.metadata.get('Requires-Python'):
            entry['requires-python'] = dist.metadata['Requires-Python']
        metadata.append(entry)
    uv['dependency-metadata'] = metadata
    (root / 'pyproject.toml').write_text(tomlkit.dumps(project))
    shutil.copy(upstream / 'uv.lock', root / 'uv.lock')
    shutil.copy(upstream / 'pyproject.toml', root / 'upstream.toml')
    shutil.copy(profile_path, root / 'profile.toml')
    proxy = {
        'preview-features': ['proxy-index'],
        'link-mode': 'copy',
        'index': [{'name': 'pypi', 'url': profile['adaptation']['pypi-index'], 'default': True}],
        'proxy-index': [
            {
                'name': 'flytiger',
                'proxy-for': 'pypi',
                'url': profile['adaptation']['ppu-index'],
                'artifact-base-url': profile['adaptation']['proxy-artifact-base'],
            }
        ],
    }
    (root / 'download.toml').write_text(tomlkit.dumps(proxy))


def installed():
    return {canonical(d.metadata['Name']): d.version for d in md.distributions()}


def metadata_conflicts(distributions, profile, upstream):
    """Like pip check, evaluate installed default dependencies, with one explicit override."""
    distributions = list(distributions)
    versions = {canonical(d.metadata['Name']): d.version for d in distributions}
    overrides = upstream['tool']['uv'].get('override-dependencies', [])
    accepted, errors = [], []
    for dist in distributions:
        for text in dist.requires or []:
            req = Requirement(text)
            if req.marker and not req.marker.evaluate({'extra': ''}):
                continue
            value = versions.get(canonical(req.name))
            if value is not None and req.specifier.contains(value, prereleases=True):
                continue
            conflict = f'{dist.metadata["Name"]}=={dist.version} requires {req}; installed {value}'
            allowed = any(
                canonical(dist.metadata['Name']) == e['package']
                and dist.version == e['version']
                and canonical(req.name) == e['dependency']
                and req.specifier == SpecifierSet(e['specifier'])
                and e['upstream-override'] in overrides
                and value is not None
                and Requirement(e['upstream-override']).specifier.contains(value, prereleases=True)
                for e in profile.get('metadata-exceptions', [])
            )
            (accepted if allowed else errors).append(conflict)
    if errors:
        raise ValueError('Dependency conflicts:\n' + '\n'.join(errors))
    return accepted


def check(root=ROOT):
    profile = read(root / 'profile.toml')
    expected = json.loads((root / 'installed.json').read_text())
    actual = installed()
    # The source wheel is installed after the exact dependency sync and attested separately.
    actual.pop('megatron-core', None)
    if actual != expected:
        raise ValueError('Installed packages differ from the resolved PPU environment')
    run('lock', '--check', '--offline', root=root)
    run(
        'sync',
        '--check',
        '--frozen',
        '--offline',
        '--inexact',
        '--no-install-project',
        *selection(profile),
        root=root,
    )
    accepted = metadata_conflicts(md.distributions(), profile, read(root / 'upstream.toml'))
    print(json.dumps({'lock_check': 'passed', 'upstream_metadata_overrides': accepted}))


def install():
    profile = read(ROOT / 'profile.toml')
    run('lock')
    validate_lock(read(ROOT / 'uv.lock'), profile)
    run('lock', '--check', '--offline')
    args = selection(profile)
    run(
        'export',
        '--locked',
        '--no-emit-project',
        '--no-hashes',
        *args,
        '-o',
        '/build/test-requirements.txt',
    )
    # Frozen installation keeps PyPI lock identity while downloading hash-checked mirror bytes.
    run(
        'sync',
        '--frozen',
        '--config-file',
        str(ROOT / 'download.toml'),
        '--no-install-project',
        *args,
    )
    (ROOT / 'installed.json').write_text(json.dumps(installed(), sort_keys=True))
    (Path('/build/constraints.txt')).write_text(
        '\n'.join(f'{n}=={v}' for n, v in installed().items()) + '\n'
    )
    check()


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(Path('/build'), Path('/build/ppu-dependencies.toml'))
    else:
        {'bootstrap': bootstrap, 'install': install, 'check': check}[sys.argv[1]]()

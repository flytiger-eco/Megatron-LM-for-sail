"""Regression coverage for the PPU adaptation boundary, not a second resolver."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    'ppu_dependencies_test', ROOT / '.github/docker/ppu_dependencies.py'
)
dependencies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dependencies)
PROFILE = dependencies.read(ROOT / '.github/docker/ppu-dependencies.toml')


@pytest.mark.parametrize('location', ['project', 'group', 'override', 'metadata'])
def test_direct_requirement_urls_fail_before_resolution(location):
    project = dependencies.read(ROOT / 'pyproject.toml')
    dependencies.validate_requirements(project)
    destinations = {
        'project': project['project']['dependencies'],
        'group': project['dependency-groups']['test'],
        'override': project['tool']['uv']['override-dependencies'],
        'metadata': project['tool']['uv']['dependency-metadata'][0]['requires-dist'],
    }
    destinations[location].append('example @ https://example.com/arbitrary.whl')
    with pytest.raises(ValueError, match='Direct dependency URLs'):
        dependencies.validate_requirements(project)


def dist(name, version, requires=()):
    return SimpleNamespace(metadata={'Name': name}, version=version, requires=requires)


@pytest.mark.parametrize('damage', [None, 'version', 'requirement', 'override', 'missing', 'extra'])
def test_only_exact_upstream_metadata_override_is_accepted(damage):
    packages = [dist('torchx', '0.7.0', ['urllib3>=1.21.1,<1.27']), dist('urllib3', '2.8.0')]
    upstream = {'tool': {'uv': {'override-dependencies': ['urllib3>=2.6.3']}}}
    if damage == 'version':
        packages[0].version = '0.8.0'
    elif damage == 'requirement':
        packages[0].requires = ['urllib3<2']
    elif damage == 'override':
        upstream['tool']['uv']['override-dependencies'] = []
    elif damage == 'missing':
        packages.pop()
    elif damage == 'extra':
        packages.append(dist('other', '1', ['urllib3<2']))
    if damage:
        with pytest.raises(ValueError, match='Dependency conflicts'):
            dependencies.metadata_conflicts(packages, PROFILE, upstream)
    else:
        assert len(dependencies.metadata_conflicts(packages, PROFILE, upstream)) == 1


def test_inactive_optional_dependencies_do_not_fail_default_environment():
    packages = [dist('example', '1', ['missing; extra == "optional"'])]
    assert dependencies.metadata_conflicts(packages, PROFILE, {'tool': {'uv': {}}}) == []


@pytest.mark.parametrize(
    'damage', [None, 'git_host', 'git_revision', 'registry', 'wheel_hash', 'wheel_host']
)
def test_resolved_sources_require_approved_origins_and_immutable_content(damage):
    git = {
        'name': 'emerging-optimizers',
        'source': {'git': PROFILE['sources']['git'][0] + '?rev=v0.5.0#' + 'a' * 40},
    }
    wheel = {
        'url': 'https://files.pythonhosted.org/packages/example.whl',
        'hash': 'sha256:' + 'b' * 64,
    }
    registry = {
        'name': 'example',
        'source': {'registry': 'https://pypi.org/simple'},
        'wheels': [wheel],
    }
    if damage == 'git_host':
        git['source']['git'] = 'https://example.com/code.git#' + 'a' * 40
    elif damage == 'git_revision':
        git['source']['git'] = PROFILE['sources']['git'][0] + '#main'
    elif damage == 'registry':
        registry['source']['registry'] = 'https://example.com/simple'
    elif damage == 'wheel_hash':
        wheel['hash'] = ''
    elif damage == 'wheel_host':
        wheel['url'] = 'https://example.com/example.whl'
    lock = {'package': [git, registry]}
    if damage:
        with pytest.raises(ValueError, match='Unapproved'):
            dependencies.validate_lock(lock, PROFILE)
    else:
        dependencies.validate_lock(lock, PROFILE)


def test_environment_check_rejects_additional_or_changed_packages(tmp_path, monkeypatch):
    (tmp_path / 'profile.toml').write_text('')
    (tmp_path / 'installed.json').write_text('{"torch": "ppu-version"}')
    monkeypatch.setattr(dependencies, 'installed', lambda: {'torch': 'public-version'})
    monkeypatch.setattr(
        dependencies, 'run', lambda *a, **k: pytest.fail('Drift must fail before uv')
    )
    with pytest.raises(ValueError, match='Installed packages differ'):
        dependencies.check(tmp_path)

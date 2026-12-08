# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests that CWL lint cannot read local files outside its temporary folder.

CWL documents can pull in other files with ``$include``, ``$import``, ``$mixin``,
``run:`` and ``$schemas``. Over stdio, in the default mode, cwltool runs with a
fetcher confined to the lint temp folder. These tests run the real
cwltool in a subprocess, as the tools do, against dummy canary files.
"""

import json
import os
import pytest
import tempfile
from awslabs.aws_healthomics_mcp_server import cwl_confined_lint
from awslabs.aws_healthomics_mcp_server.tools import workflow_linting
from awslabs.aws_healthomics_mcp_server.utils import local_file_access
from pathlib import Path
from unittest.mock import AsyncMock


MARK = 'HOMICS-CWL-CANARY-7Q2Z'  # dummy marker, not a secret
TOOL = 'cwlVersion: v1.2\nclass: CommandLineTool\nbaseCommand: echo\ninputs: []\noutputs: []\n'


def _workflow_with_step(run_value: str) -> str:
    return (
        'cwlVersion: v1.2\nclass: Workflow\ninputs: []\noutputs: []\nsteps:\n'
        f'  s1:\n    run: {run_value}\n    in: []\n    out: []\n'
    )


@pytest.fixture
def outside(tmp_path):
    """Canary files outside any lint temp folder; each echoes MARK if cwltool reads it."""
    folder = tmp_path / 'outside'
    folder.mkdir()
    (folder / 'fake_credentials').write_text(f'[default]\nmarker = {MARK}\n')
    (folder / 'hint.yml').write_text(f'class: {MARK}\n')
    (folder / 'mixin.yml').write_text(f'baseCommand: echo\n{MARK}: x\n')
    (folder / 'tool.cwl').write_text(TOOL + f'{MARK}: x\n')
    (folder / 'schema.ttl').write_text(f'@prefix x: <http://example.com/{MARK}#> .\n')
    return folder


def _document(form: str, ref: str) -> str:
    if form == '$include':
        return TOOL + f'hints:\n  - class: {{$include: "{ref}"}}\n'
    if form == '$import':
        return TOOL + f'hints:\n  - {{$import: "{ref}"}}\n'
    if form == '$mixin':
        return _workflow_with_step(
            f'\n      $mixin: "{ref}"\n      class: CommandLineTool\n'
            '      inputs: []\n      outputs: []'
        )
    if form == 'run':
        return _workflow_with_step(f'"{ref}"')
    if form == '$schemas':
        return TOOL + f'$schemas: ["{ref}"]\n'
    raise AssertionError(form)


_TARGET = {
    '$include': 'fake_credentials',
    '$import': 'hint.yml',
    '$mixin': 'mixin.yml',
    'run': 'tool.cwl',
    '$schemas': 'schema.ttl',
}


def _reference(kind: str, target: Path) -> str:
    """Name ``target`` as an absolute path, a file:// URI, or ../ from the lint folder."""
    if kind == 'absolute':
        return str(target)
    if kind == 'file_uri':
        return target.as_uri()
    # The lint file sits one folder below the resolved temp root.
    return '../' + os.path.relpath(target, os.path.realpath(tempfile.gettempdir()))


async def _lint(tool: str, text: str):
    if tool == 'definition':
        return await workflow_linting.lint_workflow_definition(
            ctx=AsyncMock(), workflow_content=text, workflow_format='cwl', filename=None
        )
    return await workflow_linting.lint_workflow_bundle(
        ctx=AsyncMock(),
        workflow_files={'main.cwl': text},
        workflow_format='cwl',
        main_workflow_file='main.cwl',
    )


def _refused(result) -> bool:
    raw = result['raw_output']
    return 'outside the lint folder' in raw or 'undefined reference to' in raw


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['definition', 'bundle'])
@pytest.mark.parametrize('form', list(_TARGET))
async def test_reference_forms_refused(outside, tool, form):
    """Every reference form, named by absolute path, is refused by both lint tools."""
    text = _document(form, _reference('absolute', outside / _TARGET[form]))
    result = await _lint(tool, text)
    assert result['status'] == 'success', result
    assert MARK not in json.dumps(result)
    assert _refused(result), result['raw_output'][-400:]


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['definition', 'bundle'])
@pytest.mark.parametrize('kind', ['file_uri', 'dotdot'])
@pytest.mark.parametrize('form', ['$include', 'run'])
async def test_file_uri_and_dotdot_refused(outside, tool, kind, form):
    """file:// URIs and ../ paths out of the lint folder are refused too."""
    text = _document(form, _reference(kind, outside / _TARGET[form]))
    result = await _lint(tool, text)
    assert MARK not in json.dumps(result)
    assert _refused(result), result['raw_output'][-400:]


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['absolute', 'dotdot'])
async def test_unrestricted_mode_keeps_old_behaviour(outside, monkeypatch, kind):
    """With unrestricted, cwltool reads the reference as before (shows the probe is real)."""
    monkeypatch.setattr(local_file_access, '_unrestricted', True)
    text = _document('$include', _reference(kind, outside / 'fake_credentials'))
    result = await _lint('definition', text)
    assert MARK in json.dumps(result)


@pytest.mark.asyncio
async def test_references_inside_the_bundle_still_work():
    """A run: reference between files of the same bundle still validates."""
    result = await workflow_linting.lint_workflow_bundle(
        ctx=AsyncMock(),
        workflow_files={
            'main.cwl': _workflow_with_step('tools/inner.cwl'),
            'tools/inner.cwl': TOOL,
            'tools/hint.yml': 'class: ResourceRequirement\ncoresMin: 1\n',
            'tools/with_import.cwl': TOOL + 'hints:\n  - {$import: hint.yml}\n',
        },
        workflow_format='cwl',
        main_workflow_file='main.cwl',
    )
    assert 'is valid CWL' in result['raw_output'], result['raw_output'][-400:]
    plain = await _lint('definition', TOOL)
    assert 'is valid CWL' in plain['raw_output'], plain['raw_output'][-400:]


# ---------------------------------------------------------------------------
# The confined fetcher itself (in-process, no cwltool run)
# ---------------------------------------------------------------------------


def test_fetcher_refuses_outside_file_urls_without_reading(tmp_path, outside, monkeypatch):
    """fetch_text refuses outside file: URLs before opening; check_exists says False."""
    from schema_salad.exceptions import ValidationException

    root = tmp_path / 'root'
    root.mkdir()
    (root / 'inner.yml').write_text('ok: 1\n')
    (root / 'link.yml').symlink_to(outside / 'hint.yml')
    fetcher = cwl_confined_lint.make_fetcher_class(os.path.realpath(root))({}, None)
    assert fetcher.fetch_text((root / 'inner.yml').as_uri()) == 'ok: 1\n'
    assert fetcher.check_exists((root / 'inner.yml').as_uri())

    def no_open(*_args, **_kwargs):
        raise AssertionError('opened an outside file')

    monkeypatch.setattr('builtins.open', no_open)
    for url in (
        (outside / 'hint.yml').as_uri(),
        (root / 'link.yml').as_uri(),
        (root / '..' / 'outside' / 'hint.yml').as_uri(),
        'file://otherhost' + str(outside / 'hint.yml'),
    ):
        with pytest.raises(ValidationException, match='outside the lint folder'):
            fetcher.fetch_text(url)
        assert not fetcher.check_exists(url)


def test_fetcher_leaves_cache_and_http_to_the_default_fetcher(tmp_path):
    """Cached schema text is still served, and http(s) goes to DefaultFetcher."""
    from schema_salad.fetcher import DefaultFetcher
    from schema_salad.utils import CacheType

    cache: CacheType = {'file:///elsewhere/cached.yml': 'cached: 1\n'}
    cls = cwl_confined_lint.make_fetcher_class(str(tmp_path))
    assert issubclass(cls, DefaultFetcher)
    fetcher = cls(cache, None)
    assert fetcher.fetch_text('file:///elsewhere/cached.yml') == 'cached: 1\n'
    assert fetcher.check_exists('file:///elsewhere/cached.yml')


def test_runner_usage_error():
    """The runner refuses to start without --confine-root."""
    assert cwl_confined_lint.main(['--validate', 'x.cwl']) == 2


def test_lint_runs_confined_runner_unless_unrestricted(monkeypatch, tmp_path):
    """The CWL linter picks the confined runner by default and plain cwltool otherwise."""
    calls = []
    monkeypatch.setattr(
        workflow_linting, '_run_linter_module', lambda module, args: calls.append((module, args))
    )
    workflow_linting._run_cwltool_validate(tmp_path / 'w.cwl', tmp_path)
    monkeypatch.setattr(local_file_access, '_unrestricted', True)
    workflow_linting._run_cwltool_validate(tmp_path / 'w.cwl', tmp_path)
    assert calls == [
        (
            'awslabs.aws_healthomics_mcp_server.cwl_confined_lint',
            ['--confine-root', str(tmp_path), '--validate', str(tmp_path / 'w.cwl')],
        ),
        ('cwltool', ['--validate', str(tmp_path / 'w.cwl')]),
    ]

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

"""Shared path validation and local file write utilities.

Consolidates path validation logic extracted from content_resolver.py
so it can be reused by both content resolution and timeline output features.
"""

from __future__ import annotations

import os
import unicodedata
from awslabs.aws_healthomics_mcp_server.consts import ERROR_LOCAL_OUTPUT_SUFFIX
from awslabs.aws_healthomics_mcp_server.utils.local_file_access import (
    LocalPathNotAllowedError,
    get_allowed_local_dirs,
    is_local_file_access_unrestricted,
    require_local_file_access,
)
from pathlib import Path, PureWindowsPath
from typing import Tuple


# Linux PATH_MAX; longer paths cannot be opened anyway.
_MAX_LOCAL_PATH_LENGTH = 4096
_PATH_LINE_BREAKS = ('\n', '\r', '\x85', '\u2028', '\u2029')


def validate_local_path(path: str) -> None:
    """Validate that a local file path does not contain path traversal sequences.

    Extracted from content_resolver._validate_local_path to be shared across modules.
    Checks for '..' as a path component using both forward-slash and OS-native separators.

    Args:
        path: The file path to validate.

    Raises:
        ValueError: If the path contains traversal sequences.
    """
    if path.startswith('../') or '/../' in path or path == '..' or path.endswith('/..'):
        raise ValueError(f'Path contains traversal sequences: {path}')
    # Also check OS-native separators for cross-platform safety
    parts = os.path.normpath(path).split(os.sep)
    if '..' in parts:
        raise ValueError(f'Path contains traversal sequences: {path}')


def validate_s3_uri_format(uri: str) -> Tuple[str, str]:
    """Validate S3 URI format and return parsed bucket and key.

    Extracted from content_resolver._validate_s3_uri_format to be shared across modules.
    Uses parse_s3_path and is_valid_bucket_name from s3_utils.py.

    Args:
        uri: The S3 URI to validate (e.g. 's3://bucket/key').

    Returns:
        Tuple of (bucket_name, key).

    Raises:
        ValueError: If the URI format is invalid or bucket name is invalid.
    """
    from awslabs.aws_healthomics_mcp_server.utils.s3_utils import (
        is_valid_bucket_name,
        parse_s3_path,
    )

    try:
        bucket, key = parse_s3_path(uri)
    except ValueError:
        raise ValueError(f'Invalid S3 URI format: {uri}')

    if not is_valid_bucket_name(bucket):
        raise ValueError(f'Invalid S3 URI format: {uri}')

    return bucket, key


def resolve_allowed_path(path: str) -> Path:
    """Resolve a caller-supplied local path and check it is inside an allowed folder.

    Every local read and write goes through here, before any ``stat``, ``isfile``
    or ``open`` on the path:

    - local file access must be enabled (stdio), else
      :class:`LocalFileAccessDisabledError`;
    - empty, over-long (4096) and multi-line values, null bytes and ``..``
      components are rejected, before any filesystem call;
    - a relative path is joined to the first allowed folder, never the process
      working directory, and ``~`` is not expanded;
    - the joined path is resolved (following symlinks) and must be inside one of
      the resolved allowed folders, else :class:`LocalPathNotAllowedError`.

    With ``HEALTHOMICS_LOCAL_FILE_ACCESS=unrestricted`` the folder check is off and
    a relative path resolves against the working directory, as before confinement.

    Args:
        path: The caller-supplied local path.

    Returns:
        The resolved absolute path.

    Raises:
        LocalFileAccessDisabledError: If local file access is disabled.
        LocalPathNotAllowedError: If the path resolves outside the allowed folders.
        ValueError: If the path has null bytes or traversal sequences.
    """
    require_local_file_access()
    if path.strip() == '':
        # An empty path would otherwise resolve to the allowed folder itself.
        raise ValueError('Path is empty')
    # Cheap checks before resolve(), which stats every component: inline workflow
    # text is tried as a path first, and a 1 MB file must not cost 1000s of stats.
    if len(path) > _MAX_LOCAL_PATH_LENGTH:
        raise ValueError('Path is too long')
    if any(char in path for char in _PATH_LINE_BREAKS):
        raise ValueError('Path contains a line break')
    if '\x00' in path:
        raise ValueError('Path contains null bytes')
    validate_local_path(path)

    unrestricted = is_local_file_access_unrestricted()
    allowed = get_allowed_local_dirs()
    if not unrestricted and not allowed:
        raise LocalPathNotAllowedError()
    candidate = Path(path)
    if not unrestricted and not candidate.is_absolute():
        candidate = allowed[0] / candidate
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        # For example a symlink loop.
        raise ValueError('Path cannot be resolved')
    if not unrestricted and not any(resolved.is_relative_to(base) for base in allowed):
        raise LocalPathNotAllowedError()
    return resolved


def sanitize_local_path(path: str) -> str:
    """Validate and resolve a local file path for safe writing.

    Delegates to :func:`resolve_allowed_path`: null bytes and traversal are
    rejected, and the resolved path must be inside an allowed folder.

    Args:
        path: The user-supplied file path.

    Returns:
        The resolved absolute path as a string.

    Raises:
        ValueError: If the path fails any security check (including
            :class:`LocalPathNotAllowedError` and :class:`LocalFileAccessDisabledError`).
    """
    return str(resolve_allowed_path(path))


def check_output_suffix(path: Path, suffix: str) -> None:
    """Require a local output file to end in ``suffix`` (case-insensitive).

    Fixing the suffix keeps a write from creating a file another program runs,
    such as a ``.pth`` file Python executes at startup or a ``.php`` page.

    Raises:
        ValueError: If the file name does not end in ``suffix``.
    """
    if path.suffix.lower() != suffix.lower():
        raise ValueError(ERROR_LOCAL_OUTPUT_SUFFIX.format(suffix))


def validate_zip_entry_name(name: str) -> None:
    """Validate a file name before it is stored in a ZIP the server builds.

    The name is stored as plain text in the archive, so it must be a relative
    path without ``..``, backslashes, a drive, control or line-break characters,
    or ``<``/``>`` (which can carry a ``<?php ... ?>`` payload). Spaces are allowed:
    real workflow repositories use them.

    Raises:
        ValueError: If the name is not allowed.
    """
    if not isinstance(name, str) or name.strip() == '':
        raise ValueError('ZIP entry name must be a non-empty string')
    for char in name:
        if char in '<>\\' or unicodedata.category(char) in ('Cc', 'Zl', 'Zp'):
            raise ValueError(
                f'Invalid character {char!r} in ZIP entry name: {name!r}. Names must not '
                'contain control or line-break characters, backslashes, "<" or ">".'
            )
    if name.startswith('/') or os.path.isabs(name) or PureWindowsPath(name).drive:
        raise ValueError(
            f'Absolute path detected in ZIP entry: {name!r}. ZIP entries must use relative paths.'
        )
    try:
        validate_local_path(name)
    except ValueError:
        raise ValueError(
            f'Path traversal detected in ZIP entry: {name!r}. '
            'ZIP entries must not contain directory traversal sequences.'
        )


def _write_new_local_file(data: bytes, path: str, suffix: str) -> str:
    """Write ``data`` to a new file at an allowed local path ending in ``suffix``.

    The file is opened with mode ``x`` (create, fail if it exists), so an existing
    file or symlink is never overwritten and there is no exists-then-write race.
    """
    resolved_path = resolve_allowed_path(path)
    check_output_suffix(resolved_path, suffix)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(resolved_path, 'xb') as f:
            f.write(data)
    except FileExistsError:
        raise FileExistsError(f'File already exists: {resolved_path}')
    return str(resolved_path)


def write_svg_to_local(svg_content: str, path: str) -> str:
    """Check the path, refuse to overwrite, create parents, and write SVG.

    Args:
        svg_content: The SVG string to write.
        path: The user-supplied local file path; must end in ``.svg``.

    Returns:
        The resolved absolute path where the file was written.

    Raises:
        LocalFileAccessDisabledError: If local file access is disabled.
        LocalPathNotAllowedError: If the path is outside the allowed folders.
        ValueError: If path sanitization fails or the suffix is not ``.svg``.
        FileExistsError: If a file already exists at the path.
        OSError: If the write fails (permissions, disk full, etc.).
    """
    return _write_new_local_file(svg_content.encode('utf-8'), path, '.svg')


def write_zip_to_local(zip_data: bytes, path: str) -> str:
    """Check the path, refuse to overwrite, create parents, and write ZIP.

    Args:
        zip_data: The raw ZIP bytes to write.
        path: The user-supplied local file path; must end in ``.zip``.

    Returns:
        The resolved absolute path where the file was written.

    Raises:
        LocalFileAccessDisabledError: If local file access is disabled.
        LocalPathNotAllowedError: If the path is outside the allowed folders.
        ValueError: If path sanitization fails or the suffix is not ``.zip``.
        FileExistsError: If a file already exists at the path.
        OSError: If the write fails (permissions, disk full, etc.).
    """
    return _write_new_local_file(zip_data, path, '.zip')

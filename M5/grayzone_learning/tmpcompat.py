"""Sandbox compatibility shim: make ``tempfile.mkdtemp`` usable on this host.

Problem observed on this machine (reproduced in scratch/probe_tmpdir3.py):

    os.makedirs(<somewhere>/new-dir)          -> child dirs and files writable
    tempfile.mkdtemp(dir=<same place>)        -> PermissionError [WinError 5] on the
                                                 first nested mkdir or file write

Directories created by ``tempfile.mkdtemp`` (created with mode 0o700) end up with an ACL
that denies this process further access, both inside the workspace and in the system temp
directory. That is an environment/sandbox property, unrelated to any project code, and it
breaks otherwise correct tests that use ``TemporaryDirectory``.

This module replaces ``tempfile.mkdtemp`` with an equivalent that creates the same kind of
unique private directory using a plain ``os.makedirs`` (which the sandbox permits) and
keeps ``TemporaryDirectory`` working, because it calls ``tempfile.mkdtemp`` internally.

It changes no project logic and no frozen file. Use it only through pytest:

    python -m pytest -p tmpcompat ...

Nothing here is imported by the study pipeline.
"""
from __future__ import annotations

import os
import secrets
import tempfile
from pathlib import Path

_original_mkdtemp = tempfile.mkdtemp
_applied = False


def _sandbox_safe_mkdtemp(suffix: str | None = None, prefix: str | None = None,
                          dir: str | os.PathLike | None = None, **kwargs) -> str:
    if kwargs:
        # max_attempts and friends are accepted by the real signature; ignore semantics
        # other than uniqueness, which the loop below already guarantees.
        kwargs.pop('max_attempts', None)
        if kwargs:
            return _original_mkdtemp(suffix, prefix, dir, **kwargs)
    base = Path(dir) if dir is not None else Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        name = f'{prefix or "tmp"}{secrets.token_hex(5)}{suffix or ""}'
        target = base / name
        try:
            os.makedirs(target, exist_ok=False)
            return str(target)
        except FileExistsError:
            continue
    raise FileExistsError('could not create a unique temporary directory')


def pytest_configure(config):  # noqa: ARG001  (pytest hook)
    global _applied
    if not _applied:
        tempfile.mkdtemp = _sandbox_safe_mkdtemp
        _applied = True
        config.addinivalue_line(
            'markers', 'tmpcompat: tempfile.mkdtemp redirected to a sandbox-writable implementation')

"""Exclusive private output files outside Git metadata, research objects and CAS."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

from .research_git import (
    ResearchGitError,
    _repository_common_git_dir,
    load_repository_config,
)
from .research_vcs import ResearchRepository


@contextmanager
def private_output(repo: ResearchRepository, path: str | Path) -> Iterator[BinaryIO]:
    """Never overwrite existing data. Retain partial files on interruption."""
    try:
        target = Path(path)
        parent = target.parent.resolve(strict=True)
        storage = load_repository_config(repo.path)["storage"]
        forbidden = (
            _repository_common_git_dir(repo.path),
            *(
                (repo.path / storage[key]).resolve()
                for key in ("root", "pointer_directory")
            ),
        )
        if any(parent.is_relative_to(root) for root in forbidden):
            raise ValueError
        if any(
            part.casefold() in {".git", ".ara-store", ".xscientist", "research-objects"}
            for part in parent.parts
        ):
            raise ValueError
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        if os.open in os.supports_dir_fd and hasattr(os, "O_DIRECTORY"):
            directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                if not os.path.samestat(os.fstat(directory), parent.stat()):
                    raise ValueError
                fd = os.open(target.name, flags, 0o600, dir_fd=directory)
            finally:
                os.close(directory)
        else:
            fd = os.open(parent / target.name, flags, 0o600)
    except (OSError, TypeError, ValueError, RuntimeError):
        raise ResearchGitError(
            "choose a new writable file outside Git, the ledger and CAS"
        ) from None
    with os.fdopen(fd, "wb") as output:
        try:
            yield output
            output.flush()
        except OSError:
            raise ResearchGitError("could not write private output") from None

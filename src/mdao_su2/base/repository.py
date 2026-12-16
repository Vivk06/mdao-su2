"""Repo-root and case paths, computed once, and the checkout's git state. REPO = checkout root (this file is <REPO>/src/mdao_su2/base/repository.py)."""

import functools
import os
import subprocess

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

CASES = os.path.join(REPO, "cases")


def case_dir(name):
    """Absolute path to ``cases/<name>``. No default — caller must specify."""
    return os.path.join(CASES, name)


@functools.cache
def git_head(repo):
    """``(HEAD sha, dirty)`` of ``repo``, asked once per process: the run.toml
    provenance and the console banner report the same state.
    """

    def git(*args):
        return subprocess.run(("git", "-C", repo) + args, capture_output=True, text=True, timeout=10)

    try:
        head = git("rev-parse", "HEAD")
        if head.returncode:
            return "unknown", None
        return head.stdout.strip(), bool(git("status", "--porcelain").stdout.strip())
    except OSError, subprocess.SubprocessError:
        return "unknown", None


__all__ = ["REPO", "CASES", "case_dir", "git_head"]

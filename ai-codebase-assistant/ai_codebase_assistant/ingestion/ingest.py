from __future__ import annotations

import os
import shutil
from typing import Optional
from git import Repo


class RepoIngestor:
    """Clone a GitHub repository locally and return the local path.

    - Clones into `repos/<owner_repo>` within project root.
    - Skips cloning if already present.
    """

    def __init__(self, repos_dir: str) -> None:
        self.repos_dir = repos_dir
        os.makedirs(self.repos_dir, exist_ok=True)

    def _repo_folder(self, repo_url: str) -> str:
        name = repo_url.rstrip("/\n ").split("/")[-1]
        owner = repo_url.rstrip("/\n ").split("/")[-2]
        folder = f"{owner}_{name}"
        return os.path.join(self.repos_dir, folder)

    def clone_repo(self, repo_url: str, force: bool = False) -> str:
        """Clone the repo and return the local path."""
        dst = self._repo_folder(repo_url)
        if os.path.exists(dst):
            if force:
                shutil.rmtree(dst)
            else:
                return dst
        Repo.clone_from(repo_url, dst)
        return dst

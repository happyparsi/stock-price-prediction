#!/usr/bin/env python3
"""
GitHub publishing automation.

Initialises a git repository, commits all project files, creates a
remote repository via the GitHub API, and pushes the code.

Usage
-----
export GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx   # Linux/macOS
set GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx       # Windows CMD

python scripts/publish_to_github.py
python scripts/publish_to_github.py --repo my-stock-prediction --private
python scripts/publish_to_github.py --dry_run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.logger import log


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _run(cmd: list, cwd: Path = None, check: bool = True) -> subprocess.CompletedProcess:
    log.info(f"  $ {' '.join(str(c) for c in cmd)}")
    return subprocess.run(cmd, cwd=str(cwd or Path.cwd()), check=check,
                          capture_output=True, text=True)


def _git_configured() -> bool:
    """Check if git user.name and user.email are set."""
    try:
        name = _run(["git", "config", "user.name"], check=False).stdout.strip()
        email = _run(["git", "config", "user.email"], check=False).stdout.strip()
        return bool(name and email)
    except Exception:
        return False


def _repo_exists_on_github(token: str, username: str, repo_name: str) -> bool:
    import requests
    r = requests.get(
        f"https://api.github.com/repos/{username}/{repo_name}",
        headers={"Authorization": f"token {token}"},
    )
    return r.status_code == 200


def _get_github_username(token: str) -> str:
    import requests
    r = requests.get(
        "https://api.github.com/user",
        headers={"Authorization": f"token {token}"},
    )
    r.raise_for_status()
    return r.json()["login"]


def _create_github_repo(token: str, repo_name: str, private: bool, description: str) -> str:
    """Create a GitHub repository and return its clone URL."""
    import requests
    payload = {
        "name": repo_name,
        "description": description,
        "private": private,
        "auto_init": False,
    }
    r = requests.post(
        "https://api.github.com/user/repos",
        json=payload,
        headers={"Authorization": f"token {token}"},
    )
    if r.status_code == 422:
        log.warning("Repository already exists on GitHub.")
        username = _get_github_username(token)
        return f"https://github.com/{username}/{repo_name}.git"
    r.raise_for_status()
    return r.json()["clone_url"]


# ──────────────────────────────────────────────────────────────────────
# Main publishing function
# ──────────────────────────────────────────────────────────────────────

def publish(
    repo_name: str,
    private: bool,
    description: str,
    dry_run: bool,
    commit_message: str,
) -> None:
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        log.error(
            "GITHUB_TOKEN environment variable not set.\n"
            "  Linux/macOS: export GITHUB_TOKEN=ghp_xxxx\n"
            "  Windows CMD: set GITHUB_TOKEN=ghp_xxxx"
        )
        sys.exit(1)

    project_root = Path(__file__).resolve().parent.parent

    log.info("=" * 55)
    log.info("  Stock Price Prediction — GitHub Publisher")
    log.info("=" * 55)
    log.info(f"  Repository : {repo_name}")
    log.info(f"  Private    : {private}")
    log.info(f"  Dry run    : {dry_run}")
    log.info(f"  Root dir   : {project_root}")

    if dry_run:
        log.info("\n[DRY RUN] Steps that would be executed:")
        log.info("  1. git init")
        log.info("  2. git add .")
        log.info(f"  3. git commit -m '{commit_message}'")
        log.info(f"  4. Create GitHub repo '{repo_name}'")
        log.info("  5. git remote add origin <url>")
        log.info("  6. git push -u origin main")
        return

    # ── Step 1: Get GitHub username ──────────────────────────────────
    try:
        username = _get_github_username(token)
        log.info(f"  GitHub user: {username}")
    except Exception as e:
        log.error(f"GitHub authentication failed: {e}")
        sys.exit(1)

    # ── Step 2: Initialise git ────────────────────────────────────────
    git_dir = project_root / ".git"
    if not git_dir.exists():
        log.info("\nInitialising git repository …")
        _run(["git", "init"], cwd=project_root)
        _run(["git", "checkout", "-b", "main"], cwd=project_root)
    else:
        log.info("Git repository already initialised.")

    # Configure git identity if not set
    if not _git_configured():
        _run(["git", "config", "user.name", username], cwd=project_root)
        _run(["git", "config", "user.email", f"{username}@users.noreply.github.com"],
             cwd=project_root)

    # ── Step 3: Stage and commit ──────────────────────────────────────
    log.info("Staging files …")
    _run(["git", "add", "."], cwd=project_root)

    # Check if there's anything to commit
    status = _run(["git", "status", "--porcelain"], cwd=project_root, check=False)
    if not status.stdout.strip():
        log.info("Nothing to commit — working tree clean.")
    else:
        log.info(f"Committing: '{commit_message}' …")
        _run(["git", "commit", "-m", commit_message], cwd=project_root)

    # ── Step 4: Create remote repo ────────────────────────────────────
    if _repo_exists_on_github(token, username, repo_name):
        log.info(f"GitHub repo '{repo_name}' already exists; skipping creation.")
        clone_url = f"https://github.com/{username}/{repo_name}.git"
    else:
        log.info(f"Creating GitHub repository '{repo_name}' …")
        clone_url = _create_github_repo(token, repo_name, private, description)
        log.info(f"Repository created: {clone_url}")

    # Authenticated URL for pushing
    auth_url = clone_url.replace(
        "https://", f"https://{username}:{token}@"
    )

    # ── Step 5: Set remote ────────────────────────────────────────────
    remotes = _run(["git", "remote"], cwd=project_root, check=False).stdout.strip()
    if "origin" in remotes.split():
        log.info("Updating remote 'origin' …")
        _run(["git", "remote", "set-url", "origin", auth_url], cwd=project_root)
    else:
        log.info("Adding remote 'origin' …")
        _run(["git", "remote", "add", "origin", auth_url], cwd=project_root)

    # ── Step 6: Push ─────────────────────────────────────────────────
    log.info("Pushing to GitHub …")
    result = _run(
        ["git", "push", "-u", "origin", "main", "--force"],
        cwd=project_root, check=False,
    )
    if result.returncode == 0:
        log.info(f"\n✅ Successfully published to:")
        log.info(f"   https://github.com/{username}/{repo_name}")
    else:
        log.error(f"Push failed:\n{result.stderr}")
        sys.exit(1)


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publish the project to GitHub automatically."
    )
    parser.add_argument(
        "--repo", default="stock-price-prediction",
        help="GitHub repository name (default: stock-price-prediction)",
    )
    parser.add_argument(
        "--private", action="store_true",
        help="Create a private repository",
    )
    parser.add_argument(
        "--description",
        default=(
            "Research-grade Stock Price Prediction with ML/DL "
            "(LSTM, GRU, Transformer, XGBoost, LightGBM, CatBoost)"
        ),
        help="Repository description",
    )
    parser.add_argument(
        "--message",
        default="Initial commit: Stock Price Prediction project",
        help="Git commit message",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print actions without executing",
    )
    args = parser.parse_args()

    publish(
        repo_name=args.repo,
        private=args.private,
        description=args.description,
        dry_run=args.dry_run,
        commit_message=args.message,
    )


if __name__ == "__main__":
    main()

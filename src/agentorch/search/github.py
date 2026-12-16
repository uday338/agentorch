"""Clone a GitHub repository so it can be indexed and searched locally.

Why clone instead of calling the GitHub API for every file? Indexing reads EVERY file; one
`git clone --depth 1` is a single fast download, and searching afterwards is free and offline.
The GitHub MCP server (see mcp/) is for the live parts: issues, pull requests, comments.
"""

import asyncio
import re
from pathlib import Path

GITHUB_URL = re.compile(
    r"^https://github\.com/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))"
    r"/(?P<name>[A-Za-z0-9._][A-Za-z0-9._-]{0,99}?)(?:\.git)?/?$"  # no leading "-"
)


class CloneError(Exception):
    pass


def parse_github_url(url: str) -> tuple[str, str]:
    """https://github.com/owner/name(.git) -> (owner, name). Anything else is refused:
    the URL ends up in a git command, so it must be exactly what we expect."""
    match = GITHUB_URL.match(url.strip())
    if match is None or match["name"] in (".", ".."):
        raise CloneError(
            f"not a GitHub repository URL: {url} (expected https://github.com/owner/name)"
        )
    return match["owner"], match["name"]


def repo_folder(repos_dir: Path, url: str) -> Path:
    owner, name = parse_github_url(url)
    return repos_dir / f"{owner}__{name}"


async def clone_repo(url: str, repos_dir: Path, time_limit: float = 600) -> Path:
    """Shallow-clone the repo into repos_dir/owner__name (or update it if it is already there)."""
    owner, name = parse_github_url(url)
    dest = repo_folder(repos_dir, url)
    clean_url = f"https://github.com/{owner}/{name}.git"

    def prepare() -> bool:  # file-system calls block, so they run in a thread
        repos_dir.mkdir(parents=True, exist_ok=True)
        return (dest / ".git").is_dir()

    if await asyncio.to_thread(prepare):
        args = ["git", "-C", str(dest), "pull", "--ff-only", "--depth", "1"]
    else:
        # exec, not shell: the URL is one argument and can never become a second command.
        # "--" ends the options, so even a strange name can't be read as a git flag.
        args = ["git", "clone", "--depth", "1", "--", clean_url, str(dest)]
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), time_limit)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        raise CloneError(f"git timed out after {time_limit} seconds") from None
    if proc.returncode != 0:
        raise CloneError(f"git failed: {output.decode('utf-8', errors='replace')[-1000:]}")
    return dest

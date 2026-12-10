"""Find the rules of the course games and import them.

The games are separate repositories (`tictactoe-rl`, `si2-battleship`, `si2-connect-four`, `flappy-bird`,
`si2-frogger`), each with a framework-free rules module that its aigf server also uses. This loader imports that
module, so the notebooks train on exactly the rules the viewer shows. Where the repository is searched, in order:
`$FAA_GAMES/<repo>`, `~/git/<repo>`, `./games/<repo>`; a missing one is cloned into `./games/` (git, public repos).
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

GITHUB = "https://github.com/mariolpantunes"
RULES = {  # repo -> path of the framework-free rules module
    "tictactoe-rl": "src/rules.py",
    "si2-connect-four": "backend/rules.py",
    "si2-battleship": "backend/rules.py",
    "flappy-bird": "game/backend/logic.py",
    "si2-frogger": "server/logic.py",
}
EXTRA = {"tictactoe-rl": {"minmax": "src/minMaxAgent.py"}}


def repo_dir(repo: str) -> Path:
    """Folder of a game repository (cloned into ./games when it is nowhere else)."""
    candidates = [Path(p) / repo for p in (os.environ.get("FAA_GAMES"),) if p]
    candidates += [Path.home() / "git" / repo, Path("games") / repo]
    for path in candidates:
        if (path / RULES[repo]).exists():
            return path
    target = Path("games") / repo
    target.parent.mkdir(exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", f"{GITHUB}/{repo}.git", str(target)], check=True)
    return target


def load(repo: str, which: str = "rules") -> ModuleType:
    """Import the rules module of `repo` (`which="rules"`) or an extra one (`EXTRA`) under a private name."""
    rel = RULES[repo] if which == "rules" else EXTRA[repo][which]
    name = f"faa_game_{repo.replace('-', '_')}_{which}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, repo_dir(repo) / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

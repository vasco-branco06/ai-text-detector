import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def shared_root() -> Path:
    try:
        common = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return REPO
    return Path(common).parent


ROOT = shared_root()
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
VAULT = ROOT / "vault"
ARTIFACTS = ROOT / "artifacts"
RUNS = ROOT / "runs"

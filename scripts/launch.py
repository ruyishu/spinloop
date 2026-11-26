"""Start a driver in its own session so a dropped shell or closed notebook cannot kill it.

Run through the notebook channel, every child inherits the kernel's process group; the
kernel kills the group when a cell is interrupted. ``start_new_session=True`` detaches the
driver, which then survives until it finishes or is killed explicitly.
"""
import argparse
import subprocess
from pathlib import Path

from common import LOGS, PYTHON, REPO, environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", help="Log stem; defaults to the script name (give it before the script)")
    parser.add_argument("script", help="Driver under scripts/, for example run_core.py")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    name = args.name or Path(args.script).stem
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    stream = log.open("w", encoding="utf-8")
    command = [PYTHON, str(REPO / "scripts" / args.script), *args.args]
    process = subprocess.Popen(command, cwd=str(REPO), env=environment(), stdout=stream,
                               stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               start_new_session=True)
    print(f"LAUNCHED pid={process.pid} log={log}")


if __name__ == "__main__":
    main()

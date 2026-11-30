"""Manage native runtime and development locks for Python 3.11."""
import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def target():
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    return f"{system}-{arch}-py311"


def run(module, *args, env=None):
    subprocess.run([sys.executable, "-m", module, *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def compile_lock(lock, dev):
    lock.parent.mkdir(parents=True, exist_ok=True)
    runtime = lock.with_name("requirements.txt")
    if dev and not runtime.exists():
        compile_lock(runtime, False)
    source = "requirements-dev.in" if dev else "requirements.in"
    task = "deps-compile-dev" if dev else "deps-compile"
    constraint = ["-c", runtime.relative_to(ROOT)] if dev else []
    with TemporaryDirectory(dir=lock.parent) as temporary:
        output = Path(temporary) / lock.name
        if lock.exists():
            output.write_bytes(lock.read_bytes())
        run("piptools", "compile", "--strip-extras", "--no-emit-index-url",
            "--no-emit-trusted-host", "--resolver=backtracking", *constraint,
            "-o", output, source, env={**os.environ, "CUSTOM_COMPILE_COMMAND":
            f"python scripts/dependencies.py {task}  # {target()}"})
        os.replace(output, lock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("install", "install-dev", "deps-compile",
                                        "deps-compile-dev", "deps-sync", "deps-sync-dev"))
    task = parser.parse_args().task
    if sys.version_info[:2] != (3, 11):
        parser.error("Activate a Python 3.11 environment.")
    dev = task.endswith("-dev")
    lock = ROOT / "requirements" / target() / ("requirements-dev.txt" if dev else "requirements.txt")
    if task.startswith("deps-compile"):
        run("pip", "install", "pip-tools>=7")
        compile_lock(lock, dev)
        return
    if not lock.is_file():
        parser.error(f"Missing {lock.relative_to(ROOT)}. Run deps-compile{'-dev' if dev else ''} "
                     "on this machine, or use the complete ZIP from GitHub Releases.")
    if task.startswith("deps-sync"):
        run("pip", "install", "pip-tools>=7")
        run("piptools", "sync", lock)
    else:
        run("pip", "install", "-r", lock)
    run("pip", "install", "--no-deps", "-e", ".")


if __name__ == "__main__":
    main()

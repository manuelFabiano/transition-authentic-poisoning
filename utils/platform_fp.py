"""Platform fingerprint stored in the metadata of every generated dataset.

The transition-authenticity claim is checked by replaying the stored tuples through the simulator and
requiring bit-exact equality, which is only meaningful relative to a reference simulator: the same
mujoco210 build on a different libc reproduces the observations to a few ulp but not bit-exactly. So
each dataset carries the fingerprint of the machine that produced it, and "verified exact" is always a
statement about that machine.

Cheap and dependency-free: everything here comes from the standard library plus the versions of the
packages already imported by the generators."""
import os
import platform
import socket
import sys


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _version(module: str) -> str:
    try:
        return __import__(module).__version__
    except Exception:
        return "unavailable"


def platform_fingerprint() -> dict:
    """Identify the reference simulator: host, libc, CPU, kernel and the numerical stack."""
    libc, libc_ver = platform.libc_ver()
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "kernel": platform.release(),
        "libc": f"{libc} {libc_ver}".strip(),
        "cpu": _cpu_model(),
        "python": sys.version.split()[0],
        "numpy": _version("numpy"),
        "gym": _version("gym"),
        "mujoco_py": _version("mujoco_py"),
        "mujoco_path": os.environ.get("MUJOCO_PY_MUJOCO_PATH")
        or str(os.path.join(os.path.expanduser("~"), ".mujoco", "mujoco210")),
        "torch": _version("torch"),
    }

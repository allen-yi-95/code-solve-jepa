"""Copy only verified robot assets. Never write, link or execute anything in the source."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "canonical/robot-stock"
DEFAULT = ROOT.parent / "third_party/franka_emika_panda"


def assets():
    return json.loads((ROOT / "assets.json").read_text())


def validate():
    if TARGET.is_symlink() or TARGET.resolve() != TARGET:
        raise ValueError("asset symlink")
    hashes = {}
    for path in TARGET.rglob("*"):
        if path.is_symlink() or path.stat().st_mode & 0o222:
            raise ValueError(f"linked or writable asset: {path}")
        if path.is_file():
            if path.stat().st_nlink != 1:
                raise ValueError(f"hardlink: {path}")
            hashes[str(path.relative_to(TARGET))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    if hashes != assets():
        raise ValueError("asset inventory or SHA256 mismatch")


if __name__ == "__main__":
    if not TARGET.exists():
        src = Path(os.environ.get("ROBOT_STOCK", DEFAULT))
        for name, digest in assets().items():
            dest = TARGET / name
            if not dest.resolve().is_relative_to(TARGET):
                raise ValueError(name)
            data = (src / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as f:
                f.write(data)
            dest.chmod(0o444)
        for path in TARGET.rglob("*"):
            if path.is_dir():
                path.chmod(0o555)
        TARGET.chmod(0o555)
    validate()
    print(len(assets()), "read-only assets verified")

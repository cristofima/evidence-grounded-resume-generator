from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from pathlib import Path


def _fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    paths = [root / "pyproject.toml", root / "uv.lock", Path(__file__).resolve()]
    paths.extend(
        path
        for path in (root / "src").rglob("*")
        if path.is_file() and path.suffix != ".pyc"
    )
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    build = root / "infra" / "build"
    build.mkdir(parents=True, exist_ok=True)
    fingerprint = _fingerprint(root)
    target = build / f"lambda-{fingerprint}"
    completion = build / f"{target.name}.complete"
    asset_pointer = build / "lambda-asset.json"
    if target.is_symlink():
        raise RuntimeError(f"Refusing to use symlink: {target}")
    if target.exists() and not completion.is_file():
        target = build / f"lambda-{fingerprint}-{uuid.uuid4().hex[:8]}"
        completion = build / f"{target.name}.complete"
    if completion.is_file() and target.is_dir():
        asset_pointer.write_text(json.dumps({"directory": target.name}), encoding="utf-8")
        print(f"Reusing packaged Lambda code at {target}")
        return
    target.mkdir(parents=True)
    requirements = build / "requirements.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--locked",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "requirements-txt",
            "--output-file",
            str(requirements),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--target",
            str(target),
            "--python-platform",
            "x86_64-manylinux2014",
            "--python-version",
            "3.11",
            "--only-binary",
            ":all:",
            "-r",
            str(requirements),
        ],
        cwd=root,
        check=True,
    )
    subprocess.run(
        ["uv", "pip", "install", "--target", str(target), "--no-deps", "."],
        cwd=root,
        check=True,
    )
    completion.write_text("complete\n", encoding="utf-8")
    asset_pointer.write_text(json.dumps({"directory": target.name}), encoding="utf-8")
    print(f"Packaged Lambda code in {target}")


if __name__ == "__main__":
    main()

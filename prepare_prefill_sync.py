"""Export server-side prefill changes for compare_python_trees.py apply-records.

Place this file and local.json together outside verl_omni_ext, then run
python prepare_prefill_sync.py --root ./verl_omni_ext
Only the standard library is required. No project code is imported.
"""

import argparse
import base64
import hashlib
import json
import os
import stat
import tempfile
import uuid
from pathlib import Path


FORMAT = "python-shell-source-sha256-v1"
SKIP = {".git", ".ipynb_checkpoints", ".pytest_cache", "__pycache__", "test", "tests"}
SKIP_PATHS = {"data/_vendor", "gates"}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fail(error):
    raise error


def check_path(path):
    attrs = getattr(path.lstat(), "st_file_attributes", 0)
    if path.is_symlink() or attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        raise ValueError(f"Refusing to follow a link: {path}")


def snapshot(root):
    if not (root / "features" / "fullduplex").is_dir() or not (root / "__init__.py").is_file():
        raise ValueError(f"Expected the verl_omni_ext package directory: {root}")
    files = {}
    for directory, dirs, names in os.walk(root, onerror=fail, followlinks=False):
        folder = Path(directory)
        dirs[:] = [d for d in dirs if d.casefold() not in SKIP
                   and (folder / d).relative_to(root).as_posix().casefold() not in SKIP_PATHS]
        for d in dirs:
            check_path(folder / d)
        for name in names:
            path = folder / name
            stem = path.stem.casefold()
            if (path.suffix not in (".py", ".sh") or stem in ("test", "conftest")
                    or stem.startswith("test_") or stem.endswith("_test")):
                continue
            check_path(path)
            if not path.is_file():
                raise ValueError(f"Expected a regular file: {path}")
            data = path.read_bytes()
            files[path.relative_to(root).as_posix()] = {"bytes": len(data), "sha256": digest(data)}
    return dict(sorted(files.items()))


def compare(server, local):
    shared = server.keys() & local.keys()
    changed = [{"path": p, "a": server[p], "b": local[p]} for p in sorted(shared) if server[p] != local[p]]
    added = sorted(server.keys() - local.keys())
    kept = sorted(local.keys() - server.keys())
    counts = dict(a=len(server), b=len(local), same=len(shared) - len(changed),
                  changed=len(changed), only_a=len(added), only_b=len(kept))
    return dict(source_format=FORMAT, identical=not (changed or added or kept),
                a={"root": "server"}, b={"root": "local"}, counts=counts,
                local_sha256=digest(canonical(local)), server_sha256=digest(canonical(server)),
                changed=changed, only_a=added, only_b=kept, only_a_records={p: server[p] for p in added})


def record(path, name, expected, run_id, index, total):
    check_path(path)
    data = path.read_bytes()
    if digest(data) != expected["sha256"] or len(data) != expected["bytes"]:
        raise ValueError(f"Source changed during export: {path}")
    try:
        encoding, content = "utf-8", data.decode("utf-8")
    except UnicodeDecodeError:
        encoding, content = "base64", base64.b64encode(data).decode("ascii")
    row = dict(file_id=index, path=name, encoding=encoding, content=content,
               mode=path.stat().st_mode & 0o777, file_sha256=expected["sha256"],
               export=run_id, files=total, scope="py_sh")
    row["record_sha256"] = digest(canonical(row))
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    for char in ("\u0085", "\u2028", "\u2029"):
        line = line.replace(char, f"\\u{ord(char):04x}")
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("verl_omni_ext"))
    parser.add_argument("--local", type=Path, default=Path(__file__).with_name("local.json"))
    parser.add_argument("--batch-size", type=int, default=20, help="Number of whole files per batch")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    root = args.root.resolve(strict=True)
    if root == Path.cwd() or root in Path.cwd().parents:
        parser.error("Run outside the source package, for example from its parent directory")
    baseline = json.loads(args.local.read_text(encoding="utf-8-sig"))
    if baseline.get("format") != FORMAT or not baseline.get("files"):
        parser.error("Expected a nonempty .py/.sh manifest in local.json")
    server = snapshot(root)
    diff = compare(server, baseline["files"])
    names = sorted(diff["only_a"] + [row["path"] for row in diff["changed"]])
    run_id = uuid.uuid4().hex
    print("server={a} local={b} same={same} changed={changed} server_only={only_a} local_only={only_b}".format(
        **diff["counts"]))
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        (stage / "diff.json").write_bytes((json.dumps(diff, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        for batch, start in enumerate(range(0, len(names), args.batch_size), 1):
            lines = [record(root / p, p, server[p], run_id, i, len(names))
                     for i, p in enumerate(names[start:start + args.batch_size], start + 1)]
            (stage / f"batch{batch:02d}.json").write_bytes(("[\n" + ",\n".join(lines) + "\n]\n").encode("utf-8"))
        if snapshot(root) != server:
            raise ValueError("Server sources changed during export. Run again with a stable checkout.")
        out = Path.cwd() / f"prefill_diff_{run_id[:12]}"
        stage.rename(out)
    print(f"Exported {len(names)} changed or new files. Local-only files are listed in diff.json and retained.")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()

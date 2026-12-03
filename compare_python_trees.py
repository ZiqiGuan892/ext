#!/usr/bin/env python3
"""Compare Python source bytes across hosts without importing or compiling code.

Works in Windows PowerShell/CMD and Linux. Run inside each Huanyu directory:
On A: python ./compare_python_trees.py snapshot --output ./huanyu_A.json
On B: python ./compare_python_trees.py compare --a ./huanyu_A.json --json ./diff.json
Offline: python ./compare_python_trees.py compare --a ./huanyu_A.json --b ./huanyu_B.json

For a whole verl_omni_ext tree (Python and shell, all subdirectories):
On duplex: python compare_python_trees.py snapshot --include-shell --root /path/to/verl_omni_ext --output duplex.json
On simplex: python compare_python_trees.py compare --a duplex.json --root ./verl_omni_ext --json ext_diff.json
The compare command uses the scope stored in the first manifest. Paths marked
ONLY_A are duplex-only; ONLY_B are simplex-only. LF/CRLF differences count.

The default source root is ./ (the current working directory, not the script's
directory). Use --root to scan a different directory explicitly.

Default snapshots recursively include .py files, including tests, but ignore Jupyter's
.ipynb_checkpoints directories. Comments,
whitespace and line endings count as changes; .pyc and other types are excluded. Paths are
relative to each root, so installation paths and mtimes need not match. Directory
symlinks are rejected to avoid silently omitting subtrees; file symlinks are read
as their target contents. Keep source trees unchanged while taking snapshots.

To synchronize Python sources (excluding tests/ and .ipynb_checkpoints/):
On A: python ./compare_python_trees.py pack --output ../huanyu_A_sync.json
On B: python ./compare_python_trees.py sync --bundle ../huanyu_A_sync.json --delete-extra
Apply: append --apply to the B command. Without --apply, sync only prints a plan.
The bundle is a single UTF-8 JSON document (.json or .txt). It contains the source
text and SHA-256 records; non-UTF-8 source bytes are stored as Base64. Original
source encodings and LF/CRLF endings are preserved exactly when synchronized.
Before applying, all overwritten/deleted files are backed up to a JSON file in the
root's sibling <root-name>.sync_backups directory. Without --delete-extra, B-only
Python files are retained. Other file types, tests/ and .ipynb_checkpoints/ are untouched.
Copy the JSON/TXT from A to B yourself. A hash manifest alone cannot restore sources.

For incremental copy/paste of only changed files:
On A: python ./compare_python_trees.py pack-diff --diff ../huanyu_diff.json --output ../changes.json
Or:   python ./compare_python_trees.py pack-diff --against ../huanyu_B.json --output ../changes.json
Each top-level filename maps to its own hash, size, encoding and complete content.
Copy any complete entries into a new JSON object and save it as batch_01.json on B.
On B: python ./compare_python_trees.py sync-part --bundle ./batch_01.json
Append --apply to write this batch. Unlisted files are always kept; partial sync
does not accept --delete-extra. Reapplying an identical batch is a no-op.

To transfer a complete verl_omni_ext directory (all regular file types except tests):
On duplex, from the project root: python compare_python_trees.py pack-ext
Copy ext_batches/batch_*.json to ./ext_batches/ on the receiving host.
On simplex: python compare_python_trees.py unpack-ext
This creates ./verl_omni_ext_duplex. batch_0000.json is the generated index.
Use --help on either command to change paths or the number of files per batch.

For clipboard-limited .txt/.json/.jsonl/.py/.sh transfers, run scripts/pack_ext_records.py on the source.
Copy any complete record lines from ext_all.json into batch01.json on the receiver.
On the receiver: python compare_python_trees.py apply-records batch01.json
Or pipe selected complete record lines to "apply-records -". Each new record
contains a whole file, and legacy fragment records are also accepted. Progress is saved beside the output
tree in <output>.parts.sqlite3. The default output is ./huanyu_rl_share.
Continue using the same output for all batches from one export.

Keep both source trees unchanged during pack/sync. These commands never import
or execute the files being synchronized; they do not update installed package
metadata or code already loaded in running workers. SHA-256 detects corruption,
not the identity of the sender: only apply bundles from your trusted A host.

Exit codes: 0 = success / sync preview, 1 = compare differences, 2 = error.
Requires Python 3.10+; standard library only.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import socket
import stat
import sqlite3
import zlib
import sys
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


FORMAT = "python-source-sha256-v1"
PY_SH_FORMAT = "python-shell-source-sha256-v1"
SUFFIXES = {FORMAT: (".py",), PY_SH_FORMAT: (".py", ".sh")}
RECORD_SUFFIXES = (".txt", ".json", ".jsonl", ".py", ".sh")
SYNC_FORMAT = "python-source-sync-json-v1"
SYNC_EXCLUDED_DIRS = ("tests", ".ipynb_checkpoints")


def _walk_error(error):
    raise error


def _is_link(path):
    attrs = getattr(path.lstat(), "st_file_attributes", 0)
    return path.is_symlink() or bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def snapshot(root, *, exclude_tests=False, reject_links=False, source_format=FORMAT):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"不是目录: {root}")
    files = {}
    for directory, subdirs, names in os.walk(root, onerror=_walk_error, followlinks=False):
        subdirs[:] = [name for name in subdirs
                      if (source_format == PY_SH_FORMAT or name.casefold() != ".ipynb_checkpoints")
                      and (not exclude_tests or name.casefold() != "tests")]
        for name in subdirs:
            path = Path(directory) / name
            if _is_link(path):
                raise ValueError(f"目录符号链接未扫描，为避免漏报而停止: {path}")
        for name in sorted(names):
            if not name.endswith(SUFFIXES[source_format]):
                continue
            path = Path(directory) / name
            if not path.is_file() or (reject_links and _is_link(path)):
                raise ValueError(f"需要可读的普通文件: {path}")
            digest = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    size += len(chunk)
                after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or size != after.st_size:
                raise ValueError(f"计算哈希期间文件发生变化，请重新生成清单: {path}")
            files[path.relative_to(root).as_posix()] = {"sha256": digest.hexdigest(), "bytes": size}
    return {
        "format": source_format,
        "host": socket.gethostname(),
        "root": str(root),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": dict(sorted(files.items())),
    }


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"清单中存在重复键: {key}")
        result[key] = value
    return result


def load_manifest(path, *, formats=(FORMAT,)):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    return _validate_manifest(data, path, formats=formats)


def _validate_manifest(data, label, *, formats=(FORMAT,)):
    if not isinstance(data, dict) or data.get("format") not in formats or not isinstance(data.get("files"), dict):
        raise ValueError(f"不是本工具生成的 SHA-256 清单: {label}")
    for name, record in data["files"].items():
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or "\\" in name
            or relative.as_posix() != name
            or not relative.name.endswith(SUFFIXES[data["format"]])
        ):
            raise ValueError(f"清单中的相对路径无效: {name!r}")
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", record["sha256"]) is None
            or type(record.get("bytes")) is not int
            or record["bytes"] < 0
        ):
            raise ValueError(f"清单中的哈希或文件大小无效: {name}")
    return data


def _portable_paths(names, *, directories=(), excluded=(*SYNC_EXCLUDED_DIRS, ".git")):
    """Reject paths that cannot be safely represented on both Linux and Windows."""
    seen = {}
    reserved = {"CON", "PRN", "AUX", "NUL", "CLOCK$"}
    reserved.update(f"{prefix}{i}" for prefix in ("COM", "LPT") for i in "123456789¹²³")
    names = set(names)
    directories = set(directories)
    if names & directories:
        raise ValueError("文件与目录路径冲突")
    for name in sorted(names | directories):
        relative = PurePosixPath(name)
        if not relative.parts or relative.is_absolute() or relative.as_posix() != name:
            raise ValueError(f"不支持的相对路径: {name!r}")
        parts = relative.parts
        for i, part in enumerate(parts):
            if (
                part in ("", ".", "..") or part.casefold() in excluded
                or part.rstrip(" .") != part or part.split(".")[0].upper() in reserved
                or any(ord(c) < 32 or c in '<>:"\\|?*' for c in part)
            ):
                raise ValueError(f"不支持的跨平台同步路径: {name!r}")
            prefix = "/".join(parts[:i + 1])
            old = seen.setdefault(prefix.casefold(), prefix)
            if old != prefix:
                raise ValueError(f"Windows 大小写路径冲突: {old!r} / {prefix!r}")
            if i < len(parts) - 1 and prefix in names:
                raise ValueError(f"文件与目录路径冲突: {prefix!r}")


def _record(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _read_checked(path, record):
    data = path.read_bytes()
    if _record(data) != record:
        raise ValueError(f"文件发生变化或校验失败: {path}")
    return data


def _outside(path, root):
    path = Path(path).resolve()
    if path == root or root in path.parents:
        raise ValueError(f"同步包/备份必须放在源码目录外: {path}")
    return path


def _encode_content(data):
    try:
        return {"encoding": "utf-8", "content": data.decode("utf-8")}
    except UnicodeDecodeError:
        return {"encoding": "base64", "content": base64.b64encode(data).decode("ascii")}


def _decode_content(entry, name):
    if not isinstance(entry, dict) or not isinstance(entry.get("content"), str):
        raise ValueError(f"同步包文件内容无效: {name}")
    if entry.get("encoding") == "utf-8":
        return entry["content"].encode("utf-8")
    if entry.get("encoding") == "base64":
        try:
            return base64.b64decode(entry["content"], validate=True)
        except ValueError as error:
            raise ValueError(f"同步包 Base64 内容无效: {name}") from error
    raise ValueError(f"同步包文件编码无效: {name}")


def _write_text_json(path, payload):
    if path.suffix.lower() not in (".json", ".txt"):
        raise ValueError("同步包/备份必须使用 .json 或 .txt 后缀")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".huanyu-sync-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _write_bundle(path, manifest, contents):
    payload = dict(manifest)
    payload["contents"] = {name: _encode_content(data) for name, data in sorted(contents.items())}
    _write_text_json(path, payload)


def pack(root, output):
    root = Path(root).resolve(strict=True)
    output = _outside(output, root)
    if output.suffix.lower() not in (".json", ".txt"):
        raise ValueError("同步包必须使用 .json 或 .txt 后缀")
    data = snapshot(root, exclude_tests=True, reject_links=True)
    if not data["files"]:
        raise ValueError("没有可同步的 .py 文件，拒绝生成空同步包")
    _portable_paths(data["files"])
    contents = {name: _read_checked(root / name, record) for name, record in data["files"].items()}
    if snapshot(root, exclude_tests=True, reject_links=True)["files"] != data["files"]:
        raise ValueError("打包期间源码目录发生变化，请停止编辑后重试")
    bundle = {"format": SYNC_FORMAT, "exclude_dirs": list(SYNC_EXCLUDED_DIRS), "source": data}
    _write_bundle(output, bundle, contents)
    print(f"PACK: {len(contents)} 个 .py（排除 tests/.ipynb_checkpoints） -> {output}")


def _diff_selection(path, current):
    """Read a compare report whose A side is the source host."""
    report = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    if (
        not isinstance(report, dict) or not isinstance(report.get("changed"), list)
        or not isinstance(report.get("only_a"), list) or not isinstance(report.get("only_b"), list)
    ):
        raise ValueError("--diff 需要 compare 生成的差异清单（A 是来源，B 是目标）")
    if report.get("source_format", FORMAT) != FORMAT:
        raise ValueError("pack-diff 仅接受 Python 同步范围的差异清单")
    selected = {}
    for record in report["changed"]:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str) or "a" not in record:
            raise ValueError("diff 清单中的 changed 条目无效")
        name = record["path"]
        if name in selected:
            raise ValueError(f"diff 清单存在重复路径: {name}")
        _validate_manifest({"format": FORMAT, "files": {name: record["a"]}}, path)
        selected[name] = record["a"]
    for name in report["only_a"]:
        if not isinstance(name, str) or name in selected:
            raise ValueError(f"diff 清单存在无效或重复路径: {name!r}")
        # ONLY_A has no hashes in the compare report; export its current A bytes.
        selected[name] = None
    for name in list(selected):
        if any(part.casefold() in SYNC_EXCLUDED_DIRS for part in PurePosixPath(name).parts):
            print(f"SKIP_EXCLUDED  {name}")
            del selected[name]
    # Validate names even for ONLY_A entries, which do not carry an A hash.
    _validate_manifest({"format": FORMAT, "files": {name: value or _record(b"")
                                                     for name, value in selected.items()}}, path)
    _portable_paths(selected)
    for name, expected in selected.items():
        if name not in current["files"]:
            raise ValueError(f"A 当前目录缺少 diff 指定的文件，请更新差异清单: {name}")
        if expected is not None and current["files"][name] != expected:
            raise ValueError(f"A 文件已不同于 diff 清单，请更新清单或改用 --against B快照: {name}")
    return sorted(selected)


def pack_diff(root, output, *, against=None, diff=None):
    root = Path(root).resolve(strict=True)
    output = _outside(output, root)
    current = snapshot(root, exclude_tests=True, reject_links=True)
    if (against is None) == (diff is None):
        raise ValueError("必须且只能指定 --against B快照 或 --diff 差异清单")
    if against is not None:
        baseline = load_manifest(against)
        names = sorted(name for name, value in current["files"].items()
                       if value != baseline["files"].get(name))
    else:
        names = _diff_selection(diff, current)
    _portable_paths(names)
    contents = {name: _read_checked(root / name, current["files"][name]) for name in names}
    if snapshot(root, exclude_tests=True, reject_links=True)["files"] != current["files"]:
        raise ValueError("导出期间 A 源码目录发生变化，请停止编辑后重试")
    patch = {name: {**current["files"][name], **_encode_content(data)} for name, data in contents.items()}
    _write_text_json(output, patch)
    for name in names:
        print(f"EXPORT  {name}")
    print(f"PATCH: {len(names)} 个新增/不同的 .py（排除 tests/.ipynb_checkpoints） -> {output}")
    print("可任意选取完整文件条目组成新的 JSON 对象；使用 sync-part 只更新本批条目，不删除其他文件")


def _load_patch(path):
    entries = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    if not isinstance(entries, dict):
        raise ValueError("分批文件必须是 JSON 对象：{相对文件名: {sha256, bytes, encoding, content}}")
    records = {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"分批文件条目无效: {name}")
        records[name] = {key: entry.get(key) for key in ("sha256", "bytes")}
    source = {"format": FORMAT, "root": "<仅本批文件>", "host": "A", "files": records}
    _validate_manifest(source, path)
    _portable_paths(records)
    contents = {}
    for name, entry in entries.items():
        data = _decode_content(entry, name)
        if _record(data) != records[name]:
            raise ValueError(f"本批文件 SHA-256 校验失败，请重新复制完整条目: {name}")
        contents[name] = data
    return source, contents


def _load_bundle(path):
    bundle = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    if (
        not isinstance(bundle, dict) or bundle.get("format") != SYNC_FORMAT
        or bundle.get("exclude_dirs") not in (["tests"], list(SYNC_EXCLUDED_DIRS))
    ):
        raise ValueError("不是本工具生成的 JSON/TXT 同步包（需要包含源码，不能使用旧哈希清单）")
    source = _validate_manifest(bundle.get("source"), path)
    if not source["files"]:
        raise ValueError("拒绝同步空源码清单")
    _portable_paths(source["files"])
    entries = bundle.get("contents")
    if not isinstance(entries, dict) or entries.keys() != source["files"].keys():
        raise ValueError("同步包源码内容与哈希清单不一致")
    contents = {}
    for name, record in source["files"].items():
        data = _decode_content(entries[name], name)
        if _record(data) != record:
            raise ValueError(f"同步包 SHA-256 校验失败: {name}")
        contents[name] = data
    return source, contents


def _target_path(root, name, *, directory=False):
    """Check all components before writes, including Windows junctions."""
    path = root
    parts = PurePosixPath(name).parts
    for i, part in enumerate(parts):
        if path.is_dir():
            for sibling in path.iterdir():
                if sibling.name.casefold() == part.casefold() and sibling.name != part:
                    raise ValueError(f"目标目录存在大小写冲突: {sibling} / {part}")
        path = path / part
        if path.is_symlink() or path.exists():
            if _is_link(path):
                raise ValueError(f"目标路径包含符号链接或 junction: {path}")
            if i < len(parts) - 1 and not path.is_dir():
                raise ValueError(f"目标父路径不是目录: {path}")
            if i == len(parts) - 1 and (not path.is_dir() if directory else not path.is_file()):
                raise ValueError(f"目标路径类型不符: {path}")
    resolved = path.resolve()
    if root not in resolved.parents:
        raise ValueError(f"目标路径越界: {path}")
    return path


def _replace_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".huanyu-sync-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        if path.exists():
            os.chmod(temp, stat.S_IMODE(path.stat().st_mode))
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def sync(root, archive, *, apply=False, delete_extra=False, backup_dir=None):
    root = Path(root).resolve(strict=True)
    archive = _outside(archive, root)
    source, contents = _load_bundle(archive)
    _sync_sources(root, archive, source, contents, apply=apply, delete_extra=delete_extra, backup_dir=backup_dir)


def sync_part(root, bundle, *, apply=False, backup_dir=None):
    source, contents = _load_patch(bundle)
    _sync_sources(root, Path(bundle).resolve(), source, contents, apply=apply, backup_dir=backup_dir, partial=True)


def _sync_sources(root, archive, source, contents, *, apply=False, delete_extra=False, backup_dir=None, partial=False,
                  base_hashes=None):
    root = Path(root).resolve(strict=True)
    if root.parent == root:
        raise ValueError("不能将磁盘根目录作为同步目标")
    if partial and delete_extra:
        raise ValueError("分批同步不允许删除未包含的文件")
    scan_options = dict(exclude_tests=True, reject_links=True, source_format=source["format"])
    before = snapshot(root, **scan_options)
    if base_hashes is None:
        _portable_paths(source["files"].keys() | before["files"].keys())
    # Selected records have a validated path list; _target_path checks each
    # destination against existing siblings before any write.
    report = compare(source, before)
    added = report["only_a"]
    changed = [r["path"] for r in report["changed"]]
    deleted = report["only_b"] if delete_extra else []
    if base_hashes is not None:
        for name in added + changed:
            actual = before["files"].get(name, {}).get("sha256")
            if actual != base_hashes[name]:
                raise ValueError(f"本地文件与比较时的版本不同，请重新比较: {name}")
    print(f"A: {source.get('host')}  {source.get('root')}")
    print(f"B: {root}\n范围: {'/'.join(SUFFIXES[source['format']])}")
    if partial:
        print(f"PARTIAL: 本批 {len(source['files'])} 个文件；未列出的文件保持不变")
    for action, names in (("ADD", added), ("OVERWRITE", changed),
                          ("DELETE" if delete_extra else "KEEP_B_ONLY", [] if partial else report["only_b"])):
        for name in names:
            print(f"{action:12s} {name}")
    print(f"新增={len(added)} 覆盖={len(changed)} 删除={len(deleted)} 相同={report['counts']['same']}")
    # Validate all target paths before creating the first backup or writing a file.
    for name in added + changed + deleted:
        _target_path(root, name)
    if not apply:
        print("DRY-RUN: 仅预览，未修改文件；追加 --apply 执行上述同步")
        return before
    if not (added or changed or deleted):
        if partial:
            print(f"VERIFIED: 本批 {len(source['files'])} 个文件已一致，无需修改")
        else:
            print("VERIFIED: A 中全部 .py 已一致" + ("" if delete_extra else "（保留 B 独有文件）"))
        return before
    backup_dir = _outside(backup_dir or root.parent / (root.name + ".sync_backups"), root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = backup_dir / f"before_sync_{stamp}_{uuid.uuid4().hex[:8]}.json"
    originals = {name: _read_checked(_target_path(root, name), before["files"][name])
                 for name in changed + deleted}
    plan = {
        "format": "python-source-sync-backup-json-v1", "target": str(root), "bundle": str(archive),
        "before": before, "source": source, "added": added, "changed": changed, "deleted": deleted,
        "partial": partial,
    }
    _write_bundle(backup, plan, originals)
    print(f"BACKUP: {backup}", flush=True)
    if snapshot(root, **scan_options)["files"] != before["files"]:
        raise ValueError("B 目录在预检/备份期间发生变化，尚未同步，请停止编辑后重试")
    try:
        for name in added + changed:
            path = _target_path(root, name)
            _replace_bytes(path, contents[name])
        for name in deleted:
            _target_path(root, name).unlink()
        after = snapshot(root, **scan_options)
        expected = dict(source["files"])
        if not delete_extra:
            expected.update({name: before["files"][name] for name in report["only_b"]})
        if after["files"] != expected:
            raise ValueError("同步后 SHA-256 校验不一致")
    except (OSError, ValueError) as error:
        raise ValueError(f"同步中断，可能已修改部分文件；原文件及操作清单已备份至 {backup}；{error}") from error
    if partial:
        print(f"VERIFIED: 本批 {len(source['files'])} 个文件 SHA-256 全部一致；其他文件保留")
    else:
        print(f"VERIFIED: {len(source['files'])} 个 A 源文件 SHA-256 全部一致；"
              + ("B 独有 .py 已删除" if delete_extra else "B 独有 .py 已保留"))
    return after


EXT_FORMAT = "verl-omni-ext-batches-v1"
EXT_EXCLUDED_DIRS = {".git", ".pytest_cache", "test", "tests"}


def _test_filename(name):
    # Also recognize test files copied into __pycache__ (foo_test.cpython-312.pyc).
    name = name.casefold()
    stem = name.split(".cpython-", 1)[0] if ".cpython-" in name else PurePosixPath(name).stem
    return stem in {"test", "conftest"} or stem.startswith("test_") or stem.endswith("_test")


@contextmanager
def _new_directory(destination):
    """Publish only a complete directory, without merging into an existing tree."""
    destination = Path(destination).absolute()
    if os.path.lexists(destination):
        raise ValueError(f"目标已存在，请指定新的输出目录: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "staging"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def _batch_digest(text):
    # A batch may have been pasted in a Windows editor with CRLF and a BOM.
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _ext_paths(root):
    files, directories = [], []
    for directory, subdirs, names in os.walk(root, onerror=_walk_error):
        subdirs[:] = sorted(name for name in subdirs if name.casefold() not in EXT_EXCLUDED_DIRS)
        for name in subdirs:
            path = Path(directory, name)
            if _is_link(path):
                raise ValueError(f"目录包含符号链接: {path}")
            directories.append(path.relative_to(root).as_posix())
        for name in sorted(names):
            if name.casefold() in EXT_EXCLUDED_DIRS or _test_filename(name):
                continue
            path = Path(directory, name)
            if _is_link(path) or not path.is_file():
                raise ValueError(f"需要普通文件: {path}")
            files.append(path.relative_to(root).as_posix())
    _portable_paths(files, directories=directories, excluded=EXT_EXCLUDED_DIRS)
    return files, directories


def _ext_entry(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        data = stream.read()
        after = os.fstat(stream.fileno())
    if len(data) != before.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ValueError(f"打包期间文件发生变化: {path}")
    return {**_record(data), **_encode_content(data), "mode": before.st_mode & 0o777}


def pack_ext(root, output, files_per_batch):
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or files_per_batch < 1:
        raise ValueError("需要有效的源目录，且 --files-per-batch 必须大于 0")
    output = _outside(output if output is not None else root.parent / "ext_batches", root)
    files, directories = _ext_paths(root)
    hashes = []
    with _new_directory(output) as stage:
        for offset in range(0, len(files), files_per_batch):
            entries = {name: _ext_entry(root / name) for name in files[offset:offset + files_per_batch]}
            part = stage / f"batch_{len(hashes) + 1:04d}.json"
            _write_text_json(part, entries)
            hashes.append(_batch_digest(part.read_text(encoding="utf-8")))
        _write_text_json(stage / "batch_0000.json", {
            "format": EXT_FORMAT, "directories": directories, "batch_sha256": hashes,
        })
    print(f"PACK: {len(files)} 个文件，{len(hashes)} 个数据批次和 1 个索引 -> {output}")


def _restore_entries(stage, directories, batches):
    if not isinstance(directories, list) or not all(isinstance(d, str) for d in directories):
        raise ValueError("目录索引无效")
    _portable_paths((), directories=directories, excluded=EXT_EXCLUDED_DIRS)
    for name in directories:
        (stage / name).mkdir(parents=True, exist_ok=True)
    seen = set()
    for entries in batches:
        if not isinstance(entries, dict):
            raise ValueError("文件索引无效")
        _portable_paths(entries, excluded=EXT_EXCLUDED_DIRS)
        for name, entry in entries.items():
            if name in seen or _test_filename(PurePosixPath(name).name):
                raise ValueError(f"批次包含重复文件或测试文件: {name}")
            data = _decode_content(entry, name)
            if entry.get("bytes") != len(data) or entry.get("sha256") != hashlib.sha256(data).hexdigest():
                raise ValueError(f"文件校验失败: {name}")
            mode = entry.get("mode")
            if type(mode) is not int or not 0 <= mode <= 0o777:
                raise ValueError(f"文件权限无效: {name}")
            dest = stage / name
            with dest.open("xb") as stream:
                stream.write(data)
            if os.name == "posix":
                dest.chmod(mode)
            seen.add(name)
    _portable_paths(seen, directories=directories, excluded=EXT_EXCLUDED_DIRS)
    return len(seen)


def unpack_ext(source, output):
    source = Path(source).resolve(strict=True)
    output = _outside(output, source)
    index = json.loads((source / "batch_0000.json").read_text(encoding="utf-8-sig"),
                       object_pairs_hook=_unique_keys)
    if not isinstance(index, dict) or index.get("format") != EXT_FORMAT:
        raise ValueError("batch_0000.json 不是 ext 全目录索引")
    directories, hashes = index.get("directories"), index.get("batch_sha256")
    if not isinstance(hashes, list) or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("批次 SHA-256 索引无效")
    expected = {f"batch_{number:04d}.json" for number in range(len(hashes) + 1)}
    actual = {path.name for path in source.glob("batch_*.json")}
    if expected != actual:
        raise ValueError(f"批次清单不符，缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}")
    def batches():
        for number, expected_hash in enumerate(hashes, 1):
            part = source / f"batch_{number:04d}.json"
            text = part.read_text(encoding="utf-8-sig")
            if _batch_digest(text) != expected_hash:
                raise ValueError(f"批次校验失败，请重新复制: {part.name}")
            yield json.loads(text, object_pairs_hook=_unique_keys)

    with _new_directory(output) as stage:
        count = _restore_entries(stage, directories, batches())
    print(f"UNPACK: 已校验并还原 {count} 个文件 -> {output}")


def _is_record_source(name, scope=None):
    path = PurePosixPath(name)
    excluded = EXT_EXCLUDED_DIRS | {"__pycache__"}
    if scope == "huanyu_rl_share":
        excluded.add("third_party")
    return (path.suffix.casefold() in RECORD_SUFFIXES and not _test_filename(path.name)
            and not any(p.casefold() in excluded for p in path.parts[:-1]))


def _pasted_records(text):
    text = text.strip().lstrip("\ufeff").strip()
    if re.fullmatch(r"\[\s*\]", text):
        return []
    # Accept a whole array, its first/last few records, or individual object lines.
    text = text.removeprefix("[").removesuffix("]").strip().rstrip(",")
    if not text.strip():
        raise ValueError("没有复制记录")
    try:
        rows = json.loads("[" + text + "]", object_pairs_hook=_unique_keys)
    except json.JSONDecodeError:
        rows = [json.loads(line.strip().rstrip(","), object_pairs_hook=_unique_keys)
                for line in text.splitlines() if line.strip()]
    selected = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("记录格式无效")
        if len(rows) == 1 and set(row) == {"files", "empty_dirs"} and row["files"] == []:
            continue
        if not isinstance(row.get("path"), str):
            raise ValueError("记录缺少文件路径")
        if row.get("codec") == "dir" or not _is_record_source(row["path"], row.get("scope")):
            continue
        check = row.pop("record_sha256", None)
        canonical = json.dumps(row, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(canonical.encode("ascii")).hexdigest() != check:
            raise ValueError("记录校验失败，请重新复制该条记录")
        whole_file = "content" in row
        if whole_file:
            if any(key in row for key in ("parts", "part_id", "codec", "data")):
                raise ValueError("整文件记录含有旧分段字段")
            data = _decode_content(row, row.get("path"))
            if hashlib.sha256(data).hexdigest() != row.get("file_sha256"):
                raise ValueError("完整文件内容校验失败")
            row.update(codec="raw", parts=1, part_id=1, data=data)
            del row["content"]
        for key in ("files", "file_id", "parts", "part_id"):
            if type(row.get(key)) is not int or not 1 <= row[key] < 2**63:
                raise ValueError(f"记录编号无效: {key}")
        if row["file_id"] > row["files"] or row["part_id"] > row["parts"]:
            raise ValueError("记录编号超过总数")
        for key, size in (("export", 32), ("file_sha256", 64)):
            if not isinstance(row.get(key), str) or not re.fullmatch("[0-9a-f]{%d}" % size, row[key]):
                raise ValueError(f"记录标识无效: {key}")
        codec, name, mode = row.get("codec"), row.get("path"), row.get("mode")
        if codec not in ("raw", "zlib") or type(mode) is not int or not 0 <= mode <= 0o777:
            raise ValueError("文件描述无效")
        _portable_paths([name], excluded=EXT_EXCLUDED_DIRS)
        if not whole_file:
            if not isinstance(row.get("data"), str):
                raise ValueError("缺少内容段")
            row["data"] = base64.b64decode(row["data"], validate=True)
        selected.append(row)
    return selected


def apply_ext_records(text, output):
    rows = _pasted_records(text)
    if not rows:
        print("本批有 0 个符合条件的文件")
        return
    root = Path(output).absolute()
    if os.path.lexists(root) and _is_link(root):
        raise ValueError(f"还原目录是链接: {root}")
    root.mkdir(parents=True, exist_ok=True)
    state = root.with_name(root.name + ".parts.sqlite3")
    if os.path.lexists(state) and _is_link(state):
        raise ValueError(f"接收进度库是链接: {state}")
    db = sqlite3.connect(state)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS session (id TEXT, total INTEGER)")
            db.execute("""CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY, path TEXT UNIQUE COLLATE NOCASE, parts INTEGER,
                codec TEXT, digest TEXT, mode INTEGER, done INTEGER DEFAULT 0)""")
            db.execute("""CREATE TABLE IF NOT EXISTS chunks (
                file_id INTEGER, part INTEGER, data BLOB, PRIMARY KEY (file_id, part))""")
            session = db.execute("SELECT id, total FROM session").fetchone()
            if session is None:
                session = (rows[0]["export"], rows[0]["files"])
                db.execute("INSERT INTO session VALUES (?,?)", session)
            touched = set()
            for row in rows:
                if (row["export"], row["files"]) != session:
                    raise ValueError("这些记录来自不同导出，请使用对应导出的接收目录")
                fid, part = row["file_id"], row["part_id"]
                meta = (row["path"], row["parts"], row["codec"], row["file_sha256"], row["mode"])
                stored = db.execute("SELECT path,parts,codec,digest,mode FROM files WHERE id=?", (fid,)).fetchone()
                if stored is None:
                    db.execute("INSERT INTO files(id,path,parts,codec,digest,mode) VALUES (?,?,?,?,?,?)", (fid, *meta))
                elif stored != meta:
                    raise ValueError(f"文件 {fid} 的描述冲突")
                old = db.execute("SELECT data FROM chunks WHERE file_id=? AND part=?", (fid, part)).fetchone()
                if old is None:
                    db.execute("INSERT INTO chunks VALUES (?,?,?)", (fid, part, row["data"]))
                elif old[0] != row["data"]:
                    raise ValueError(f"文件 {fid} 的内容段 {part} 冲突")
                touched.add(fid)
            for fid in sorted(touched):
                name, parts, codec, digest, mode = db.execute(
                    "SELECT path,parts,codec,digest,mode FROM files WHERE id=?", (fid,)
                ).fetchone()
                count = db.execute("SELECT COUNT(*) FROM chunks WHERE file_id=?", (fid,)).fetchone()[0]
                if count != parts:
                    print(f"部分接收 file_id={fid}  {count}/{parts}  {name}")
                    continue
                dest = _target_path(root, name)
                blocks = db.execute("SELECT data FROM chunks WHERE file_id=? ORDER BY part", (fid,))
                data = b"".join(block for (block,) in blocks)
                if codec == "zlib":
                    data = zlib.decompress(data)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"完整文件校验失败: {name}")
                if dest.exists():
                    if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                        raise ValueError(f"目标已有不同内容: {dest}")
                else:
                    _replace_bytes(dest, data)
                if os.name == "posix":
                    dest.chmod(mode)
                db.execute("UPDATE files SET done=1 WHERE id=?", (fid,))
                print(f"已还原 file_id={fid}  {name}")
            if rows[0].get("scope") in ("py_sh", "huanyu_rl_share"):
                done = db.execute("SELECT COUNT(*) FROM files WHERE done=1").fetchone()[0]
                progress = f"{done}/{session[1]}"
            else:
                paths = db.execute("SELECT path FROM files WHERE done=1 AND codec != 'dir'")
                progress = str(sum(_is_record_source(name) for (name,) in paths))
        print(f"已还原 {progress} 个文件 -> {root}")
    finally:
        db.close()


def apply_selected_records(text, output, selection, batch):
    """Apply whole-file clipboard records against the selected server and local hashes."""
    plan = json.loads(Path(selection).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
    _validate_manifest({"format": PY_SH_FORMAT, "files": plan}, selection, formats=(PY_SH_FORMAT,))
    _portable_paths(plan, excluded=EXT_EXCLUDED_DIRS)
    bases = {}
    for name, record in plan.items():
        if not _is_record_source(name) or "base_sha256" not in record:
            raise ValueError(f"差异选择清单无效: {name}")
        base = record["base_sha256"]
        if base is not None and not (isinstance(base, str) and re.fullmatch("[0-9a-f]{64}", base)):
            raise ValueError(f"本地基线哈希无效: {name}")
        bases[name] = base
    contents, modes = {}, {}
    for row in _pasted_records(text):
        name = row["path"]
        if name not in plan or row["parts"] != 1 or row["codec"] != "raw":
            raise ValueError(f"不是本清单选中的整文件记录: {name}")
        if _record(row["data"]) != {key: plan[name][key] for key in ("sha256", "bytes")}:
            raise ValueError(f"记录与服务器清单不一致: {name}")
        contents[name], modes[name] = row["data"], row["mode"]
    root_path = Path(output)
    if _is_link(root_path):
        raise ValueError(f"还原目录是链接: {root_path}")
    root = root_path.resolve(strict=True)
    source = {"format": PY_SH_FORMAT, "host": "差异清单", "root": str(Path(selection).resolve()),
              "files": {name: _record(data) for name, data in contents.items()}}
    after = _sync_sources(root, batch, source, contents, apply=True, partial=True, base_hashes=bases)
    if os.name == "posix":
        for name, mode in modes.items():
            _target_path(root, name).chmod(mode)
    done = sum(after["files"].get(name, {}).get("sha256") == record["sha256"] for name, record in plan.items())
    print(f"已按服务器 SHA-256 核验 {done}/{len(plan)} 个差异文件 -> {root}")


def compare(a, b):
    if a["format"] != b["format"]:
        raise ValueError("两份清单的扫描范围不同，请用相同的 snapshot 选项重新生成")
    left, right = a["files"], b["files"]
    common = left.keys() & right.keys()
    changed = [
        {"path": name, "a": left[name], "b": right[name]}
        for name in sorted(common)
        if left[name] != right[name]
    ]
    only_a = sorted(left.keys() - right.keys())
    only_b = sorted(right.keys() - left.keys())
    return {
        "source_format": a["format"],
        "identical": not (changed or only_a or only_b),
        "a": {key: a.get(key) for key in ("host", "root", "created_at_utc")},
        "b": {key: b.get(key) for key in ("host", "root", "created_at_utc")},
        "counts": {
            "a": len(left), "b": len(right), "same": len(common) - len(changed),
            "changed": len(changed), "only_a": len(only_a), "only_b": len(only_b),
        },
        "changed": changed,
        "only_a": only_a,
        "only_b": only_b,
    }


def write_json(path, data):
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("输出文件必须使用 .json 后缀，避免覆盖 Python 源文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def print_report(report):
    for side in ("a", "b"):
        info = report[side]
        print(f"{side.upper()}: {info['host']}  {info['root']}")
    c = report["counts"]
    types = "/".join(SUFFIXES[report.get("source_format", FORMAT)])
    total_diff = c["changed"] + c["only_a"] + c["only_b"]
    print(f"{types} 文件 A={c['a']}，B={c['b']}，相同={c['same']}，差异合计={total_diff}，"
          f"内容不同={c['changed']}，仅A={c['only_a']}，仅B={c['only_b']}")
    for record in report["changed"]:
        print(f"CHANGED  {record['path']}")
    for name in report["only_a"]:
        print(f"ONLY_A   {name}")
    for name in report["only_b"]:
        print(f"ONLY_B   {name}")
    print(f"IDENTICAL: 所有 {types} 文件字节一致" if report["identical"] else "DIFFERENT: 存在以上差异，未修改代码")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("snapshot", help="生成当前主机的 .py 文件 SHA-256 清单")
    make.add_argument("--root", default=Path("."), type=Path, help="要递归扫描的源码目录，默认 ./ 当前目录")
    make.add_argument("--include-shell", action="store_true", help="递归比较全部子目录中的 .py 和 .sh，包含测试及 Jupyter 检查点")
    make.add_argument("--output", required=True, type=Path, help="输出 JSON 清单")
    diff = commands.add_parser("compare", help="将 A 清单与 B 本地目录或 B 清单比对")
    diff.add_argument("--a", required=True, type=Path, help="A 主机生成的清单")
    target = diff.add_mutually_exclusive_group()
    target.add_argument("--root", default=Path("."), type=Path, help="B 主机的源码目录，默认 ./ 当前目录")
    target.add_argument("--b", type=Path, help="B 主机生成的清单；无需访问原始源码")
    diff.add_argument("--json", type=Path, help="可选：保存完整差异及两侧哈希")
    bundle = commands.add_parser("pack", help="A 端：将 .py 写入单个 JSON/TXT，排除 tests 和 Jupyter 检查点")
    bundle.add_argument("--root", default=Path("."), type=Path, help="A 源码目录，默认 ./")
    bundle.add_argument("--output", required=True, type=Path, help="源码目录外的 .json 或 .txt 路径")
    mirror = commands.add_parser("sync", help="B 端：从 A 同步包预览/同步 .py，排除 tests 和 Jupyter 检查点")
    mirror.add_argument("--root", default=Path("."), type=Path, help="B 源码目录，默认 ./")
    mirror.add_argument("--bundle", "--archive", dest="archive", required=True, type=Path,
                        help="从 A 复制来的 JSON/TXT（放在 B 源码目录外）")
    mirror.add_argument("--apply", action="store_true", help="实际同步；默认只预览")
    mirror.add_argument("--delete-extra", action="store_true", help="删除仅 B 存在的 .py，使同步范围与 A 一致")
    mirror.add_argument("--backup-dir", type=Path, help="备份目录；默认源码目录旁的 <目录名>.sync_backups")
    changes = commands.add_parser("pack-diff", help="A 端：只导出差异源码，每个条目可独立复制")
    changes.add_argument("--root", default=Path("."), type=Path, help="A 源码目录，默认 ./")
    baseline = changes.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--diff", type=Path, help="compare --json 生成的差异清单；A 为来源，B 为目标")
    baseline.add_argument("--against", type=Path, help="B 的 snapshot 清单；按 A 当前源码重新计算差异")
    changes.add_argument("--output", required=True, type=Path, help="源码目录外的 .json 或 .txt 路径")
    partial = commands.add_parser("sync-part", help="B 端：只同步手工选取的文件条目，其他文件保留")
    partial.add_argument("--root", default=Path("."), type=Path, help="B 源码目录，默认 ./")
    partial.add_argument("--bundle", required=True, type=Path, help="本批 JSON/TXT；可放在当前源码目录内")
    partial.add_argument("--apply", action="store_true", help="实际执行本批同步；默认只预览")
    partial.add_argument("--backup-dir", type=Path, help="备份目录；默认源码目录旁的 <目录名>.sync_backups")
    export_ext = commands.add_parser("pack-ext", help="分批导出整个 ext 目录，跳过测试")
    export_ext.add_argument("--root", type=Path, default=Path(".") if Path.cwd().name == "verl_omni_ext"
                            else Path("verl_omni_ext"), help="默认项目下的 verl_omni_ext，也支持在 ext 内运行")
    export_ext.add_argument("--output", type=Path, help="新批次目录，默认 ext 同级的 ext_batches")
    export_ext.add_argument("--files-per-batch", type=int, default=25, help="每个 JSON 的最大文件数，默认 25")
    import_ext = commands.add_parser("unpack-ext", help="从所有 batch JSON 校验还原整个目录")
    import_ext.add_argument("--input", type=Path, default=Path("ext_batches"), help="收到的批次目录")
    import_ext.add_argument("--output", type=Path, default=Path("verl_omni_ext_duplex"), help="还原到此新目录")
    records = commands.add_parser("apply-records", help="接收选中的整文件记录并校验还原，兼容旧版分段记录")
    records.add_argument("batch", nargs="?", default="-", help="本批 JSON 文件，默认从标准输入读取")
    records.add_argument("--output", type=Path, default=Path("huanyu_rl_share"),
                         help="接收目录，默认 ./huanyu_rl_share")
    records.add_argument("--selection", type=Path, help="按指定差异清单备份并更新已存在的接收目录")
    args = parser.parse_args(argv)
    try:
        if args.command == "apply-records":
            content = sys.stdin.read() if args.batch == "-" else Path(args.batch).read_text(encoding="utf-8-sig")
            if args.selection is None:
                apply_ext_records(content, args.output)
            else:
                apply_selected_records(content, args.output, args.selection, args.batch)
            return 0
        if args.command == "pack-ext":
            pack_ext(args.root, args.output, args.files_per_batch)
            return 0
        if args.command == "unpack-ext":
            unpack_ext(args.input, args.output)
            return 0
        if args.command == "pack":
            pack(args.root, args.output)
            return 0
        if args.command == "sync":
            sync(args.root, args.archive, apply=args.apply, delete_extra=args.delete_extra, backup_dir=args.backup_dir)
            return 0
        if args.command == "pack-diff":
            pack_diff(args.root, args.output, against=args.against, diff=args.diff)
            return 0
        if args.command == "sync-part":
            sync_part(args.root, args.bundle, apply=args.apply, backup_dir=args.backup_dir)
            return 0
        if args.command == "snapshot":
            source_format = PY_SH_FORMAT if args.include_shell else FORMAT
            data = snapshot(args.root, source_format=source_format)
            write_json(args.output, data)
            types = "/".join(SUFFIXES[source_format])
            print(f"SNAPSHOT: {data['root']}，{len(data['files'])} 个 {types} 文件 -> {args.output.resolve()}")
            return 0
        formats = (FORMAT, PY_SH_FORMAT)
        a = load_manifest(args.a, formats=formats)
        if args.b is None:
            b = snapshot(args.root, source_format=a["format"])
        else:
            b = load_manifest(args.b, formats=formats)
        report = compare(a, b)
        if args.json is not None:
            write_json(args.json, report)
        print_report(report)
        return 0 if report["identical"] else 1
    except (OSError, ValueError, RuntimeError, sqlite3.Error, zlib.error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

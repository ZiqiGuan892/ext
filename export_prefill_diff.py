"""Export line diffs for three large files from the 2026-12-16 prefill sync.

Run beside the original server diff.json and batch*.json, or pass
--root /path/to/verl_omni_ext to read a checkout. Python standard library only.
The embedded table contains hashes of the local lines, not their contents.
"""

import argparse
import base64
import difflib
import hashlib
import json
import os
import tempfile
import zlib
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def line_keys(data):
    return [hashlib.sha256(line).digest()[:10] for line in data.splitlines(keepends=True)]


def signatures():
    result = {}
    for name, (base, table) in BASES.items():
        raw = zlib.decompress(base64.b64decode(table))
        result[name] = (base, [raw[i:i+10] for i in range(0, len(raw), 10)])
    return result


def load_original_export(folder):
    report = json.loads((folder / "diff.json").read_text(encoding="utf-8-sig"))
    expected = {s["path"]: s for s in report["changed"] if s["path"] in BASES}
    if expected.keys() != BASES.keys() or any(expected[p]["b"]["sha256"] != BASES[p][0] for p in BASES):
        raise ValueError("This export does not match the local prefill baseline")
    files = {}
    for path in sorted(folder.glob("batch[0-9]*.json")):
        for record in json.loads(path.read_text(encoding="utf-8-sig")):
            name = record["path"]
            if name not in expected:
                continue
            data = record["content"].encode("utf-8") if record["encoding"] == "utf-8" else (
                base64.b64decode(record["content"], validate=True))
            if sha(data) != expected[name]["a"]["sha256"]:
                raise ValueError(f"Corrupt server batch: {name}")
            files[name] = data
        if files.keys() == BASES.keys():
            break
    if files.keys() != BASES.keys():
        raise ValueError(f"Missing server records: {sorted(BASES.keys() - files.keys())}")
    return files


def make_parts(name, data, base, keys, size):
    crlf = b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")
    normalized = data.replace(b"\r\n", b"\n") if crlf else data
    lines = normalized.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(None, keys, line_keys(normalized), autojunk=False)
    edits = [[a, b, b"".join(lines[c:d]).decode("utf-8")]
             for kind, a, b, c, d in matcher.get_opcodes() if kind != "equal"]
    payload = json.dumps([base, sha(data), crlf, edits], ensure_ascii=False, separators=(",", ":")).encode()
    compressed = zlib.compress(payload, level=9)
    encoded = base64.b64encode(compressed).decode("ascii")
    group = sha(compressed)[:24]
    count = (len(encoded) + size - 1) // size
    parts = []
    for i in range(count):
        row = dict(file=Path(name).name, part=i + 1, total=count, group=group,
                   diff=encoded[i * size:(i + 1) * size])
        row["check"] = sha(json.dumps(row, sort_keys=True).encode())[:24]
        parts.append(json.dumps(row, separators=(",", ":")))
    print(f"{Path(name).name}: {len(edits)} edits, {len(data)} original bytes -> "
          f"{sum(map(len, parts))} chars in {count} rows")
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, help="Read the three files under verl_omni_ext")
    source.add_argument("--batches", type=Path, default=Path(__file__).resolve().parent,
                        help="Server export directory (default: beside this script)")
    parser.add_argument("--chunk", type=int, default=3600, help="Base64 characters per row")
    parser.add_argument("--output", type=Path, help="New destination (default: a fresh large_diff_*.json)")
    args = parser.parse_args()
    if not 128 <= args.chunk <= 65536:
        parser.error("--chunk must be between 128 and 65536")
    files = ({p: (args.root / p).read_bytes() for p in BASES} if args.root is not None
             else load_original_export(args.batches))
    rows = []
    for path, (base, keys) in signatures().items():
        rows.extend(make_parts(path, files[path], base, keys, args.chunk))
    data = ("[\n" + ",\n".join(rows) + "\n]\n").encode("ascii")
    if args.output:
        path = args.output
        with path.open("xb") as f:
            f.write(data)
    else:
        fd, name = tempfile.mkstemp(prefix="large_diff_", suffix=".json", dir=Path.cwd())
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        path = Path(name)
    print(f"{len(rows)} rows, longest row including comma: {max(map(len, rows)) + 1} chars")
    print(f"Output: {path.resolve()}")


# SHA-256 of each original file and compressed 80-bit signatures of its lines.
BASES = {
    "features/fullduplex/rollout/driver.py": (
        "213d45f816425e28c59a300edb566b7a4a7aaa415bbf84dc04cf3f8a036dd6ed",
        (
            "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"
        ),
    ),
    "features/fullduplex/rollout/strategy.py": (
        "5353c24a3ba7d560692d3d233fd35ba32c71bb7e2498ee82dd84c03fa5fb5c34",
        (
            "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"
        ),
    ),
    "features/fullduplex/streaming_assembly.py": (
        "b0d8a37dc75c28148f2cb02488dcc282f05e723dccd8691cef75ef292eb5dc25",
        (
            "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"
            "2h/ZMdhWx0tP3R4EAJ//D/ACLSY="
        ),
    ),
}

if __name__ == "__main__":
    main()

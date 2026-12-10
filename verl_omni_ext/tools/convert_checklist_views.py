"""Convert one or more Omni checklist JSONLs to seven aligned modality views."""

import argparse
import glob
import json
import os
import sys
import tempfile
from pathlib import Path

if __package__ and "." in __package__:
    from ..data.checklist_schema import VIEWS, iter_view_rows
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.checklist_schema import VIEWS, iter_view_rows


def convert_files(inputs, output):
    output = Path(output).resolve()
    sources = [Path(p).resolve(strict=True) for p in inputs]
    if not sources or output in sources or (output.exists() and any(output.samefile(p) for p in sources)):
        raise ValueError("provide source files and a separate output path")
    seen = set()
    records = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as dst:
            temp_path = Path(dst.name)
            for path in sources:
                with path.open(encoding="utf-8-sig") as src:
                    for number, line in enumerate(src, 1):
                        if not line.strip():
                            continue
                        try:
                            row = json.loads(line)
                            key = row["hashid"]
                            if key in seen:
                                raise ValueError(f"duplicate hashid {key!r}")
                            for record in iter_view_rows(row):
                                dst.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                                records += 1
                        except (KeyError, TypeError, ValueError, OSError, ImportError) as exc:
                            raise ValueError(f"{path}:{number}: {exc}") from exc
                        seen.add(key)
        if not seen:
            raise ValueError("no checklist records found")
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return len(seen), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Raw or previously converted checklist JSONLs or globs")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSONL")
    parser.add_argument("--per-view", action="store_true", help=argparse.SUPPRESS)  # Former CLI spelling.
    args = parser.parse_args()
    paths = []
    for pattern in args.input:
        matches = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern))
        if not matches:
            parser.error(f"no input files match {pattern!r}")
        paths.extend(matches)
    try:
        count, records = convert_files(paths, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"conversion failed: {exc}\n")
    print(f"{count} recordings x {len(VIEWS)} views = {records} raw JSONL rows -> {args.output}")


if __name__ == "__main__":
    main()

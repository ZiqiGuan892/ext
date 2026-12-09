"""Convert one or more Omni checklist JSONLs to seven aligned modality views."""

import argparse
import glob
import json
import os
import sys
import tempfile
from pathlib import Path

if __package__ and "." in __package__:
    from ..data.checklist_schema import SCHEMA, VIEWS, checklist_prefill, convert_row, iter_view_rows
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.checklist_schema import SCHEMA, VIEWS, checklist_prefill, convert_row, iter_view_rows


def convert_files(inputs, output, *, unit_ms=None, media_root=None, availability=None, per_view=False):
    output = Path(output).resolve()
    sources = [Path(p).resolve(strict=True) for p in inputs]
    if not sources or output in sources or (output.exists() and any(output.samefile(p) for p in sources)):
        raise ValueError("provide source files and a separate output path")
    availability = {} if availability is None else availability
    if not isinstance(availability, dict):
        raise ValueError("the availability JSON must be an object keyed by sample hashid")
    seen = set()
    total_units = 0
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
                            messages = row["messages"]
                            if messages and messages[-1].get("from") == "omni_units":
                                timeline = messages[-1]
                                if timeline.get("schema") != SCHEMA:
                                    raise ValueError("unknown checklist timeline schema")
                                if (unit_ms not in (None, timeline["unit_ms"]) or media_root is not None
                                        or key in availability):
                                    raise ValueError("use raw checklist inputs to change an existing grid or media coverage")
                                # Upgrade the distributed manifest in place in memory. Its decoded
                                # bounds, explicit gaps and all seven masks belong to that recording.
                                timeline["context_prefill"] = checklist_prefill(row, timeline["unit_ms"])
                            else:
                                row = convert_row(row, unit_ms=960 if unit_ms is None else unit_ms,
                                                  media_root=media_root, availability=availability.get(key))
                        except (KeyError, TypeError, ValueError, OSError, ImportError) as exc:
                            raise ValueError(f"{path}:{number}: {exc}") from exc
                        seen.add(key)
                        total_units += len(row["messages"][-1]["units"])
                        records = iter_view_rows(row) if per_view else (row,)
                        for record in records:
                            dst.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        unused = set(availability) - seen
        if unused:
            raise ValueError(f"availability names unknown sample IDs: {sorted(unused)}")
        if not seen:
            raise ValueError("no checklist records found")
        os.replace(temp_path, output)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return len(seen), total_units


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Raw or previously converted checklist JSONLs or globs")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSONL")
    parser.add_argument("--per-view", action="store_true", help="Write one ready-to-load record per modality combination")
    parser.add_argument("--unit-ms", type=int, help="Grid duration (default 960 ms for raw data, existing grid for upgrades)")
    parser.add_argument("--media-root", type=Path, help="Probe WAV and MP4 under this root for individual durations")
    parser.add_argument("--availability", type=Path, help='Optional JSON: {"hashid": {"video": [[start_ms,end_ms]]}}')
    args = parser.parse_args()
    paths = []
    for pattern in args.input:
        matches = [pattern] if Path(pattern).is_file() else sorted(glob.glob(pattern))
        if not matches:
            parser.error(f"no input files match {pattern!r}")
        paths.extend(matches)
    try:
        intervals = json.loads(args.availability.read_text(encoding="utf-8-sig")) if args.availability else None
        count, units = convert_files(
            paths, args.output, unit_ms=args.unit_ms, media_root=args.media_root, availability=intervals,
            per_view=args.per_view
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"conversion failed: {exc}\n")
    records = count * len(VIEWS) if args.per_view else count
    print(f"{records} JSONL rows, {count} recordings, {count * len(VIEWS)} views, {units} source units -> {args.output}")
    if args.media_root is None:
        print("Media not probed. Existing timelines keep their media ranges; raw tracks default to the annotated horizon.")


if __name__ == "__main__":
    main()

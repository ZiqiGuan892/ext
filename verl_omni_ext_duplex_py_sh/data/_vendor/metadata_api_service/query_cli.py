from __future__ import annotations

import argparse

from metadata_api_service.client import MetadataApiClient


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query metadata API service.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8765",
        help="Metadata API base url without trailing slash.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("groups", help="List all groups in metadata API.")

    datasets_parser = subparsers.add_parser("datasets", help="List dataset names in one group.")
    datasets_parser.add_argument("group_name")
    datasets_parser.add_argument("--dataset-name-contains", default=None)
    datasets_parser.add_argument("--limit", type=int, default=100)
    datasets_parser.add_argument("--offset", type=int, default=0)

    latest_parser = subparsers.add_parser("latest", help="Get latest metadata snapshot.")
    latest_parser.add_argument("group_name")
    latest_parser.add_argument("dataset_name")

    raw_parser = subparsers.add_parser("raw", help="Get latest raw metadata json.")
    raw_parser.add_argument("group_name")
    raw_parser.add_argument("dataset_name")

    history_parser = subparsers.add_parser("history", help="Get dataset history.")
    history_parser.add_argument("group_name")
    history_parser.add_argument("dataset_name")
    history_parser.add_argument("--limit", type=int, default=20)
    history_parser.add_argument("--offset", type=int, default=0)

    revision_parser = subparsers.add_parser("revision", help="Get one revision.")
    revision_parser.add_argument("group_name")
    revision_parser.add_argument("dataset_name")
    revision_parser.add_argument("revision_id", type=int)

    raw_revision_parser = subparsers.add_parser("raw-revision", help="Get raw metadata json for one revision.")
    raw_revision_parser.add_argument("group_name")
    raw_revision_parser.add_argument("dataset_name")
    raw_revision_parser.add_argument("revision_id", type=int)

    query_parser = subparsers.add_parser("query", help="Query latest metadata records.")
    query_parser.add_argument("--group-name", default=None)
    query_parser.add_argument("--dataset-name", default=None)
    query_parser.add_argument("--dataset-name-contains", default=None)
    query_parser.add_argument("--partition-path-contains", default=None)
    query_parser.add_argument("--limit", type=int, default=100)
    query_parser.add_argument("--offset", type=int, default=0)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    client = MetadataApiClient(args.base_url)

    if args.command == "groups":
        print(client.list_groups().model_dump_json(indent=2))
        return

    if args.command == "datasets":
        print(
            client.list_dataset_names(
                args.group_name,
                dataset_name_contains=args.dataset_name_contains,
                limit=args.limit,
                offset=args.offset,
            ).model_dump_json(indent=2)
        )
        return

    if args.command == "latest":
        print(client.get_metadata(args.group_name, args.dataset_name).model_dump_json(indent=2))
        return

    if args.command == "raw":
        import json
        print(
            json.dumps(
                client.get_raw_metadata(args.group_name, args.dataset_name),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "history":
        print(
            client.history(
                args.group_name,
                args.dataset_name,
                limit=args.limit,
                offset=args.offset,
            ).model_dump_json(indent=2)
        )
        return

    if args.command == "revision":
        print(
            client.get_revision(
                args.group_name,
                args.dataset_name,
                args.revision_id,
            ).model_dump_json(indent=2)
        )
        return

    if args.command == "raw-revision":
        import json
        print(
            json.dumps(
                client.get_raw_revision(
                    args.group_name,
                    args.dataset_name,
                    args.revision_id,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "query":
        print(
            client.query(
                group_name=args.group_name,
                dataset_name=args.dataset_name,
                dataset_name_contains=args.dataset_name_contains,
                partition_path_contains=args.partition_path_contains,
                limit=args.limit,
                offset=args.offset,
            ).model_dump_json(indent=2)
        )
        return

    raise ValueError(f"unsupported command: {args.command}")


if __name__ == "__main__":
    main()

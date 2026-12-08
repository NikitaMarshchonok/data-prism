"""Verify or export the deployment's audit log (no data values are ever in it)."""

import argparse
import json
import os
import sys

from src.core.audit_log import AuditLog, default_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("verify", "Walk the hash chain and print its head"),
                       ("export", "Print records as JSON lines")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--state-dir", default=os.getenv("DATA_PRISM_STATE_DIR"),
                             help="The runtime state directory (default: DATA_PRISM_STATE_DIR)")
        command.add_argument("--log", help="The log file itself, instead of --state-dir")
        if name == "verify":
            command.add_argument("--expected-head", help="A head hash kept elsewhere: the log must still contain it")
        else:
            command.add_argument("--since", help="ISO time, e.g. 2026-12-01")
    args = parser.parse_args()
    if not args.log and not args.state_dir:
        parser.exit(2, "Give --state-dir or --log.\n")
    log = AuditLog(args.log or default_path(args.state_dir))
    if args.command == "export":
        for record in log.export(args.since):
            sys.stdout.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return
    result = log.verify()
    if result["status"] == "intact" and args.expected_head:
        hashes = {record["hash"] for record in log.records()}
        result["expected_head_found"] = args.expected_head in hashes
        if not result["expected_head_found"]:
            result["status"] = "broken"
            result["reason"] = "the expected head is not in the log: records were cut off or the log was rebuilt"
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "intact":
        sys.exit(2)


if __name__ == "__main__":
    main()

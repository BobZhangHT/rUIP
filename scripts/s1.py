"""Install the archived study inputs, verify the production contract, or run S1."""
import argparse
import csv
import importlib.metadata as metadata
import platform
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

SUPPORT_SHA256 = "11be1b0bbf3d56c5dfd2a97672823b40c6f94124008011a42a397da351e20a53"
LOCK_SHA256 = "ddfb7bd9933cbe751b2492f27da227ebf92e68db30eafa457d582f6bed6e1e64"
IDENTITY = "245c9069cf91c7fce9b3d07c2cdbf45f63169bc6ef139580af5d7be31e2f99ef"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(archive, dest):
    if digest(archive) != SUPPORT_SHA256:
        raise ValueError("S1 support archive checksum mismatch")
    dest.mkdir(parents=True, exist_ok=False)
    with ZipFile(archive) as bundle:
        bundle.extractall(dest)


def inspect_files(bundle):
    """Authenticate the frozen files without loading native code."""
    base = bundle / "reports/ruip_v2"
    lock_file = base / "iteration14/production_lock.json"
    if digest(lock_file) != LOCK_SHA256:
        raise ValueError("Unexpected S1 production lock")
    lock = json.loads(lock_file.read_bytes())
    approval = json.loads((base / "iteration14/S1_AUTHORIZATION.json").read_bytes())
    if (approval["decision"], approval["production_lock_sha256"]) != ("APPROVE_S1", LOCK_SHA256):
        raise ValueError("Authorization does not match the production lock")
    for name, expected in lock["frozen_files"].items():
        if digest(bundle / name) != expected:
            raise ValueError(f"Frozen file differs: {name}")
    original = json.loads((base / "q1_c1/candidate_lock.json").read_bytes())["runtime_versions"]
    if digest(bundle / original["filename"]) != original["sha256"]:
        raise ValueError("Original wheel differs")
    package = metadata.distribution("ruip")
    if package.version != "0.3.0":
        raise ValueError("Expected installed ruip 0.3.0")
    core_name = "ruip/_core.cp312-win_amd64.pyd"
    actual = {
        "python": platform.python_version(),
        "numpy": metadata.version("numpy"),
        "scipy": metadata.version("scipy"),
        "modules": {name: digest(package.locate_file("ruip/" + name))
                    for name in lock["engine_fingerprint"]["modules"]},
        "native_core_sha256": digest(package.locate_file(core_name)),
    }
    if actual != lock["engine_fingerprint"]:
        raise ValueError("Installed file hashes or runtime versions differ")
    with (base / "iteration13/scenario_manifest.csv").open(newline="", encoding="utf8") as stream:
        cells = list(csv.DictReader(stream))
    if len(cells) != 297 or any(int(row["formal_reps"]) != 1000 for row in cells):
        raise ValueError("Unexpected design dimensions")
    print(json.dumps({"cells": len(cells), "attempts_per_cell": 1000,
                      "frozen_files": len(lock["frozen_files"]), "installed": actual}, indent=2))


def verified(bundle):
    if digest(bundle / "reports/ruip_v2/iteration14/production_lock.json") != LOCK_SHA256:
        raise ValueError("Unexpected production lock")
    # Start a fresh interpreter in the supplied runtime tree so its locked
    # runner modules have priority over the source release and other checkouts.
    cmd = """from development.gate_s1_gate14 import production as p
import json
identity, rows = p.authorized()
print(json.dumps({'identity': identity, 'cells': len(rows),
                  'attempts_per_cell': p.REPLICATIONS,
                  'versions_and_hashes': p.engine_fingerprint()}))
"""
    record = json.loads(subprocess.check_output([sys.executable, "-c", cmd], cwd=bundle))
    if (record["identity"], record["cells"], record["attempts_per_cell"]) != (IDENTITY, 297, 1000):
        raise ValueError("Unexpected S1 run identity or design dimensions")
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    setup = subs.add_parser("unpack", help="verify the separate archive and extract into a new directory")
    setup.add_argument("archive", type=Path)
    setup.add_argument("directory", type=Path)
    for command in ("inspect", "check", "smoke", "smoke-reference", "run", "summarize"):
        sub = subs.add_parser(command)
        sub.add_argument("directory", type=Path, help="extracted, trusted support directory")
        if command in ("run", "summarize"):
            sub.add_argument("checkpoints", type=Path)
        if command == "summarize":
            sub.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "unpack":
        unpack(args.archive, args.directory)
        return
    root = args.directory.resolve()
    if args.command in ("inspect", "smoke-reference"):
        inspect_files(root)
        if args.command == "inspect":
            return
    else:
        verified(root)
    if args.command == "check":
        return
    if args.command in ("smoke", "smoke-reference"):
        engine = "reference" if args.command == "smoke-reference" else "accelerated"
        command = """import csv, sys
from development.gate_s1 import runner
from development.gate_s1.freeze import OUT, READINESS_NAMESPACE, METHODS
with (OUT / 'scenario_manifest.csv').open(newline='', encoding='utf8') as f:
    rows = list(csv.DictReader(f))
runner.initialize(sys.argv[1])
for endpoint in ('normal', 'binomial', 'cox'):
    row = next(r for r in rows if r['endpoint'] == endpoint)
    fit, _ = runner._one((row, 0, sys.argv[1]), namespace=READINESS_NAMESPACE)
    statuses = {name: fit['methods'][name]['status'] for name in METHODS}
    print(endpoint, statuses)
    if any(value != 'PASS' for value in statuses.values()):
        raise RuntimeError('synthetic readiness fit failed')
"""
        subprocess.run([sys.executable, "-c", command, engine], cwd=root, check=True)
        return
    checkpoint = args.checkpoints.resolve()
    module = "development.gate_s1_gate14.production"
    extra = []
    if args.command == "summarize":
        module = "development.gate_s1_gate14.reporting"
        extra = [str(args.output.resolve())]
    subprocess.run([sys.executable, "-m", module, str(checkpoint), *extra], cwd=root, check=True)


if __name__ == "__main__":
    main()

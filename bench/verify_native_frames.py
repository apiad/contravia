"""Verify the native owner thread stayed out of Python during a desktop run."""

import argparse
import json
from pathlib import Path


def verify(report):
    probe = report.get("frame_probe")
    if not probe:
        raise ValueError("missing native frame probe")
    sites = probe["sites"]
    for site in ("PythonAttach", "WorkerJoin", "CallbackRelease"):
        if sites.count(site) != 1:
            raise ValueError(f"missing or ambiguous probe site: {site}")
    blockers = [sites.index(site) for site in ("PythonAttach", "WorkerJoin", "CallbackRelease")]
    frames = probe["frames"]
    presented = report["presented"]
    if not presented or len(frames) != presented:
        raise ValueError("probe must cover every presented frame")
    for expected, (sequence, counts) in enumerate(frames, 1):
        if sequence != expected or len(counts) != len(sites):
            raise ValueError(f"incomplete probe for presented frame {expected}")
        entries = [sites[i] for i in blockers if counts[i][0] != 0]
        if entries:
            raise ValueError(f"presented frame {sequence}: {', '.join(entries)}")
    return presented


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        frames = verify(json.loads(args.report.read_text()))
    except (ValueError, KeyError, TypeError, IndexError) as error:
        parser.exit(1, f"Native frame verification failed: {error}\n")
    print(f"Verified {frames} presented frames")


if __name__ == "__main__":
    main()

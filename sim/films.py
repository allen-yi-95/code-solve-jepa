"""Verify the five selected films without downloading any archived state or actions."""
import argparse
import hashlib
import io
import json
import sys

import numpy as np

import bridge
import cli
import engine
from bridge import ROOT, require

PROJECT = ROOT.parent
MANIFEST = PROJECT / "examples" / "films.json"
MANIFEST_SHA256 = "5497ff0c0481118eb38c31ccaade2928be97fc8c93f8d137e37b41b190afa128"


def read_manifest():
    require(cli.sha(MANIFEST) == MANIFEST_SHA256, "film manifest changed")
    manifest = cli.load(MANIFEST)
    require(set(manifest["films"]) == set(engine.TASKS), "incomplete task inventory")
    require(cli.sha(PROJECT / "media" / "overview.jpg") == manifest["overview_sha256"],
            "different overview")
    return manifest["films"]


def preflight(task, row):
    sources = bridge.sources(PROJECT / "policies" / task)
    require({k: cli.digest(v) for k, v in sources.items()} == row["modules"],
            "controller package differs from the film")
    require(cli.sha(PROJECT / "media" / (task + ".mp4")) == row["video_sha256"],
            "MP4 differs from the film")
    return sources


def reconstruct(task, row, sources):
    """Run online. Only the trusted evaluator knows the recorded push schedule."""
    world = engine.World(dict(task=task, seed=row["seed"], distribution=row["distribution"]))
    sensor = engine.Sensor(world.m)
    actor = None
    views = ["top"]
    decisions = 0
    history = hashlib.sha256()
    try:
        actor = bridge.Process(task, sources)
        while views is not None:
            rgb = sensor.rgb(world.d, views)
            message = bridge.encode(*world.encoders(), rgb, task)
            action = actor.act(message)
            record = dict(step=world.i, time=world.d.time, views=views,
                          observation_sha256=cli.digest(message), action=action)
            line = json.dumps(record, separators=(",", ":"), allow_nan=False)
            history.update((line + "\n").encode())
            decisions += 1
            views = cli.command(world, action, row["delay"])
    finally:
        if actor:
            actor.close()
        sensor.close()
    score = world.score()
    require(score["success"], "physical task failed")
    require(decisions == row["decisions"] and world.i == row["steps"], "duration mismatch")
    require(history.hexdigest() == row["actions_sha256"], "observations or actions differ")
    with io.BytesIO() as trace:
        np.savez(trace, **world.traces)
        require(cli.digest(trace.getvalue()) == row["trace_sha256"], "state history differs")
    encoded = json.dumps(score, sort_keys=True, indent=2, allow_nan=False) + "\n"
    require(cli.digest(encoded.encode()) == row["score_sha256"], "endpoint or push differs")
    return f"{decisions} decisions, {world.i} physics steps, score and trace match"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=engine.TASKS)
    parser.add_argument("--files-only", action="store_true",
                        help="check media and controller bytes without running physics")
    args = parser.parse_args()
    films = read_manifest()
    tasks = [args.task] if args.task else list(engine.TASKS)
    failures = 0
    for task in tasks:
        try:
            row = films[task]
            files = preflight(task, row)
            status = "files match" if args.files_only else reconstruct(task, row, files)
            print(f"{task}  {status}", flush=True)
        except Exception as exc:
            failures += 1
            print(task, repr(exc), file=sys.stderr, flush=True)
    print(f"{len(tasks)-failures}/{len(tasks)} matched")
    return 2 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(repr(exc), file=sys.stderr)
        sys.exit(2)

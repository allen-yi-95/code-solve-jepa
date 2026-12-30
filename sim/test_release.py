"""Interface and rejection checks. Uses only the five supplied policy packages."""
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import bridge, cli, engine, films


def world(task, seed=0):
    return engine.World(dict(task=task, seed=seed, distribution="iid"))


class ReleaseTests(unittest.TestCase):
    def test_observation_whitelist(self):
        a, b = world("marker"), world("marker", 1)
        self.assertFalse(np.array_equal(a.d.qpos[9:], b.d.qpos[9:]))
        # With no camera requested, the robot sees the same sensor readings.
        messages = [bridge.encode(*w.encoders(), {}, w.task) for w in (a, b)]
        self.assertEqual(*messages)
        self.assertEqual(set(json.loads(messages[0])), {"q", "dq", "cameras", "rgb"})
        q, dq = a.encoders()
        with self.assertRaises(ValueError):
            bridge.encode(q, dq, {"depth": np.zeros((768, 1024))}, "marker")
        with self.assertRaises(ValueError):
            bridge.encode(a.d.qpos[None], dq, {}, "marker")

    def test_bad_commands(self):
        w = world("letter")
        base = {"steps": 1, "ctrl": w.d.ctrl.tolist()}
        for change in (dict(done=True), dict(steps=501), dict(force=[0]),
                       dict(views=["mask"]), dict(ctrl=[np.nan] * 8),
                       dict(steps=True), dict(qpos=[0]), dict(ctrl=[1e8] * 8)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cli.command(w, base | change, None)

    def test_settling_alone_never_passes(self):
        for task in engine.TASKS:
            with self.subTest(task=task):
                self.assertFalse(world(task, int(task == "earbud")).score()["success"])

    def test_invalid_initial_arrangement_cannot_trigger_valid_push(self):
        w = world("perturb")
        w.schedule(300)
        w.advance(np.tile(w.d.ctrl, (535, 1)), [])
        self.assertFalse(w.pre["success"])
        self.assertFalse(w.score()["success"])
        self.assertFalse(np.any(w.traces["wrench"]))

    def test_missing_and_modified_receipts(self):
        with tempfile.TemporaryDirectory(dir=bridge.ROOT / ".cache") as temp:
            p = Path(temp)
            args = SimpleNamespace(out=p)
            with self.assertRaises(FileNotFoundError):
                cli.verify(args)
            cli.write(p / "receipts.json", {})
            cli.write(p / "score.json", {"success": True})
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                cli.verify(args)

    def test_swapped_policy_is_rejected(self):
        manifest = films.read_manifest()
        with self.assertRaisesRegex(ValueError, "controller"):
            films.preflight("cube", manifest["marker"])

    def test_forbidden_sources(self):
        with tempfile.TemporaryDirectory(dir=bridge.ROOT / ".cache") as temp:
            for source in ["import mujoco", "import engine", "from os import getenv",
                           "open('state')", "import socket", "import subprocess"]:
                (Path(temp) / "policy.py").write_text(source)
                with self.assertRaises(ValueError):
                    bridge.sources(Path(temp))


if __name__ == "__main__":
    unittest.main(verbosity=2)

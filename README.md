# Code Solve JEPA

Five robot manipulation examples in MuJoCo. Each controller uses RGB images and robot encoders to plan its next motion. The simulator runs the controller in a separate, read-only macOS sandbox. No trained weights, demonstration trajectories or state recordings are needed to run the tasks.

[![Four moments from each of the five runs](media/overview.jpg)](media/overview.jpg)

## Films

These are **five selected public development cases**. The controllers passed the original endpoint checks on these cases. The two letter tasks start from the same layout. These examples do not measure success on unseen inputs.

| Full recording | Policy | IID seed | Simulation time | Measured outcome |
|---|---|---:|---:|---|
| [Two-arm cube turn](media/cube.mp4) | Strict2 · V5 | 0 | 25.140 s | 88.404° relative turn, base 230.165 mm high with two-finger support |
| [Marker into cup](media/marker.mp4) | Strict2 · V3 | 0 | 10.180 s | 1.420 mm horizontal error, released |
| [Arrange J E P A](media/letter.mp4) | Strict4 · Gentle B | 0 | 51.474 s | All four placed, maximum horizontal error 6.575 mm |
| [Arrange, detect a push and recover](media/perturb.mp4) | Strict4 · Gentle B | 0 | 64.356 s | J moved 133.409 mm and ended 4.997 mm from target |
| [Earbud into case](media/earbud.mp4) | Strict5 · C16_6 | 1 | 7.040 s | 1.171 mm horizontal error, released |

The MP4 files are the complete 1080p, 25 fps, silent renders. Each view shows the same simulation instant. The three-view layout and the tracking camera are for viewing only. Chinese captions in the original renders indicate task and evaluation status. At 500 physics steps per second, the videos sample every 20 steps and retain the exact last state. The last frame adds 40–60 ms to playback. Download the files for local playback if the repository viewer cannot preview them.

## Run locally

Tested on Apple Silicon with macOS 26.7.3, Homebrew CPython 3.12.10, uv 0.11.14 and a working local OpenGL display. The isolation profile uses Apple's sandbox library and Homebrew system paths. Other platforms and headless machines have not been validated. There is no fallback that runs the policy in the simulator process.

Install Python 3.12 and [uv](https://docs.astral.sh/uv/) first. From the checkout root, run the following commands.

```sh
./setup
./run tests
./run films --files-only
./run films
```

Setup installs the exact versions in [requirements.lock](sim/requirements.lock) and [policy.lock](sim/policy.lock) into separate local environments. It checks the bundled Panda files and prepares a read-only working copy. The first installation needs the matching binary wheels from the package index or a populated uv cache. For offline setup, use `UV_OFFLINE=1 ./setup` with that cache available. The code and films use MuJoCo 4.1.0, NumPy 2.6.0, SciPy 1.17.0 and Pillow 13.0.0. No GPU service, credentials, private assets or robot connection are required.

### Verify a film

```sh
./run films --task earbud
```

The [film manifest](examples/films.json) binds each task to its selected controller files, seed, source index, video, observation/action transcript, state history and score hashes. The verification process checks the media and controller bytes, starts at HOME, renders fresh RGB, asks a new policy process for each action and integrates every physics step. It compares SHA-256 digests of the full transcript, the serialized trajectory and the independently recomputed score. `--files-only` skips simulation. All selected cases must match for a zero exit status.

Only the trusted verifier knows the original perturbation timing. For this film it uses the recorded delay of 572 steps after the monitoring request. It never supplies that value to the controller. A fresh run below draws a new delay. The archive hashes in the manifest describe the measured source version. This checkout extracts only the five scene builders and scoring paths it needs, with unused helpers removed and formatting changes. The policy module bytes are unchanged. Runtime, graphics and floating-point differences can cause an exact verification mismatch.

### Record a fresh run

```sh
./run run --task marker --policy policies/marker --distribution iid --seed 0 --out runs/marker-0
./run verify --out runs/marker-0

./run run --task perturb --policy policies/perturb --distribution iid --seed 0 --out runs/recovery-0
./run verify --out runs/recovery-0
```

Use a new output directory each time. The other task names are `cube`, `letter` and `earbud`. The policy folder has the same name as the task. Each recording contains a snapshot of the controller, RGB frames, a timestamped decision log, the full state and control history, the score and file checksums. Keep these local. The `verify` command checks the recording for missing or changed files and re-solves that case. Its checksums establish local consistency. Use `films` for comparisons against the selected published examples. Run and local verification return 0 for a pass, 1 for a physical failure and 2 for a validation or execution error.

## Observation and control

- [policies/](policies/) contains only controller code. Each folder is standalone. `Policy(task).act(obs)` receives robot joint and finger positions and velocities, calibrated camera parameters and the requested RGB frames. There is one initial top view, then optional top, front and side views. Camera resolution is 1024 × 768. Public geometry and joint feedback support forward and inverse kinematics.
- [sim/bridge.py](sim/bridge.py) stages vetted Python modules in an isolated directory and exchanges JSON and raw image bytes. [sim/isolated.py](sim/isolated.py) enables the sandbox before loading the policy. The policy has no simulator handle, object pose, segmentation mask, seed, contact array, future disturbance signal or score feedback. The sandbox is intended for these reviewed modules. Do not use it to execute arbitrary untrusted programs.
- [sim/engine.py](sim/engine.py) owns the physical state. The arms receive normal position commands. The cube's supporting gripper also uses bounded motor force. Gentle B offsets joint targets using encoder readings and a nominal static gravity model. C16_6 uses position commands with encoder feedback. No simulated arm bias force is read or injected.
- [sim/original.py](sim/original.py) evaluates actual final poses and contacts after a fresh forward calculation. For recovery, the evaluator first checks the arrangement, applies a 35-step physical push to J and waits 200 steps. Success requires at least 20 mm of displacement and a correct final arrangement.

## Limits and known failures

The cube has a single passive face hinge. The marker, earbud, letters and grippers use approximate collision shapes. The RGB methods rely on visible silhouettes, ordinary surface colors, fixed calibration and ideal encoders. Hardware transfer and long-term stability have not been evaluated.

MuJoCo soft contacts allow overlap. The two Gentle B films reach 1.307 mm between fingers and letters. After the push, J briefly reaches 4.251 mm of overlap with the table. In the earbud film the finger overlap reaches 3.714 mm and the initial tip onto the table reaches 5.027 mm. The open lid contributes a small amount of support after release. A successful placement score does not imply collision-free motion.

Broader initial positions and yaw can defeat the same controllers. The following two development cases reproduce known failures. Both the run and local verification return 1.

```sh
./run run --task cube --policy policies/cube --distribution broad --seed 2020 --out runs/cube-wide
./run verify --out runs/cube-wide
./run run --task earbud --policy policies/earbud --distribution broad --seed 2022 --out runs/earbud-wide
./run verify --out runs/earbud-wide
```

The cube lost its upper grip and turned only 2.793°. The earbud missed the socket by 116.513 mm horizontally. These two checks are selected counterexamples, not a randomized benchmark.

## Attribution

See [licensing and model provenance](NOTICE.md) and the bundled [Panda model license](third_party/franka_emika_panda/LICENSE).

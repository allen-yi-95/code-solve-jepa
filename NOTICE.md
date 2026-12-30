# Licensing and provenance

## Project code and films

This is a private research release. The project-specific policies, simulator integration, tests, documentation and rendered examples remain with their respective rights holders. No public license or permission for further distribution is granted here. Obtain permission before sharing those materials elsewhere.

The five silent films and the overview come from the project's own simulation and rendering pipeline. They show the selected runs listed in the [film manifest](examples/films.json). No third-party demonstration footage, soundtracks, model weights or motion recordings are included.

## Panda robot

The [bundled model](third_party/franka_emika_panda/) consists of the unmodified `panda.xml`, its 67 mesh files and the accompanying [Apache License 2.0](third_party/franka_emika_panda/LICENSE). The upstream [MuJoCo Menagerie Panda description](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda) identifies the model and license, and describes its derivation from Franka Emika's URDF. Every bundled file was matched to the corresponding upstream Git blob at that revision.

The simulator constructs task-specific scenes in memory, including alternate gripper geometry for narrow objects and a second arm for the cube. These scene choices belong to this project. The vendored model files are unchanged.

To restore a damaged checkout, restore the tracked `third_party/franka_emika_panda` folder or retrieve only `LICENSE`, `panda.xml` and `assets/` from the pinned revision above. [sim/assets.json](sim/assets.json) contains the SHA-256 inventory. Run setup in a fresh checkout to verify and stage a new read-only copy.

## Dependencies

Python, uv and the packages listed in the two lock files are installed separately. Their own licenses apply. No interpreter, virtual environment or installer cache is distributed.

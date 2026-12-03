# PropHunt browser prototype

A local single-player proof of concept using the captured room and extracted Gaussian regions. It demonstrates gameplay plumbing and a review-assisted asset workflow. Automatic regions are **unverified candidates**, not semantic object detections.

## Run

From the parent directory, double-click `StartPrototype.cmd` on Windows, or run:

```bash
python run_game.py
```

The launcher serves `game/dist/` on `http://127.0.0.1:4173/`. Keep its terminal open while playing. It builds the app on first use if necessary; that first build needs Node.js and npm. If using a Git clone, install Git LFS and run `git lfs pull` first so the PLYs contain actual data.

For development:

```bash
cd game
npm ci
npm run dev
```

For a fresh production build after editing source:

```bash
npm run build
```

The game needs a browser with WebGL2. No Python GPU libraries, COLMAP, camera SDK, login, or remote GPU server are needed to play the prepared demo. Python's standard library serves the built app locally. Dependencies and the data are served locally after installation.

## Play

- **Explore:** try movement, pickup, throwing and morphing without a timer.
- **Seek:** one movable copy contains a simulated hidden player. Aim at copies and click to inspect. Wrong guesses cost time.
- **Hide:** morph during the preparation countdown, then stay still while a simple practice seeker patrols. Moving in its view or remaining human builds suspicion.

| Input | Action |
|---|---|
| WASD | Move |
| Mouse / drag | Look; double-click the scene to capture the mouse |
| Space | Jump |
| E | Grab / drop a nearby targeted copy |
| Q | Throw a held copy |
| F | Morph into the targeted or library-selected prop; press again to become human |
| V | First/third-person camera |
| R | Reset player and movable-copy positions |
| Escape / Menu | Pause |

The visible buttons provide nearby grab, throw, jump, morph and reset. On narrow screens, directional buttons support movement. Movable instances are **copies** of extracted regions, scaled to a manageable size; the original visual scan stays in place. This avoids claiming completion of surfaces hidden behind the captured objects.

## Review and extract usable props

1. Open **Prop library** and select a region. Give it a display name. Mark it reviewed only after checking that it is a usable object.
2. Use **Spawn** to add a movable copy. Three copies are initially available; the limit is twelve.
3. If automatic grouping is inaccurate, open **Extract**. Choose **Pick center in the scan**, then click the object. Drag to orbit if needed. Shift-clicking the scan is also supported.
4. Adjust the selection box's center and dimensions. Choose **Extract and add prop**. Selections under ten Gaussians or over 80,000 are rejected with a message.
5. Review the new candidate, spawn it, or download its PLY. Export prop reviews to retain names, review status, bounds, frame data, and source-index provenance.

Custom extraction copies complete records from the cleaned preview scene without modifying positions, log-scales, rotations, opacity logits, or spherical harmonics. The index map links each retained record to the original source file. The full original and the lossless partition exports remain available separately. Custom prop geometry stays in the current tab until downloaded; save it before closing or reloading. Review names/status are stored locally under this capture's checksum.

## Alignment and collision

The room is unscaled. The default orientation treats the largest fitted plane as a **suggested** floor; the exported up-axis may also be tried from **Room**. Source +Z, +Y, -Y and -Z alternatives are provided. A floor adjustment shifts the common scene origin. Applying alignment changes resets practice-room objects.

The physics room uses a provisional rectangular floor and boundary walls. Movable copies have box colliders; players use a capsule that changes size when morphing. Enable **Show collision shapes** to review them. These are not a reconstructed watertight room mesh. Original furniture and architectural details do not yet have precise collision surfaces. Use measured scale and reviewed colliders before treating this as a physically accurate map.

## What is implemented

- Actual Gaussian rendering of the cleaned capture and separate, moving Gaussian assets.
- Capsule movement, jumping, boundary collision, and rigid-body pickup/drop/throw.
- First/third-person camera and prop appearance morphing.
- Timed seek and hide practice modes with explicit win/lose states.
- Region library, human review, box selection, PLY export, metadata export and source indices.
- Editable orientation and floor offset, plus collider overlays.

## Remaining project work

- Better capture coverage and Gaussian cleanup: this source has holes and floaters from limited input.
- Trained multi-view instance segmentation and classification. SAM, GARField and semantic recognition have not been run here.
- Detailed room collision geometry, navigation, and object-specific collider refinement.
- Shared multiplayer state, custom photo-to-avatar generation/rigging, and convincing completion of unseen surfaces.

The practice seeker is a simple scripted patrol, not a trained agent. This prototype is single-player and does not implement the proposal's co-op networking.

## Checks

```bash
npm test
npm run build
```

The Node tests cover floor/wall collision, jumping, morph collider size, pickup/throw/reset, frame round trips, PLY integrity, and malformed input. The parent Python tests cover robust plane recovery, clustering, frame handedness, and exact record export. Run those with `python -m pytest -q tests/test_segmentation.py` from the parent directory.

Browser QA verified room loading, movement, jump/throw counters, pickup, morphing, orientation controls and a custom selection containing 21,529 Gaussians. Source appearance is limited by reconstruction quality; this does not claim semantic segmentation accuracy.

Rendering uses [Spark](https://sparkjs.dev/docs/) and [Three.js](https://threejs.org/); physics uses [Rapier](https://rapier.rs/docs/user_guides/javascript/getting_started_js/). Their package versions are pinned in `package-lock.json`.

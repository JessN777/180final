# Room splat inspection and segmentation

The source is a nerfstudio splatfacto Gaussian export. It has **no real-world scale**: all coordinates and length thresholds use arbitrary splat units.

## Get the project

Install Git with Git LFS first. Playing a prepared build needs Python 3.10+ and a WebGL2 browser. A first build from the repository also needs Node.js 20.19+ or 22.12+ and npm.

```bash
git lfs install
git clone https://github.com/JessN777/180final.git
cd 180final
git lfs pull
cd prophunt
```

On Windows, double-click `StartPrototype.cmd` in this folder. On other platforms, run `python run_game.py`. The first launch installs the pinned browser dependencies and builds the game if needed. Keep the server terminal open while playing. A GitHub source ZIP can contain LFS pointers, so cloning with Git LFS is the supported route for getting the assets.

## Start the browser prototype

Double-click `StartPrototype.cmd` on Windows, or run `python run_game.py` from this directory. Keep the server window open while playing. The launcher opens the local browser game and builds it on first use when necessary; a first build requires Node.js and npm. A prepared production build is available in the local working copy.

The prototype supports movement, jumping, pickup/drop/throw, prop appearance morphing, and timed single-player seek/hide practice. The workbench lets you review candidates, adjust room orientation and the provisional floor, select a tighter object box, and export a PLY with source-index provenance. See [game instructions and limitations](game/README.md).

## Segmentation results

| Output | Count |
|---|---:|
| Original Gaussians | 244,448 |
| Plane candidate groups | 8 |
| Other geometric regions | 29 |
| Gaussians in plane groups | 136,782 |
| Gaussians in other regions | 60,711 |
| Gaussians in the uncertain set | 46,955 |
| Rendered Gaussians after stricter preview filtering | 181,192 |
| Automatic candidates available in the game | 8 |

`outputs/segmentation/` contains 38 separate PLYs (including `uncertain.ply`), their source-index arrays, `segments.json`, `segment_counts.csv`, and `labelled_overview.png`. The partition accounts for every original Gaussian exactly once. Exported records were checked against the source without changing their attributes. The cleaned game preview is a separate subset; full partition exports retain all source data.

The groups are geometric candidates. No semantic model was run, and no automatic object-classification accuracy is claimed. The original source still contains holes, floaters and broad Gaussians, so visual quality and final prop boundaries need review.

## Reproduce the processing

```bash
python -m pip install -r requirements.txt pytest
python scripts/inspect_ply.py --input data/splat.ply --output outputs
python scripts/segment_room.py
python -m pytest -q tests/test_segmentation.py
```

The segmentation uses CPU NumPy/SciPy. It does not require access to the unavailable remote GPU environment. To retrieve PLYs from a Git clone, install Git LFS and run `git lfs pull` before processing or playing.

## Gameplay target

The project aims to turn a captured space into a PropHunt-style map. The segmentation work therefore needs to support a static architectural shell and separately selectable prop instances. Hiders can copy a validated prop's appearance; seekers can pick up or throw a prop using the game's physics system.

The intended asset handoff is:

- Static room geometry for the visual background, with separate collision geometry for traversal.
- One Gaussian PLY per candidate prop, preserving the original attributes and shared coordinates.
- Instance metadata: stable ID, source Gaussian indices, bounds, a pivot, and a role such as `static`, `prop_candidate`, or `uncertain`.
- An object class and confidence only when supported by a classifier or human review. A spatial cluster alone is not an object-class prediction.
- Simple collision proxies for the game engine, reviewed separately from visual segmentation.

Plane fitting can help isolate the room shell. Object-level multi-view masks and review are needed to turn remaining clusters into usable prop instances. A practical first demonstration is one room with a few verified props, character traversal, pickup, and one prop-morph interaction. Custom avatars, multiplayer, and completion of newly exposed surfaces remain separate parts of the larger proposal.

Because this scene is unscaled, use one documented game-unit convention for the room, props, colliders, movement speed and gravity, or calibrate against a measured distance. Keep every asset under the same scene transform. Gaussian segmentation itself does not create collision meshes or reveal surfaces missing from the scan.

## Source

- [Original Drive file](https://drive.google.com/file/d/1qRomihPiw4JU1-ehgB4_nI6t-OVV8eXr/view)
- Original filename: `splat.ply`
- Size: 60,624,697 bytes (57.82 MiB)
- Vertices/Gaussians: 244,448
- Encoding: binary little-endian, 62 float32 properties per Gaussian
- SHA-256: `4a6f469edeb04df9b5de1df773e11426169538f7d616fa223a1f4f0ad3402e76`
- MD5: `84e9938b60060dd7d03827b81307e980` (matches Drive metadata)
- Training coverage: 153 frames, as supplied by the owner.

## Layout

```text
data/splat.ply            # untouched source, no scripts in this directory
scripts/inspect_ply.py    # validates the header and body; reports properties and statistics
scripts/segment_room.py   # lossless geometric grouping and preview asset preparation
outputs/inspection.json  # full header, checksums, attribute ranges, and non-finite counts
outputs/inspection_overview.png
outputs/segmentation/    # separate PLYs, indices, counts and labelled overview
game/                    # browser renderer, physics, controls, tests and generated assets
run_game.py              # standalone local server / optional first-time build
StartPrototype.cmd       # Windows launcher
```

Run from this directory using the existing Python environment:

```bash
python scripts/inspect_ply.py --input data/splat.ply --output outputs
```

Inspection needs NumPy, SciPy, and Matplotlib. The source file is never modified.

## Inspection findings

All scalar attributes are finite. The PLY stores position, zero-exported-normal fields, 3 SH DC coefficients, 45 higher-order SH coefficients (degree 3), opacity logits, three log-scales, and four quaternion components. Opacity is activated with a sigmoid and scales with an exponential for inspection. Raw quaternion components are retained; a renderer should normalize them before use.

There are spatial outliers far beyond the dense scene. For example, the full X range is approximately -73.84 to 58.16, while its 5th–95th percentile interval is approximately -0.338 to 0.566. A few Gaussian scales are also far larger than the typical splat. These deserve separate inspection before fitting room planes. The preview shows Gaussian centers with approximate SH DC colour, **not** a Gaussian rasterization. Its zoom excludes extremes from the displayed axes but does not delete or relabel any points.

## Segmentation approaches

1. **Geometric planes and clustering (recommended first pass).** Fit supported room planes with RANSAC, then cluster the remaining Gaussian centers. Select thresholds relative to scene extent and local spacing. Preserve all original properties, coordinates and source indices in each output; retain uncertain points separately. Geometry gives structural groups, not verified object identities.
2. **Learned multi-view masks.** Render views, generate consistent SAM-style masks, then associate them with Gaussians. [Gaussian Grouping](https://arxiv.org/abs/2312.00732) learns identity features from masks; [SAGA](https://github.com/Jumpat/SegAnyGAussians) learns affinity features using masks and camera data. These are additional training pipelines rather than a pretrained semantic label field already present in this PLY.
3. **Interactive cleanup.** Use [SuperSplat selection](https://developer.playcanvas.com/user-manual/supersplat/editor/editing-splats/) to isolate regions and [export visible splats as PLY](https://developer.playcanvas.com/user-manual/supersplat/editor/import-export/). This is useful for reviewing uncertain clusters or removing floaters manually.

For the gameplay target, use a hybrid workflow: geometric segmentation for an initial shell/candidate split, followed by multi-view object masks and manual validation for interactive props. [GARField](https://www.garfield.studio/) is the proposal's reference for hierarchical grouping; it learns an affinity field from posed images and masks. The existing exported PLY contains appearance and geometry attributes, not that trained grouping field. No method recovers surfaces absent from the reconstruction, and spatial clusters must not be presented as confidently recognized objects.

## Current status

Download, inspection, geometric partitioning, and the local browser prototype are complete. Twelve new automated tests passed. Browser QA checked actual Gaussian rendering, movement, jumping, pickup/throw, morphing, orientation controls and custom extraction; the standalone production build also reached play mode without console errors. `outputs/verification.json` records the complete partition and byte-preservation checks.

Use Git LFS for every `*.ply` when publishing this directory; ordinary Git should store the scripts and reports.

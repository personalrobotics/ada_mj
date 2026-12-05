# Fresh-seed lift evidence on MuJoCo 4.0.1

This is the fresh-seed run of [`../fresh-seeds/`](../fresh-seeds/README.md), repeated after
the move to MuJoCo 4.0.1 (#59). The same seeds, grips and runner ran from a clean
checkout. The 3.14.0 run stays as it was.

## The run
- **Declaration:** as before. Seeds 1000–1029 with the `enveloping` and `fingertip` grips,
  60 runs of `ada-lift --seed S --grip G --record <dir>`. A run is held if the grasp
  succeeded and the cylinder has risen at least 5 cm at the end of the 10 s hold.
- **Code:** ada_mj `5e4da74e5ac54edaf34cd932e7837b9f88ebc509`, with a clean tree, synced
  with `uv sync --locked`.
- **Key versions:** MuJoCo 4.0.1, sscbirrt 4.0.0, sstsr 4.5.0, numpy 2.5.4, ssrobot
  c012b5c, ssgrasping 0fc4870, ada_assets fe6e46b. The rest are pinned by the lock.
- **Host:** macOS 26.6.2 on arm64, 2026-12-05, the platform of the 3.14.0 run.
- **Runner:** [`../fresh-seeds/evidence_run.py`](../fresh-seeds/evidence_run.py), unchanged
  (sha256 `e77a3c5c8816f5413cc6b789b21a75525933eb44f76f1e273d1c240317c4c310`).
- **Outputs:**
  - [`run.log`](run.log): the command, the commit, the versions, and one line per run.
    All 60 runs exited 0.
  - [`summary.json`](summary.json): every run, and the counts for each grip (sha256
    `6abeab2739f0d2ff8f09f11725c355eae9bfdd796edf621c9f1762beee7748ce`).
  - `<grip>/seed-<S>/lift.json`: each run's full report.

## Results

| Grip | MuJoCo | Grasp succeeded | Held | Height when held | Largest tilt over the hold (median / max) |
|---|---|---|---|---|---|
| enveloping | 3.14.0 | 30/30 | 30/30 | 59.1–61.5 mm | 5.4° / 6.7° |
| enveloping | 4.0.1 | 30/30 | 30/30 | 59.1–61.3 mm | 5.8° / 7.0° |
| fingertip | 3.14.0 | 30/30 | 24/30 | 55.4–62.7 mm | 11.2° / 14.7° |
| fingertip | 4.0.1 | 30/30 | 24/30 | 60.1–62.8 mm | 11.5° / 14.7° |

Every seed has the same outcome under both versions.

- **The same six fingertip seeds report success without lifting:** 1000, 1005, 1009,
  1011, 1013 and 1029. On 3.14.0, seed 1011 flung the cylinder off the table. On 4.0.1
  it is left standing, risen −0.1 mm.
- **The lowest held fingertip lifts rise about 6 mm more** (seeds 1019, 1022 and 1026),
  because the cylinder sags less in the fingertips.

## Attribution

This run changes the code as well as MuJoCo: ssrobot e1761b1 → c012b5c and ssgrasping
cdab288 → 0fc4870. To separate the two, the same runner also ran with today's code on
MuJoCo 3.14.0: ssrobot 402b9c2, ssgrasping 4d4ebda, sscbirrt 3.16.0, ada_assets 0703586.
That run reproduced `../fresh-seeds/summary.json` exactly, all 60 runs. The differences
above are therefore MuJoCo 4.0.1's.

## Reproduce

```bash
git clone https://github.com/personalrobotics/ada_mj && cd ada_mj
git checkout 5e4da74e5ac54edaf34cd932e7837b9f88ebc509 && uv sync --locked
python3 evidence/fresh-seeds/evidence_run.py "$PWD" runs/<new directory>
```

On macOS arm64, `summary.json`'s runs are expected to match byte for byte; two runs of
this stack, at 3c02026 and at 5e4da74, gave identical runs. On another platform, compare
the counts, not the bytes.

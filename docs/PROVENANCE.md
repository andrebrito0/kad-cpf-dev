# Provenance of the results

How the results in the deposit (and in `runs/`) were produced. Every run of the engine also records this in
`runs/<tier>/manifest.json` (one entry per launch: start and end, machine, number of workers, git commit and whether the
working tree was clean, package versions); the integrity checks of each tier are in `runs/<tier>/checks.txt`.

## Machines and software

| machine | used for | system |
|---|---|---|
| `turing` | tiers A, C and D (both halves), gates, timing pilot | Linux server, 256 cores, per-user core limit (20 by default; 40-60 by arrangement during tier A) |
| `taylor` | tier B | Linux server, shared; 22 workers |
| macOS laptop | the paper's tables, figures and numbers (`paper/make_all.py`) from the tier outputs | |

Python 3.12.3 on both servers, with numpy 1.26.4, scipy 1.15.3, pandas 2.2.3, numba 0.61.2, aeon 1.1.0, joblib 1.5.2
(identical in every manifest). Full lists: `requirements-lock.txt` (servers), `requirements-lock-macos.txt` (laptop).
Every launch ran from a clean working tree (`dirty: false` in every manifest).

## Runs

| tier | machine | launches | first start | finished | workers | commits |
|---|---|---|---|---|---|---|
| A (main benchmark) | turing | 12 | 2026-11-05 | 2026-11-28 | 18 to 60 | `77ac839`, `834faa9`, `8bafbd8` |
| B (contamination variants) | taylor | 1 | 2026-11-28 | 2026-12-04 | 22 | `de86468` |
| C (raw series) | turing | 1 | 2026-11-30 | 2026-12-03 | 58 | `ff7546c` |
| D, z-normalised | turing | | | 2026-11-28 | | |
| D, raw | turing | 1 | 2026-12-03 | 2026-12-03 | 58 | |

Notes, all logged in the deviations log of [`SAP_AMENDMENT_01.md`](SAP_AMENDMENT_01.md) (section 9) where they changed the plan:

* **Tier A was relaunched several times.** The engine resumes: finished tasks are kept and only missing ones run, so a
  relaunch changes the number of workers, not the results. The commits between launches changed the strawman's end
  handling (before any strawman result was kept: its tuning was redone) and lifted the length cap (the long datasets were
  then added; no finished result changed).
* **Two unplanned reboots of turing (8 November)** left four result blocks of tier A truncated or empty. They were found
  by the integrity checks, deleted and recomputed; the block writer was then made crash-safe (`fsync` before the atomic rename).
* **Tier B ran on a second machine.** Its tuning comes from tier A: the tuning cache (`runs/tuning/znorm/`) was copied from
  turing to taylor at the same commit before tier B started. Run times are not compared across machines.
* **The paper outputs were built on another machine** from copies of the tier outputs (`rsync`, then `paper/make_all.py`);
  the results deposit is a subset of those copies, and `tests/test_deposit.py` checks that it rebuilds the same outputs.

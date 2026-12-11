# Running the experiments on a server

Protocol: [`SAP_AMENDMENT_01.md`](SAP_AMENDMENT_01.md). The scripts were written for a shared Linux server with a per-user core
limit: every script enforces it (`KAD_MAX_CORES`, default 20; set it to what you may use) and runs one tier at a time, under
`nice -n 10`. The results were produced on two such servers (see [`PROVENANCE.md`](PROVENANCE.md)).

## 0. Once

On your own computer, download `UCRArchive_2018.zip` from <https://www.cs.ucr.edu/~eamonn/time_series_data_2018/> (the password is on
that page), then:

```bash
rsync -avz --progress ~/Downloads/UCRArchive_2018.zip <server>:~/
```

On the server:

```bash
git clone <this repository's URL> ~/kad-cpf
cd ~/kad-cpf
scripts/setup_server.sh ~/UCRArchive_2018.zip     # venv, unzip (asks the password), data checks, gate 1
```

`data/prepare_ucr.py` must end with `OK` (128 datasets, adjusted versions clean), and the dataset files it writes must be identical
to the committed ones (`git status` clean).

## 1. Gates and pilot

```bash
scripts/launch.sh configs/S0_gate.yaml            # 4 small datasets, minutes
pytest -m data                                    # gate 2: data + reproduction of the shipped scope50 rows
scripts/launch.sh s1-diff                         # gate 2b: engine vs benchmark.py (raw, B variants, adjusted data)
scripts/launch.sh s1-resume                       # gate 2c: kill-and-resume = uninterrupted (after s1-diff finishes)
python -m experiments.scenarios.run_all --scope runs/S0/S0_gate/test_spike_mag6 --sample test --n-jobs 18 --out runs/S0/scenarios
pytest -m data -rs                                # all data gates, incl. 2d (scenarios vs v1)
scripts/launch.sh configs/S2_pilot.yaml           # timing pilot, about a day at most
python -m experiments.engine.project --pilot configs/S2_pilot.yaml --config configs/A_main_znorm.yaml \
    --apply-fallbacks runs/A_fallbacks.json --cap-days 14
git add runs/A_fallbacks.json && git commit -m "tier A fallbacks (SAP 8)" && git push
```

## 2. Tiers, in order

| step | command | then |
|---|---|---|
| A | `scripts/launch.sh configs/A_main_znorm.yaml` | `python -m experiments.engine.checks configs/A_main_znorm.yaml` |
| D | `scripts/launch.sh scenarios-znorm` | |
| B | `scripts/launch.sh configs/B_variants_znorm.yaml` | checks |
| C | `scripts/launch.sh configs/C_raw.yaml` | checks |
| D raw | `scripts/launch.sh scenarios-raw` | |

While a tier runs: `scripts/status.sh configs/<tier>.yaml`. Without tmux, `launch.sh` starts a detached background
process instead: follow it with `tail -f logs/<latest>.log`, stop it with `kill -- -$(cat logs/kad_<tier>.pid)`.
With tmux: `tmux attach -t kad_<tier>`, then `Ctrl+C`.
Relaunching the same command resumes (finished tasks, tuning results and CSVs are kept).

## 3. Where things land

```
runs/tuning/<norm>/<dataset>/<measure>.json     tuned parameters (shared by A, B, D)
runs/<tier>/<contamination>/<dataset>.csv       results, benchmark.py columns + tune_n, fallback, adjusted
runs/<tier>/manifest.json, checks.txt           provenance, gate 3
runs/D_scenarios_*/agg/                         scenario aggregates
runs/*/_work/                                   per-task files (large; never copied back)
```

Copy the results to another computer (run there), then build the paper outputs with `python -m paper.make_all`:

```bash
rsync -avz --exclude '_work' --exclude '_errors' <server>:~/kad-cpf/runs/ ~/kad-cpf/runs/
```

A tier may run on a second server if the tuning cache `runs/tuning/` is copied to it first and both run the same commit
(tier B did; see `PROVENANCE.md`). Copy the tier's output folder back before building the paper outputs.

## 4. If something fails

* A task error is logged in `runs/<tier>/_errors/` and the rest continues; fix, then relaunch (only missing tasks run).
* Killed for memory: lower `work_target` in the config (smaller blocks); finished blocks with the old size are ignored, not mixed.
* Every change of plan goes into the deviations log, section 9 of the SAP amendment.

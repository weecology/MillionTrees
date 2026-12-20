Run one cycle of the experiment program described in `experiments/README.md`. Read that file first; it defines the card format, the dev metric, the budget and what agents may touch. Work from the main checkout on branch `canopyrs-sota-experiments`; stop and say so if you are on any other branch.

## Step 1 — Collect results

For every card in `experiments/ideas/` with `status: running`:

1. Check each job ID in `jobs` once with `sacct -j <id> --format=JobID,State,Elapsed,ExitCode`.
2. Still pending or running: leave the card alone. Do not poll or schedule a wakeup.
3. Failed: read the `.err` log, record the cause in the card's **Result**, set `status: blocked`, and append a RESULT entry to `JOB_LEDGER.md`.
4. Completed: read the result file, extract the NEON MultiTemporal dev numbers defined in the README (recall, predictions per image, recall at IoU 0.6), and compare to the card's parent. Write `notes/experiments/E###.md` (what ran, numbers versus parent, interpretation, the next idea it suggests), fill the card's **Result** and `dev_recall`, set `status: done`, and append a RESULT entry to `JOB_LEDGER.md`. A negative result is `done`, with its interpretation.

Do not evaluate on the final-report sources (other out-of-distribution test sources, Allen/Frey validation) unless the card says it is a leaderboard candidate.

## Step 2 — Choose tonight's experiments

List cards with `status: ready` whose `depends_on` are all `done`. Take them in ID order up to the nightly budget in `experiments/README.md`. If none are ready, report that and go to Step 4. Never start a `proposed` card; promotion to `ready` is the user's decision.

## Step 3 — Launch

For each chosen card, start one agent with `isolation: "worktree"` on branch `exp/E###-<slug>`. Give it the full card text and these rules:

- Implement only what the card's **Design** describes. Put configs and sbatch scripts in `experiments/runs/E###/`.
- New training sbatch scripts `source scripts/slurm_mem_probe.sh` after the `cd`; run `scripts/slurm_mem_audit.py --check` on every script before submitting.
- Check `squeue` for a same-name job before `sbatch`.
- Set a Comet name following the CLAUDE.md scheme with the card ID as the purpose token.
- Run a smoke test (1 epoch or a few batches) before any job longer than 2 hours.
- Commit on the experiment branch. Do not merge, do not edit any card, do not touch `main`.
- Report back: job IDs, the script submitted, output paths, and anything that deviated from the card.

When each agent reports, append one `JOB_LEDGER.md` entry per job ID from the main checkout, with `Why:` starting `[E###]`, then set the card to `status: running` and fill `jobs`.

## Step 4 — Close the cycle

Run `uv run python scripts/experiment_board.py`, commit the card, report, ledger and board changes on `canopyrs-sota-experiments`, and give the user a short summary: results collected, experiments launched with job IDs, cards waiting for approval, and any backlog idea worth promoting given tonight's results.

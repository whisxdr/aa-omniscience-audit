# Artifact — Specified but Not Computed

Reproduction package for the paper. Everything here is derivable from the two frozen
inputs in `data/frozen/`; no network access is required and no model is queried.

## Reproduce

```
python code/check_reproducibility.py
```

Copies `code/*.py` and the frozen snapshot into a temporary tree, runs the pipeline
there, and compares every output byte-for-byte against `data/derived/`. Exits 0 on
success. Writes nothing into this directory.

Expected output: `identical : 27/27`, `verdict : PASS`.

Note: `check | tail` returns the pipe's status, not the script's. Read `$?` directly
if you are scripting it.

## Frozen inputs

| file | sha256 |
|---|---|
| `data/frozen/aa_omniscience_2026-10-27.csv` | `6a680c177ffaf6a3068f9aaf11f83c78a771521c9f62284a9a01e01be19ebad4` |
| `data/frozen/aa_omniscience_public_questions_2026-10-27T033231Z.csv` | `1e04603dafa3bd0d16d8151f07a5eb74c43d90c3a85d2fca120da2359174d02f` |

The first is the leaderboard snapshot the audit is about, 27 rows. The second is the
600-item public question set, included because the paper discusses it but not used by
the census.

`data/backup/` holds a second copy of both, with `BACKUP.json` recording the expected,
live and backup digests. It exists so that a corrupted working copy can be restored
and verified; the checker tests it on every run.

## Layout

```
code/            analysis scripts; ROOT is resolved relative to __file__
data/frozen/     the two inputs above, pinned by digest
data/derived/    every artefact the scripts produce (27 files)
data/backup/     verified duplicate of the frozen inputs
data/external/   the archived benchmark documentation the paper quotes
                 (the benchmark paper itself is not redistributed here: it is
                 public at arXiv:2511.13029, and its licence does not clearly
                 permit third-party redistribution in a CC BY 4.0 archive)
data/manifest_2026-10-27.json   retrieval record for the leaderboard page
```

## Which script produces what

| script | role |
|---|---|
| `analysis_rank_stability.py` | the census, correlations, displacement, sign check; writes most of `data/derived/` |
| `analysis_grid_resolution.py` | adjacent-rank gaps and sampling margins |
| `analysis_openweight_subset.py` | open-weight subset; independently recomputes the census |
| `comparator_inversions.py` | the five normalisations, the partial-share swing, and the diagnostics |
| `rank_gap_table.py` | independent cross-check of the gap table |
| `check_reproducibility.py` | clean-room rebuild and byte comparison |

Deterministic throughout; the bootstrap uses seed 20261027.

## What is not here

A pilot re-scoring open-weight models was designed and deferred. It was never run, produced
no artefact, and its scripts are deliberately **not** included here: shipping code that has
never executed invites the reader to treat it as evidence. The paper records the deferral in
its limitations.

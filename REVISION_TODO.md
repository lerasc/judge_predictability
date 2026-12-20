# Revision: open items to run and check locally

Working notes for the minor revision (AI & Law). Delete this file before merging into `main`.

## Code on this branch

- `revision_analyses.py`: all new analyses of the revision. Run with
  `JUDGE_PREDICTABILITY_ROOT=/path/to/repo/ python revision_analyses.py`
  (root ends with `/`, contains `data/features/features.parquet`). Results go to `data/revision/`.
  Already run once; the numbers in the manuscript and response letter come from that run.
- `idb_outcome_summary.py`: **not yet run** (needs the raw IDB files). Run
  `python idb_outcome_summary.py /path/to/IDB/raw/` and paste the overall shares into the red
  placeholder in the response to Reviewer Comment 8 (`reviewer_response.tex`, search for `\red{[Share of IDB`).
  Optionally add one sentence to the Methods (Data, IDB paragraph).

## Decisions taken (20 Dec)

- Keep the counts reported in the paper (31,222 / 302,986 / 2,403) and the per-judge SI tables as they are.
- Do not regenerate Figure 5; the SI reports the version in which each case is predicted once.
- Do not mention or offer the code in the letters; do not merge this branch for now.
- Keep the title; a possible change is to be discussed between the authors.
- Not reported in the paper: controls-only baseline and held-out-judge results (files in `data/revision/`).

## Final checks before submission

- Read through `main.tex` and `reviewer_response.tex`; go through the orange notes boxes.
- Compile with the full TeX setup (the previews were built without `newtxmath`).
- Set `\showmetafalse` in `reviewer_response.tex`; make sure no `\red{...}` placeholder remains.

Code to reproduce the results from the paper **Early Career Citations Capture Judicial Idiosyncrasies and Predict Judgments**.

File overview and instructions: 

Set up the environment with the `enviornment.yml` and activate with `conda activate judge_prediction`.

Inside `routines.py` we store various routine functions. To reproduce our results, the file path inside the function 
`get_project_folder` needs to be adjusted to point to the folder in which this repository is stored. Download the 
`features.parquet` file (available upon request from slera@mit.edu) and place it inside the subfolder `./data/features/`.
Now all subsequent files can be executed to reproduce our results. 

Inside `case_assignment.py` we test whether or not cases are assigned to judges at random.

Inside `case_classifications.py` we predict the outcome of cases (whether plaintiff won or not) as a function of judge
characteristics and past citations. This represents the core our analysis.

Inside `data_quality_checks.py` we further test the sensitivity of our results with respect to data quality. 

Inside `classification_analysis.py` we run additional analyses to cross-check our results. 

Inside `visualizations.py` we aggregate several plotting routines to produce the paper figures.

Inside `revision_analyses.py` we run the additional analyses of the revision: summary statistics of the outcome labels,
the dispersion of win rates under a stratified null model, judge-level labeling errors, regressions with standard
errors clustered by judge, judge-level regressions of judge characteristics on citation embeddings, comparisons with
judge indicators and with held-out judges, and a replication with the IDB labels. Because the citation features are
identical across the cases of a judge, this file loads them once per judge, which keeps memory use low.

Inside `idb_outcome_summary.py` we compute the shares of plaintiff wins, defendant wins, mixed, unknown, and missing
outcomes in the raw IDB civil data (run with the folder of the raw IDB files as argument). This needs the raw IDB
files, which are not part of `features.parquet`.

Instead of editing `get_project_folder`, the root folder (ending with `/`) can also be set with the environment
variable `JUDGE_PREDICTABILITY_ROOT`.

Reach out to slera@mit.edu in case of issues.
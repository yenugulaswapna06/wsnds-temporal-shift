# Computational environment

## Recorded at run time

From `results/run_config.json`, written by `wsnds_paper1_v3.py`:

- scikit-learn 1.6.1
- 374,661 records, no subsampling
- seeds 0–9
- common class list [0, 1, 3, 4]

## Not recorded

Python version, platform, numpy, pandas and scipy versions, and the full package set
were not captured when the experiments ran. The hosted runtime has since been reimaged,
so they cannot be recovered. They are not reconstructed or guessed here, and the
manuscript states the same.

Reporting the versions present in any later environment would misrepresent the run, so
`requirements.txt` pins only the version that was recorded.

## For future runs

Capture a manifest at run time containing: UTC timestamp, Python version, platform,
`pip freeze`, GPU model if any, git commit and dirty flag, seeds, and the dataset
identifier with its record count.

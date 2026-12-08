# Case 4 — Tennessee Eastman process monitoring

MFE411TC Coursework 1 and Coursework 2. The study compares static principal
component analysis (PCA), lag-stacked PCA (DPCA), and causal exponential smoothing
on the Rieth et al. simulation data. The primary endpoint is the fraction of
IDV(5) observations flagged after the first fault hour.

## Coursework materials

- [Research report](docs/report.pdf)
- [Presentation slides](docs/presentation.pptx)
- [Presentation rehearsal notes](docs/rehearsal.md)

The public report starts with the research paper. The course cover and student contact information are kept in the local assessment copy.

## Environment and inputs

Use 64-bit Python 3.12. Create and activate a virtual environment, then install
the pinned analysis dependencies.

    python -m venv .venv
    python -m pip install -r requirements.txt

Use the interpreter inside the activated environment for the installation and all
commands below. Download these three files from the
[original Harvard Dataverse dataset](https://doi.org/10.7910/DVN/6C3JR1) under
its dataset terms and put them in a local folder named data or another folder of
your choice.

- TEP_FaultFree_Training.RData
- TEP_FaultFree_Testing.RData
- TEP_Faulty_Testing.RData

Compare file hashes with dataverse_input_manifest.json. The three compressed
files total about 909 MB. The RData reader loads the complete faulty test table
before extracting the five selected groups. Allow several gigabytes of available
RAM and disk space. The source dataset and its usage conditions remain with
Harvard Dataverse.

## Reproduce the report

Run from the repository root.

    python te_dataverse.py --data data --output results

Set OPENBLAS_NUM_THREADS=2 before the run if BLAS oversubscribes the machine.
For example, in PowerShell run $env:OPENBLAS_NUM_THREADS = '2'.

The command writes results/summary.json and results/run_metrics.csv, replacing
previous copies of these two outputs. The JSON records the data checks, thresholds,
all 12 method-and-target comparisons, bootstrap intervals and data for both report
figures. The CSV records one row per method, target, fault and run. Input files are
read in place.

To regenerate the plot files used in the report, install the optional plotting
dependency and run the figure entry point.

    python -m pip install -r requirements-figures.txt
    python make_figures.py --summary results/summary.json --output figures

Fig. 1 uses figures/trace.png and Fig. 2 uses figures/contributions.png.
Tables I and II use comparisons entries whose budget is 0.01. Table I reads
normal_test_far, normal_episodes_per_run, and by_fault["5"]. Table II uses by_fault
for fault numbers 1, 4, 5, 6 and 7. Multiply delay intervals by three for minutes.

## Expected values at the 1% calibration target

| Method | Test FAR | Normal episodes/run | IDV(5) FDR | Late FDR | Median delay |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA | 1.04% | 8.64 | 26.71% | 24.87% | 0 min |
| PCA + EWMA | 1.22% | 3.89 | 61.59% | 60.75% | 3 min |
| DPCA | 1.01% | 7.05 | 69.73% | 69.06% | 3 min |
| DPCA + EWMA | 0.98% | 2.45 | 99.70% | 99.98% | 6 min |

Each variant has 982 calibration flags out of 98,200 at this target and
475,500 scored samples in the independent normal test set. Each selected fault
has 500 test runs and 800 fault-labelled samples per run. The paired bootstrap
difference in late IDV(5) FDR is 75.11 percentage points (95% interval,
74.94–75.29). The seed is 20261201. A clean-directory repeat on Python 3.12.16
produced identical JSON and CSV output. Use the rounded values above to compare
results across operating systems and BLAS builds.

## Analysis design and files

- te_dataverse.py validates the input keys, audits repeated prefixes, fits the
  covariance-based PCA models, calibrates the joint threshold and evaluates
  complete runs.
- pca_monitor.py implements causal stacking, PCA scoring, EWMA, contributions
  and alarm metrics.
- make_figures.py renders the two report figures from the resulting JSON.
- dataverse_input_manifest.json records the input checksums and dimensions.

Normal training runs 1–300 fit the standardizer and PCA. Runs 301–500 calibrate
the normal threshold. The separate normal test file estimates false alarms.
All 500 runs in each of the five selected fault groups are tested. Their
pre-fault prefixes match the corresponding normal test runs, so the normal
test file is used once for the main false-alarm estimate. Repeated runs and
the first 20 post-onset samples support the latency and robustness checks.

## Attribution

The benchmark is due to Downs and Vogel (1993). Simulation data are from Rieth,
Amsel, Tran and Cook (2017), DOI 10.7910/DVN/6C3JR1. The simulation timing follows
the dataset description in Lomov et al. (2021), DOI 10.1016/j.jii.2021.100216.

## AI assistance

AI tools assisted with two tasks: reviewing the initial Python code and its syntax, where the tool identified syntax errors and proposed corrections that were checked and applied, and polishing the grammar of the initial English draft of the report. All suggested changes were verified, and the author remains responsible for the submitted work.

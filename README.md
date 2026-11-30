# SEEM3410 Report Code and Data Package

**Project:** Reducing Tail Waits at a University Health Centre: A Discrete-Event Simulation Study  
**Course:** SEEM3410 System Modeling and Simulation, 2026–27 Term 1  
**Team:** Choi Cheuk Yu (1155234516), Lau Hoi Kiu (1155234942), Yeung Hui Siu (1155236298)

## What is in this ZIP

```text
README.md
requirements.txt
DATA_SOURCES.md
sim/
  clinic_sim.py          # core discrete-event engine, patient generation, policies, metrics
  run_analysis.py        # canonical experiment programme and statistical analysis
  make_figures.py        # regenerates the report figures from results.json
  validate_mmc.py        # M/M/c and Little's-law validation
  check.py               # quick 40-day smoke test (legacy scratch; hardcoded path)
  run_experiments.py     # old experiment driver (legacy; see warning below)
  probe.py               # scratch comparison script (legacy)
  diag.py                # scratch urgent-wait diagnostic (legacy)
results/                 # saved JSON/CSV outputs used in the report
figures/                 # all report figures (PNG, 400 dpi, monochrome)
report_source/
  report.html            # editable report source
  build_pdf.py           # HTML -> PDF (Chrome + page numbers/metadata)
  build_docx.py          # HTML -> DOCX (python-docx)
  report.pdf             # prebuilt 8-page PDF
  report.docx            # prebuilt editable Word version
```

There is **no external input-data file**. All demand, service, behavioural and cost parameters are defined in `sim/clinic_sim.py`; scenario configurations and run settings are in `sim/run_analysis.py`. `DATA_SOURCES.md` records which inputs are project-brief, published-benchmark or unsourced assumptions, with APA 7th references.

## Software requirements

- Python 3.13
- `numpy` and `matplotlib` for the analysis and figures
- `python-docx` for the Word build
- `pymupdf` for adding page numbers/metadata to the PDF
- Google Chrome (macOS path used by `build_pdf.py`) for HTML-to-PDF rendering

Install the Python packages with:

```bash
python3 -m pip install -r requirements.txt
```

`clinic_sim.py` itself uses only the Python standard library.

## Reproduce the main results

From the package root:

```bash
python3 sim/run_analysis.py
python3 sim/make_figures.py
python3 sim/validate_mmc.py
```

`run_analysis.py` must finish before `make_figures.py` because the figure script reads `results/results.json`. The scripts resolve their own paths, so they can also be run from inside `sim/`.

Main configuration in `sim/run_analysis.py`:

- `REPS = 200`
- `SEED0 = 1000` (replication `r` uses seed `1000 + r`; day of week is `r % 5`)
- Bootstrap seed `20261128`
- Baseline `BASE`: `same_day_share=0.10`, `triage2=False`, `shift_plan="standard"`, `discipline="fcfs"`
- Recommended `REC`: `same_day_share=0.35`, `triage2=True`, `shift_plan="split45"`, `discipline="appt"`

Common random numbers are used across scenarios. Changing the seed mapping or the order of random draws in `build_roster` invalidates paired comparisons with the saved results.

## Rebuild the report

From the package root:

```bash
python3 report_source/build_pdf.py
python3 report_source/build_docx.py
```

`build_pdf.py` writes `report_source/report.pdf`; `build_docx.py` writes `report_source/report.docx`. The report HTML uses `../figures/`, which resolves to the package's `figures/` folder.

`build_pdf.py` uses the macOS Chrome path:
`/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`.
If Chrome is elsewhere, edit that constant in the script.

## Canonical vs legacy scripts

**Canonical for the report:** `clinic_sim.py`, `run_analysis.py`, `make_figures.py`, `validate_mmc.py`.

**Legacy / scratch (included only for completeness):**

- `check.py` — quick smoke test; hardcodes the original absolute folder path and uses an obsolete `staggered` key (ignored by `clinic_sim.py`). Use `run_analysis.py` for reported numbers.
- `run_experiments.py` — old pipeline. It sets `staggered`, but `clinic_sim.py` only reads `shift_plan`, so its C factor is inert; it also reports `p90_wait` (served only), not the report's `p90_all`.
- `probe.py` and `diag.py` — scratch scripts; `discipline="fasttrack"` is not implemented and silently falls back to FCFS.

The report's figures and tables come from `run_analysis.py` + `make_figures.py`, not from the legacy scripts.

## Data status

No patient-level clinic data were supplied. All numerical results are **scenario projections**, not observed outcomes. See `DATA_SOURCES.md` for the input-by-input provenance and full reference list.

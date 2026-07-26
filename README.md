# MTS1338-CRISPRi-Model
Kinetic model and stochastic simulation scripts for CRISPRi-mediated repression of MTS1338, a DosR-regulated trans-encoded sRNA in Mycobacterium tuberculosis. Includes COPASI ODE model files, Gillespie SSA Python scripts, and supplementary data.




# MTS1338-CRISPRi-Model

Kinetic model and stochastic simulation scripts for CRISPRi-mediated repression of MTS1338, a DosR-regulated trans-encoded sRNA in Mycobacterium tuberculosis H37Rv.

## Contents

- `MTS1338_CRISPRi_control.cps` — COPASI model file, control condition ([C]=0)
- `MTS1338_CRISPRi_active.cps` — COPASI model file, CRISPRi active condition ([C]=100)
- `stochastic_rigorous.py` — Gillespie SSA + ODE comparison (200 runs per condition)
- `stochastic_doseresponse.py` — Extended stochastic dose-response sweep (500 runs, 26 concentrations)
- `control_trajectory.csv` — Full COPASI time-course output, control condition
- `CRISPRi_trajectory.csv` — Full COPASI time-course output, CRISPRi active condition
- `Supplementary_Table_S3_gRNA.xlsx` — Complete gRNA candidate list with design parameters

## Software Requirements

- COPASI v4.46 (Build 300) — https://copasi.org
- Python 3.11
- numpy, matplotlib, scipy

## Reproducing Figures

- Figures 2 and 3: Open .cps files in COPASI, run Time Course task
- Figure 10: Run `stochastic_doseresponse.py`
- Figure 11: Run `stochastic_rigorous.py`

## Citation

Manuscript under review. DOI to be assigned upon acceptance.

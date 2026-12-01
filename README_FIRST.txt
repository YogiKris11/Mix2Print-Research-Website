MIX2PRINT RESEARCH WEBSITE
==========================

This standalone website contains the team's Mix2Print C17 implementation, methodology, validation results, dataset explorer and one integrated pressure-corrected hybrid predictor.

RUN ON WINDOWS
1. Extract the ZIP completely.
2. Install Python 3.10 or newer.
3. Double-click RUN_WEBSITE.bat.
4. Wait for the server message.
5. Open http://127.0.0.1:8765 in Chrome.

The first run installs NumPy, pandas and scikit-learn. The hybrid predictor is fitted from the included 303 labelled C17 records when the server starts.

PREDICTOR
The single predictor combines ExtraTrees and HistGradientBoosting. The pressure output includes a log-target ExtraTrees correction. Inputs include material identity, concentration and unit, needle specification, cell density and additional notes. Outputs are pressure (kPa), temperature (°C) and speed (mm/s).

RESULTS SHOWN
Pressure-corrected hybrid: 0.07024 ± 0.00759 weighted NMAE across five outer DOI-grouped folds.
ExtraTrees graph-descriptor baseline: 0.07361 ± 0.00776.
ExtraTrees engineered tabular: 0.07346 ± 0.00746.
Random Forest: 0.07718 ± 0.00981.
GCN: 0.08089 ± 0.00942.
MPNN: 0.08188 ± 0.00876.
GATv2: 0.08665 ± 0.00724.

The weighted metric is 0.60 × pressure NMAE + 0.25 × temperature NMAE + 0.15 × speed NMAE.

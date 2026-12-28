# Report

`final_report.tex` / `final_report.pdf` (November 2026) is the report to cite. It supersedes every earlier report,
slide deck and README version of this project; claims from those documents are audited in `../CLAIMS.md`.

- Every `\QKD...` number in it is imported from `generated_numbers.tex`.
- That file is written by `Optimization/report/make_numbers.py` from `results/MANIFEST.json`.

Build:

```
cd result_report && pdflatex final_report.tex && pdflatex final_report.tex
```

The figures are read from `../results/figures/900d9f88a8_58c9f38705cd/`.

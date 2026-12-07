# 03_report — Thesis

The thesis is written in LaTeX on **Overleaf**. This folder is the local, version-controlled copy:

- `overleaf/source_en/` and `overleaf/source_vi/`: LaTeX sources of the English and Vietnamese editions
  (8 chapters in the order of AIP491 Reports 1–7; see `overleaf/README.md`).
- `overleaf/ViVQA-VLM_Thesis_EN.pdf` and `overleaf/ViVQA-VLM_Thesis_VI.pdf`: the compiled PDFs.
- `AIP491_Reports/`: Reports #1–#7 (.docx), one per AIP491 report, built from the final thesis chapters.

References (paper PDFs, reading notes) are in [`../02_references/`](../02_references/).

## Updating

1. Edit the text on Overleaf (or in `overleaf/source_*`), keeping the English and Vietnamese editions in step.
2. Copy the updated `.tex` files and figures back here and rebuild both PDFs (pdflatex + bibtex + makeindex).
3. When a citation is added, add the entry to `References/references.bib` and the PDF to `../02_references/`.

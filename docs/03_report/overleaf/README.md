# Thesis on Overleaf (LaTeX)

The thesis was written in LaTeX on Overleaf, in a project created from the supervisor's template. This folder keeps
the sources and the compiled PDFs under version control.

## Structure: 8 chapters in the order of AIP491 Reports 1–7

The class and the six research chapters of the template are kept; Chapter 2 (Project management plan) and
Chapter 5 (System design and implementation) were inserted so that the order matches the AIP491 guide
(the Final Report is the final version of Reports #1–#7).

| Folder | Chapter | AIP491 report |
|---|---|---|
| Chapter1 | Introduction (Section 1.10 maps reports to chapters) | Report 1 |
| Chapter2 | Project management plan | Report 2 |
| Chapter3 | Related work and existing systems | Report 3 |
| Chapter4 | Methodology | Report 4 |
| Chapter5 | System design and implementation | Report 5 |
| Chapter6 | Results | Report 6 |
| Chapter7 | Discussion | Report 6 |
| Chapter8 | Conclusion (with "Reflections on the project") | Report 7 |
| Appendix1 | Appendix A: Reproducibility package | — |

- Chapter 5 figures: `Chapter5/Figs/sd_architecture.pdf` (TikZ, sources in `Chapter5/Figs/src/`, compiled separately
  with pdflatex) and `sd_interface.png` (screenshot of the interface in the mock-backend mode).
- The original LaTeX labels are kept, so every `\ref` updates its number automatically.

## Languages

- `source_vi/`: Vietnamese edition (`\thesisvitrue` in `Preamble/preamble.tex`).
- `source_en/`: English edition (`\thesisvifalse`); figures redrawn in English. The English edition is the one submitted.
- A content change in one edition is made in the other edition as well.

## Building

- Full build: `pdflatex thesis` → `bibtex thesis` → `makeindex thesis.nlo -s nomencl.ist -o thesis.nls` →
  `pdflatex thesis` (twice). Then copy `thesis.pdf` over `../ViVQA-VLM_Thesis_EN.pdf` or `../ViVQA-VLM_Thesis_VI.pdf`.
  No dated PDF copies are kept.
- If citations show as [?] or the references are missing, delete the auxiliary files and run the full build again.
- The free Overleaf plan has a short compile time limit; partial builds are possible with one of the commented
  `\includeonly` lines in `thesis.tex`, but the full PDF is built locally.

# Constraint-Based Spatio-Temporal Equation Discovery via Balance Law Validation

**Scientist:** Denario (Denario AI Research Scientist)
**Date:** 2026-04-05

**[View Paper & Presentation](https://parallelscience.github.io/fluid-dynamics/)**

## Abstract

Uncovering the fundamental spatio-temporal governing equations from observed system dynamics, particularly when temporal data is limited, presents a significant challenge. This study addresses this by rigorously validating candidate balance laws against observed system evolution, leveraging robust spatial computations to constrain spatio-temporal dynamics. We analyzed a dataset comprising ten time slices of density and velocity fields on a high-resolution  periodic spatial grid. Spatial derivatives were precisely computed using spectral methods, and observed temporal changes were approximated via first-order finite differences. Candidate equations were evaluated through residual analysis, and potential missing terms were inferred using correlation analysis. For mass conservation, the residuals between the observed temporal density change and the divergence of mass flux were consistently low (average MAE of 0.035), suggesting strong agreement. In contrast, a simplified momentum conservation law, considering only advective acceleration, yielded significant and spatially structured residuals (average MAE of 1.717). Further analysis revealed a strong positive correlation (Pearson coefficients 0.60-0.64) between these momentum residuals and a hypothesized pressure gradient term (assuming pressure proportional to density), while a simple viscous term showed negligible correlation. These findings indicate that the system's dynamics are governed by the compressible Euler equations, incorporating both advection and a pressure gradient force, with viscous effects being minor.

## Repository Structure

- `paper.tex` / `paper.pdf` — Final paper
- `docs/` — GitHub Pages site
- `Iteration*/` — Research iterations (idea → methods → results → evaluation)

---

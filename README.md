# Optimization for Machine Learning: Delivery CO₂ Emissions

Project for the *Optimization for Machine Learning* course (Université Paris Dauphine - PSL).

Training a CO₂-emission model for delivery logistics is treated as a numerical optimization problem:

1. **Formalization.** Ridge regression, Lasso, ℓ2-regularized logistic regression and multiclass softmax regression, with their gradients and Hessians, and an
   analysis of convexity, differentiability, smoothness (L), strong convexity (μ) and conditioning (κ = L/μ).
2. **Algorithms, implemented from scratch in NumPy.** Gradient descent (constant step, Armijo line search), heavy ball, Nesterov,
   Newton, stochastic gradient (b = 1 and mini-batch, constant and decreasing steps), AdaGrad, RMSProp, Adam, subgradient,
   ISTA and FISTA.
3. **Evaluation.** Convergence curves against iterations, passes over the data and time, plus comparisons of speed, precision and cost,
   and the effect of the step size, conditioning, batch size and λ.
4. **Application.** Using the trained models for delivery decisions (load consolidation, low-traffic routes), plus a second model that predicts the delay risk, and a cost model (fuel + driver, stated assumptions) that evaluates every decision in CO₂, euros and delay risk.

## Structure

```
data/logistics_co2_dataset.csv     dataset (100,000 deliveries)
notebook/oml_co2_project.ipynb     all code, experiments and figures (executed)
report/report.pdf                  written report
report/report.tex                  LaTeX source; numbers come from results.tex
report/make_tables.py              builds results.tex from results.json (exported by the notebook)
report/figures/                    figures exported by the notebook
```

## Reproduce

```
pip install -r requirements.txt
cd notebook
jupyter nbconvert --to notebook --execute --inplace oml_co2_project.ipynb   # about 10 minutes
cd ../report
python make_tables.py
pdflatex report.tex && pdflatex report.tex
```

## Main results

| | |
|---|---|
| Conditioning | κ ≈ 3 (raw features, standardized), ≈ 181 (interaction features), 10⁷ to 10¹⁶ without standardization |
| Iterations to a relative gap of 10⁻¹⁰ | GD 1198, Nesterov 116, heavy ball 113, Newton 1 |
| Stochastic methods | relative gap 10⁻⁶ in about one pass or less (batch size up to 64), plateau at 10⁻⁸ to 10⁻⁵ |
| Lasso | selects 6 of 19 features and recovers CO₂ = d·(0.15 + 0.0075·c)·(1 + 0.2·t + 10⁻⁴·e) |
| Prediction | test RMSE 0.25 (interaction ridge) vs 44.3 (linear) vs 200 (mean) |
| Classification | binary: 99.55% test accuracy, Newton converges in 10 iterations; 3 classes (softmax): 99.1% |
| Delay risk | well-conditioned (κ ≈ 3): GD converges in 14 iterations; the Lasso recovers 70·traffic + 10·rain + 0.5·stops |
| Costs (assumed prices) | consolidation saves about 46% of the cost; lower-traffic routes are cheaper up to an 11% detour but emit more beyond 3.4% |
| Decisions | consolidating loads saves about 31% of emissions; 0.1 less traffic lowers delay risk by 7 points and emissions by 1.65%; vehicle, road and hour have no effect |

The dataset is synthetic and noise-free: emissions, travel time and delay risk are exact formulas.

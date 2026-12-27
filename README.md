# Echo-State-Networks-Nonlinear-Vector-Autoregression-and-Data-Assimilation-for-Chaotic-Systems

```diff
- THESE ARE ONLY PRELIMINARY RESULTS
```

1. __To Include__
    - Data Assimilation Methods 
    - Narration of results 
    - Mathematical Methods/Detail

## Stochastic Processes Comparison of Accuracy: Data Assimilation, Echo State Machines and Nonlinear Vector Autoregressive Learning Methods.
### Comparing discrete and variational data assimilation methods to reservoir computing - machine learning for synthetic chaotic nonlinear dynamical systems

1. __The Attractors Used__

    - Lorenz 1963 Model for Atmospheric Convection (Rayleigh Benard Convection)
    - Mackey Glass Dataset

2. __Reservoir Computing Methods__ 

    * Echo State Machine - Hierarchial Structure
    * Echo State Machine - Deep ESN with nonlinear activation function, externally applied

3. __Other Neural Network Models__

    * Nonlinear Vector AutoRegression (NVAR) - Next Generation Reservoir Computer

4. __Data Assimilation Methods__ 

    * Kalman Filter (Discrete - Ensemble)
    * 3D Variational Data Assimilation
    * Particle Filter



## Corrected evaluation and reproducible baselines

The historical notebook is preserved with its original preliminary outputs. Its predictor–corrector routine returned during the first iteration, mixed derivative components, and used inconsistent step sizes. Its ESN next-state targets were also compared with unshifted states, and some reported errors included training observations. These issues preclude a quantitative ranking from the archived results.

The new standalone experiment generates one Lorenz-63 trajectory using a tightly controlled adaptive DOP853 integrator. It compares persistence, linear autoregression, quadratic nonlinear vector autoregression (NVAR) and a seeded ESN. If the input represents states at times $t_k,t_{k-1}$, the corresponding target is the state at $t_{k+1}$, not $t_k$.

For NVAR, let $v_k=(u_k,u_{k-1})$. The features consist of the coordinates of $v_k$ and all degree-two monomials $v_{ki}v_{kj}$, with $i\le j$. A ridge readout minimises the training sum of squared residuals plus a coefficient penalty. An ESN instead uses the evolving nonlinear recurrent state as features. Both can be evaluated on the same target samples, using only training data for standardisation and readout fitting.

![Aligned one-step forecasts on a synthetic Lorenz trajectory](forecast_baselines.svg)

```bash
python -m pip install numpy scipy matplotlib
python forecast_baselines.py
python -m unittest test_forecast_baselines.py
```

This is a single, synthetic, rolling one-step evaluation using observed history. No conclusion about autonomous long-horizon forecasting, four-dimensional variational assimilation, or the superiority of a particular model across dynamical systems follows from it. The notebook's original comparisons should be considered historical until independently rebuilt. See Gauthier et al. (2021), [Next generation reservoir computing](https://doi.org/10.1038/s41467-021-25801-2).

Measured one-step RMSE on the fixed synthetic experiment: persistence 0.6651, linear 0.05858, quadratic NVAR 0.0001552, ESN 0.004986. NVAR is the strongest of these *specific* one-step candidates. This is evidence for prioritising the simple explicit polynomial representation in a new qualification study, not for extrapolating superiority to different systems or autonomous rollout.

## Mathematical textbook introduction

[Read the mathematical introduction (PDF)](docs/Textbook-Introduction.pdf) · [LaTeX source](docs/Textbook-Introduction.tex).

The companion develops the mathematical foundations, worked examples, figures, implementation changes and limitations.

[Open the worked Python tutorial](Tutorial.ipynb) in Jupyter from the repository root. Run the cells in order to reproduce the figure, investigate the assumptions and run the regression tests.

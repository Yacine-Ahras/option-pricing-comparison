# Option Pricing: Models Overview and Comparison

Python implementation and benchmark of four ways to price European equity options:

- **Black-Scholes-Merton (BSM)**: closed formula, Greeks and implied volatility
- **Binomial tree (Cox-Ross-Rubinstein)**: European and American exercise
- **Monte Carlo**: antithetic variates and control variate
- **Heston**: stochastic volatility, by semi-analytic formula and by simulation

The project answers three questions:

1. How accurate and how fast is each numerical method, compared with an exact price?
2. How much does variance reduction improve Monte Carlo?
3. Which implied volatility surface does Heston generate, and why can BSM not reproduce it?

## Main results

Reference option: at-the-money call, S = K = 100, T = 6 months. Volatility is 20% (normal regime).

### 1. Accuracy by method (normal regime)

| Method | Price | Error against exact price | Standard error |
|---|---|---|---|
| BSM closed form | 6.0901 | reference | |
| Binomial CRR, 200 steps | 6.0831 | -0.0070 | |
| Monte Carlo, plain, 50,000 draws | 6.0956 | 0.0055 | 0.0416 |
| Monte Carlo, variance reduction, 50,000 draws | 6.0765 | -0.0136 | 0.0093 |
| Heston semi-analytic | 5.8416 | reference | |
| Heston Monte Carlo, 20,000 paths x 100 steps | 5.8131 | -0.0285 | 0.0331 |

Each method is compared with the exact price **of its own model**. The gap between BSM and Heston
(6.09 against 5.84) is a model difference, not a numerical error. BSM uses the average volatility
expected under Heston, so this gap comes only from the randomness of volatility.

A single Monte Carlo error can be small by luck. The standard error is the right measure of accuracy.
Two other regimes (low volatility, stress) are in `results/benchmark.csv`.

### 2. Variance reduction

![Monte Carlo standard error](results/mc_convergence.png)

The standard error decreases as 1/sqrt(N) for every variant. Combining antithetic variates and the
control variate divides it by about 4.5, which is equivalent to about 20 times more simulations.

### 3. Implied volatility surface

![Implied volatility skew](results/iv_smiles.png)

BSM assumes one constant volatility, so its surface is flat. Heston generates a downward skew because
spot and variance are negatively correlated (rho = -0.7): when the spot falls, volatility tends to
rise, which makes low-strike puts more expensive. The skew flattens as maturity increases.

### 4. Gamma and bump size

![Gamma error](results/gamma_error.png)

Gamma is estimated by repricing the option at S + h, S and S - h, then dividing by h squared, which
amplifies any price error.

- **Monte Carlo**: with a 1% bump, the relative error is about 3% when the three prices share the same
  random draws and about 94% when they do not.
- **Binomial tree**: with 200 steps and a 1% bump, gamma is twice its true value, because the bump is
  smaller than the spacing between terminal nodes (about 2%). `delta_gamma_binomial_crr` reads gamma on
  the tree nodes instead, with an error below 1%.

## Installation and use

Requires Python 3.10 or later. On Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .

python -m pytest
python scripts/run_demo.py
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.
The demo writes all tables and charts to `results/`.

```python
from option_pricing.models.bsm import greeks_bsm, price_bsm
from option_pricing.types import MarketData, OptionSpec

market = MarketData(spot=100, rate=0.03, dividend_yield=0.01)
option = OptionSpec(strike=100, maturity=0.5, option_type="call")

print(price_bsm(market, option, sigma=0.20).price)  # 6.0901
print(greeks_bsm(market, option, sigma=0.20))
```

## Structure

```
src/option_pricing/
    types.py                    market data, option and result containers
    models/bsm.py               closed formula, Greeks, implied volatility
    models/binomial.py          CRR tree, delta and gamma on the nodes
    models/monte_carlo.py       simulation with variance reduction
    models/heston.py            semi-analytic formula and simulation
    models/greeks.py            Greeks by finite differences
    volatility/iv_surface.py    implied volatility surface from Heston prices
    benchmarks/compare.py       comparison across market regimes
    benchmarks/convergence.py   Monte Carlo standard error by number of draws
    benchmarks/gamma_study.py   gamma error by bump size
    viz/plots.py                charts
scripts/run_demo.py             runs everything
tests/                          unit tests
results/                        tables and charts
```

## Validation

- Put-call parity for BSM, and for Heston Monte Carlo
- Convergence of the tree and of Monte Carlo to BSM
- American call without dividends equal to the European call
- Heston formula checked against a published price (5.785155, Fang and Oosterlee, 2008)
- Heston equal to BSM when variance is almost constant

## Limitations

- Heston parameters are illustrative. They are not calibrated to market quotes.
- The Heston simulation has a small discretisation bias, on top of its random error. The Feller
  condition (2 kappa theta > xi squared) does not hold in the three regimes, so simulated variance can
  become negative; this is handled with the full truncation scheme.
- Constant interest rate and continuous dividend yield. No transaction costs.
- Execution times depend on the machine and are only indicative.

## References

- Black, F. and Scholes, M. (1973). The Pricing of Options and Corporate Liabilities.
- Cox, J., Ross, S. and Rubinstein, M. (1979). Option Pricing: A Simplified Approach.
- Heston, S. (1993). A Closed-Form Solution for Options with Stochastic Volatility.
- Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007). The Little Heston Trap.
- Fang, F. and Oosterlee, C. (2008). A Novel Pricing Method for European Options Based on
  Fourier-Cosine Series Expansions.
- Lord, R., Koekkoek, R. and van Dijk, D. (2010). A Comparison of Biased Simulation Schemes for
  Stochastic Volatility Models.

## Author

Yacine Ahras, Magistère Banque Finance Assurance, Université Paris-Dauphine-PSL
([GitHub](https://github.com/Sharkabyle), [LinkedIn](https://www.linkedin.com/in/yahras))

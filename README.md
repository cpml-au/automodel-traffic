# Automodel Traffic

<p align="center">
  <img src="readme_figure.png" alt="Automodel Traffic logo" width="100%">
</p>

This repository calibrates and evaluates five classical traffic fundamental
diagrams on the NGSIM I80 prediction benchmark. Each diagram specifies a
flux $`q(\rho)`$ as a function of traffic density.
[Automodel](https://github.com/Unlayer-AI/automodel) searches for a
multiplicative correction to each flux. A Godunov solver evolves the density
along the road and predicts vehicle velocity.

## Installation

Create the supplied Python 3.12 environment with Mamba or Micromamba.

```bash
micromamba env create -f environment.yaml
micromamba activate automodel-traffic
```

Run the following commands from the repository root.

```bash
export PYTHONPATH="$PWD/src"
```

## I80 prediction results

Automodel reduced the aggregate test error $`E_{\mathrm{data}}`$ for all five
diagrams. Triangular had the largest relative reduction (11.55%).
Corrected Del Castillo had the lowest test error (6.143), a 3.46%
reduction from its classical baseline (6.363).

Calibration covers samples 0–107 and testing covers samples 108–179.
All models use the same initial density and prescribed boundary densities.

### Calibration and test error

The aggregate error combines the relative density and velocity errors.

```math
E_{\mathrm{data}} = 50 \left(E_{\rho}^2 + E_v^2\right)
```

Lower is better. Parentheses give ranks within each score column. Bold
marks the lowest error in each column. We calculate the percentage
reduction from the unrounded test scores.

```math
\mathrm{Reduction}\ (\%) = 100 \left(1 - \frac{E_{\mathrm{Automodel}}}{E_{\mathrm{baseline}}}\right)
```

| Diagram | Baseline calibration | Automodel calibration | Baseline test | Automodel test | Test error reduction |
|---|---:|---:|---:|---:|---:|
| Greenshields | 6.544 (2) | **5.617** (1) | 7.095 (2) | 6.932 (2) | 2.30% |
| IDM | **6.174** (1) | 5.936 (4) | 7.585 (4) | 7.104 (4) | 6.34% |
| Weidmann | 6.613 (4) | 5.709 (2) | 7.296 (3) | 7.034 (3) | 3.59% |
| Triangular | 7.930 (5) | 6.777 (5) | 9.013 (5) | 7.972 (5) | 11.55% |
| Del Castillo | 6.594 (3) | 5.877 (3) | **6.363** (1) | **6.143** (1) | 3.46% |

### Test density and velocity errors

$`E_{\rho}`$ and $`E_v`$ are relative $`L^2`$ errors over the interior road cells.

| Diagram | Baseline E<sub>ρ</sub> | Automodel E<sub>ρ</sub> | Baseline E<sub>v</sub> | Automodel E<sub>v</sub> |
|---|---:|---:|---:|---:|
| Greenshields | 0.253 | 0.251 | 0.279 | 0.275 |
| IDM | 0.269 | 0.263 | 0.282 | 0.270 |
| Weidmann | 0.256 | 0.251 | 0.283 | 0.279 |
| Triangular | 0.273 | 0.257 | 0.326 | 0.305 |
| Del Castillo | **0.250** | **0.244** | **0.255** | **0.251** |

### Total travel time on the test interval

Total travel time (TTS) is the space-time integral of density over the
full road, including the prescribed boundary cells. Observed TTS was
53,793 vehicle-seconds. The table gives predictions in vehicle-seconds
and their absolute relative errors $`E_{\mathrm{TTS}}`$. Only Triangular and
Del Castillo reduced this error with a correction.

| Diagram | Baseline TTS | Automodel TTS | Baseline E<sub>TTS</sub> | Automodel E<sub>TTS</sub> |
|---|---:|---:|---:|---:|
| Greenshields | 48,003 | 47,561 | **0.108** | 0.116 |
| IDM | 46,867 | 46,798 | 0.129 | 0.130 |
| Weidmann | 47,810 | 47,585 | 0.111 | 0.115 |
| Triangular | 46,874 | 47,045 | 0.129 | 0.125 |
| Del Castillo | 47,747 | 47,807 | 0.112 | **0.111** |

## How Automodel searched for corrections

Automodel proposed expressions for a dimensionless multiplier $`g`$ with
coefficients $`c`$ to correct the classical flux.

```math
q_{\mathrm{corrected}} = q(\rho)\,g(\rho; c)
```

The multiplier can use densities in neighboring cells. The classical
coefficients stayed fixed at their values calibrated on samples 0–107.

1. **Propose expressions.** In each of five rounds, three agents worked
   in parallel, each trying three successive expressions. Rounds 1–4
   produced 12 expressions based on local density, 12 using spatial
   averages and 12 using spatial differences. Round 5 produced nine
   combinations. Greenshields, IDM, Weidmann and Triangular shared the
   same 45 expressions. Del Castillo had a separate set of 45.
2. **Fit the correction.** The archived run refitted each expression
   independently for each diagram on samples 0–63. It used the
   [baseline screening method and adjoint L-BFGS-B](#recalibrate-a-classical-baseline)
   with [adaptive bounds](#fit-or-score-a-multiplicative-correction).
   [Physical checks](src/sr_traffic/fd/feasibility.py) required a finite,
   positive multiplier and nonnegative speed that did not increase with
   density on the sampled profiles. Training fitness was the raw
   training error $`E_{\mathrm{data}}`$. Of the
   [225 fits](automodel/adaptive_50_400/candidates.csv), 217 were eligible.
   Seven failed to reproduce the training loss and one produced a
   nonfinite validation score.
3. **Select the correction.** With coefficients fixed, Automodel scored
   four windows of one continuous simulation (64–74, 75–85, 86–96 and
   97–107). After each round the [selection rule](src/sr_traffic/fd/complexity.py)
   considered all eligible expressions tried so far for each diagram.
   It gave priority to multipliers with at most 10 expression tree nodes
   and strictly lower $`E_{\mathrm{data}}`$ than the corresponding classical
   baseline in **each of the four windows**. Among these, it selected
   the fewest nodes, breaking ties by lower mean validation error.
   If none qualified, it selected the lowest mean validation error across
   all eligible expressions, breaking exact ties by fewer nodes.
4. **Refit and test.** Automodel refitted the coefficient of each
   [validation winner](automodel/adaptive_50_400/meta_5/selection.json)
   on samples 0–107 and scored it on 108–179.

### Expressions selected by Automodel

At position $`i`$, multiply the baseline flux by $`g_i`$. Let $`r_j`$ be the
normalized density at position $`i+j`$ at the same time. Thus $`r_0`$ is local,
$`r_1`$ is 20 ft downstream and $`r_{-1}`$ is 20 ft upstream. All five
multipliers equal one when density is spatially uniform.

We write $`B(z)=\exp(\tanh z)`$ and round the
[refitted coefficients](automodel/adaptive_50_400/final/comparison.csv)
to five decimal places.

**[Greenshields and Weidmann](automodel/adaptive_50_400/meta_5/agent_3/attempt_3/model.py)**
share a multiplier with $`a=4.18917`$ for Greenshields and $`a=4.21162`$ for
Weidmann. It combines two downstream changes in squared density. A large
upstream change weakens the response.

```math
D_j = r_{j+1}^2-r_j^2, \qquad A(r) = 1+\frac{48r^2}{1+144r^4}
```

```math
g_i = \frac{3}{2}-\frac{1}{2}B\!\left(
a\,A(r_0)\frac{3D_0-D_1}{2(1+16D_{-1}^2)}
\right)
```

**[IDM](automodel/adaptive_50_400/meta_5/agent_2/attempt_3/model.py)**
compares $`u_j=\arctan(2r_j)`$ at the current position with a weighted
average over the next three cells. The squared second difference lowers
the multiplier at sharp peaks and troughs one cell ahead.

```math
g_i = B\!\left(0.74891\left[
u_0-\frac{3u_1+2u_2+u_3}{6}-\frac{(r_2-2r_1+r_0)^2}{2}
\right]\right)
```

**[Triangular](automodel/adaptive_50_400/meta_3/agent_2/attempt_2/model.py)**
uses $`s_j=\sqrt{r_j^2+0.09}`$. The multiplier reduces flux when the
weighted downstream average exceeds the local transformed density.

```math
g_i = B\!\left(10.91496\left[s_0-\frac{4s_1+2s_2+s_3}{7}\right]\right)
```

**[Del Castillo](automodel/adaptive_50_400/meta_1/agent_2/attempt_1/del_castillo.py)**
uses the mean density of the next three cells. The multiplier reduces
flux when the road ahead is denser and increases flux when it is less
dense. This eight-node expression improved on the baseline in all four
validation windows.

```math
g_i = \exp\!\left(-3.43368\left[\frac{r_1+r_2+r_3}{3}-r_0\right]\right)
```

### Reproduce the comparison

Run these commands from the repository root to evaluate the
[stored baselines](src/sr_traffic/fd/baselines.py), regenerate each round's
rankings, verify the five refitted models and rebuild the plots.
`automodel/compare.py` recalculates both sets of errors and total travel
times from the simulated trajectories.

```bash
python src/sr_traffic/fd/results.py --road_name I80 --task prediction
for i in 1 2 3 4 5; do python automodel/review.py "$i"; done
python automodel/compare.py
python automodel/plot.py
python automodel/paper.py
```

Baseline tables and plots go to `results/I80/prediction/`. The Automodel
archive contains the [final coefficients and errors](automodel/adaptive_50_400/final/comparison.csv),
[round-by-round scores](automodel/adaptive_50_400/progress.svg) and
[validation window errors](automodel/adaptive_50_400/windows.svg).
`automodel/paper.py` regenerates both [paper figures](paper/figures/) from
the same ten simulations reported in the [traffic section](paper/automodel_traffic_use_case.tex).

## Recalibrate a classical baseline

Each YAML file under `src/sr_traffic/fd/configs/` defines the calibration
problem for one baseline.

| YAML field | Meaning |
|---|---|
| `road_name` | Dataset passed to preprocessing. The supplied configs use `I80`. |
| `task` | Split strategy: `prediction` splits chronologically; `reconstruction` holds out spatial locations. |
| `flux` | Case-sensitive flux function from `src/sr_traffic/fd/diagrams.py`. |
| `bounds` | Two arrays, `[lower_bounds, upper_bounds]`, ordered like the selected flux function's parameters after `rho`. |

Each pair of bounds follows the parameter order for its diagram.

| Config | Parameter order | Meaning |
|---|---|---|
| `greenshields.yaml` | `v_max`, `rho_max` | Free-flow speed, jam density |
| `idm.yaml` | `s0`, `T`, `delta`, `v0` | Minimum gap, time headway, acceleration exponent, desired speed |
| `weidmann.yaml` | `v_max`, `rho_max`, `lambda_w` | Free-flow speed, jam density, curve-shape parameter |
| `triangular.yaml` | `V_0`, `l_eff`, `T` | Free-flow speed, effective vehicle length, time headway |
| `del_castillo.yaml` | `C_jam`, `V_max`, `rho_max`, `theta` | Congested wave speed magnitude, free-flow speed, jam density, curve shape |

The bounds use normalized units. Del Castillo's jam density must cover the
maximum prescribed boundary density over the full prediction interval.
[`calibration.py`](src/sr_traffic/fd/calibration.py)
uses forward simulations to score the midpoint and, by default, 1,024 Latin
hypercube samples. Only Weidmann uses differential evolution for screening.
It starts with 64 Latin hypercube samples and evaluates 15 generations of
64 proposals each. All proposals remain eligible for refinement, including
those rejected by differential evolution. Both methods use seed 11.
The script ranks valid candidates by calibration error and keeps up to
12 starts for bounded L-BFGS-B. Each start must be at least
0.15 away from every earlier selection in Euclidean distance after scaling
each parameter to the interval [0, 1] using its bounds.
During L-BFGS-B refinement, [`adjoint.py`](src/sr_traffic/fd/adjoint.py)
computes gradients by reverse differentiation through the discrete time
steps and implicit differentiation of the IDM equilibrium equation.

Run the calibration for one diagram by choosing its YAML file.

```bash
python src/sr_traffic/fd/calibration.py --config src/sr_traffic/fd/configs/greenshields.yaml
```

The script prints the lowest calibration $`E_{\mathrm{data}}`$ and the fitted
coefficient vector in the order shown above. The evaluation script reads
the stored coefficients from [`baselines.py`](src/sr_traffic/fd/baselines.py).

## Fit or score a multiplicative correction

Edit `multiplier` in [`automodel/template.py`](automodel/template.py) to
define $`g(\rho; c)`$. The solver uses $`q(\rho) g(\rho; c)`$ at each time
step. The function takes a DCTKit primal 0-cochain and a parameter vector
and returns a dimensionless primal 0-cochain on the same mesh.
Whenever you change `multiplier`, update `EXPRESSION` to match the
multiplier alone, for example `"exp(slope * rho)"`. The template parses
this string and counts the nodes in its expression tree for model selection.

Run one candidate at a time. The template fits its correction coefficients
on training samples 0–63 using the baseline's screening method and adjoint
L-BFGS-B. It then scores the fitted correction on validation samples 64–107.
Use the reported node count and four window errors to apply the
[selection rule](#how-automodel-searched-for-corrections) to candidates
for the same diagram. Run `python automodel/reference.py` to print the
classical baseline errors for those windows.

The example uses $`g(\rho; c) = \exp(c\rho)`$. Training and final refitting
each start with bounds of $`[-50, 50]`$ per coefficient. If any coefficient
reaches an endpoint, the template doubles all bounds and repeats screening
and optimization, up to $`[-400, 400]`$.

```bash
python automodel/template.py --baseline greenshields
```

Set `BOUNDS` to two lists of initial lower and upper bounds in coefficient order.
Use JAX-compatible operations in `multiplier`. Leave `SPATIAL = False` for
pointwise functions. Set `SPATIAL = True` when a multiplier uses neighboring
densities, for example through a convolution. This computes the full flux
Jacobian and uses its absolute row sums for the numerical wave speed.

Supply `--parameters` to score fixed coefficients on validation without
fitting. For the example, zero recovers the classical baseline.

```bash
python automodel/template.py --baseline greenshields --parameters 0.0
```

Set `multiplier`, `EXPRESSION`, `BOUNDS` and `SPATIAL` for the selected
structure and run `--final` once. This refits the correction on the combined
training and validation interval (0–107), then scores the refitted coefficients
on test samples 108–179.

```bash
python automodel/template.py --baseline greenshields --final
```

Choose `greenshields`, `idm`, `weidmann`, `triangular`, or `del_castillo` with `--baseline`.
The split controls which observations enter the correction fit. Both stages
use fixed baseline coefficients calibrated on samples 0–107 and the dataset's
original density normalization, which uses the maximum over the full record.

## Acknowledgements

This work is supported by the European Union (European Research Council (ERC),
ALPS, 101039481). Views and opinions expressed are those of the authors only and
do not necessarily reflect those of the European Union or the ERC Executive
Agency. Neither the European Union nor the granting authority can be held
responsible for them.

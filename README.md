# Predicting the Syracuse Fall Time

For a positive odd integer $n$, define the **Syracuse map** by

```math
\mathrm{Syr}(n)=\frac{3n+1}{2^{\nu_2(3n+1)}},
```

where $`\nu_2(r)`$ is the largest nonnegative integer $a$ such that $`2^a`$ divides the integer $r$.

For odd $`n\ge3`$, let $`n_0=n`$ and $`n_{j+1}=\mathrm{Syr}(n_j)`$. The **fall time** of $n$ is

```math
\sigma(n)=\min\{j\ge1:n_j < n\},
```

with $`\sigma(n)=\infty`$ if the orbit never falls below $n$. For instance,

```math
7\longrightarrow11\longrightarrow17\longrightarrow13\longrightarrow5,
```

so $`\sigma(7)=4`$.

We investigate how well the fall time can be predicted from the low binary digits of $n$, without following the orbit during prediction. We examine what these bits determine about the early Syracuse steps and give sufficient conditions under which larger integers in the same residue class have equal fall times.

See the [report (PDF)](report/report.pdf) for the mathematical arguments and experimental details.

## Data and results

The [main dataset](data/main_dataset.csv) contains 500,000 consecutive odd integers from 3 to 1,000,001, randomly split into training (70%), validation (15%) and test (15%) sets. A separate [higher-range dataset](data/highrange_dataset.csv) of 100,000 consecutive odd integers from 10,000,001 to 10,199,999 is used only for testing.

The predictors use the natural logarithm of the fall time as the target. Linear regression and one multilayer perceptron (MLP) use the lowest 20 bits and two capped valuations:

```math
\min\{\nu_2(3n+1),20\},\qquad \min\{\nu_2(n+1),20\}.
```

The other MLP uses only the lowest 20 bits. The capped valuations are themselves determined by these bits. The lookup predictors use the median of the training targets in each residue class modulo $`2^{16}`$ or $`2^{20}`$, with the overall training median used for unseen classes.

Predicted log fall times are exponentiated and rounded to the nearest positive integer, with halfway values rounded up. The table shows the percentage of predictions that match the actual fall time.

| Predictor | Main test | Higher-range test |
| --- | ---: | ---: |
| Training median | 50.11% | 50.00% |
| Linear regression | 54.91% | 54.91% |
| 16-bit lookup | 93.97% | 94.12% |
| 20-bit lookup | 50.11% | 81.56% |
| MLP, bits and valuations | 90.14% | 90.11% |
| MLP, bits only | 89.67% | 90.02% |

The 16-bit lookup performs best on both test sets. The 20-bit lookup reduces to the constant baseline on the main test set because none of its residues modulo $`2^{20}`$ occurs in the training set.

Using the proposition in the report, we also obtain a lower bound of $`30254/2^{15} \approx 92.33\%`$ for the accuracy of the 16-bit lookup in every block of $`2^{15}`$ consecutive odd integers beyond $`10^6+1`$. Finally, we show that any predictor that returns a finite fall time based only on a fixed number of low bits cannot be correct for every odd $`n > 3`$.

The full test results, including the mean absolute and mean squared errors on the log scale, are in [metrics.csv](results/metrics.csv). The counts used to obtain the lower bound are in [low_bit_analysis.txt](results/low_bit_analysis.txt).

## Running the code

The project was developed using Python 3.12. From the repository root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The datasets and results are included. To reproduce them, run:

```bash
python -m src.generate_data
python -m src.experiments
python -m src.low_bit_analysis
```

These commands regenerate the datasets, train and evaluate the predictors, and check the conditions of the proposition. They overwrite the corresponding files in `data/` and `results/`. Neural-network results may vary across software versions and hardware.

To run the tests:

```bash
python -m pytest -q
```

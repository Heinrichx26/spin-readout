# How Connectivity Limits Two-Layer Readout of Spin Correlations

Yanhong Lu

These files reproduce the analytical curves, finite-dimensional checks and calibration-based circuit comparisons. All device results are calculations using historical calibration snapshots. The circuit files are measurement suffixes for a supplied input state.

The version accompanying the manuscript is [v1.0.0](https://github.com/Heinrichx26/spin-readout/releases/tag/v1.0.0). Citation metadata are in `CITATION.cff`. The software is distributed under the [MIT License](LICENSE).

## Environment

Use Python 3.11 and install `python -m pip install -r requirements.txt`. Run the commands from the root of this directory. The scripts locate all paths relative to their own files. The numerical checks use fixed seeds. The integer optimization uses the mixed-integer solver in SciPy. Equivalent optimal layouts can differ between solver versions.

## Regenerating the figures from saved data

`python -B src/figures.py full` reads `results/connectivity_full.json`, `results/selection_full.json`, `results/transition_full.json`, `results/plaquette_full.json` and `results/circuit_check_full.json` and writes four vector graphics in `article/figures/`. The main figures are `connectivity.pdf` and `plaquette.pdf`. The numerical calculations are independent of figure production. The plotted reduction is one minus the ratio of the indicated variance to that of direct measurement on the same graph.

## Reproducing the calculations

Run `python -B src/reproduce.py smoke` for the small checks, then `python -B src/reproduce.py full` for the complete calculations. The latter checks the previous smoke run and compares the numerical results with the distributed reference files. The driver uses a temporary working directory and preserves the distributed results. To run one calculation separately, replace `smoke` with `full` in its command after the smoke run succeeds.

| Command | Output and role |
| --- | --- |
| `python -B src/readout.py smoke` | Detector matrices, exhaustive codes, compression inequalities and critical window |
| `python -B src/pauli_check.py smoke` | Clifford group identities, finite moment tests and exponents |
| `python -B src/connectivity.py smoke` | Graph packing, optimal schedules, exhaustive grids and Figure 1 |
| `python -B src/selection.py smoke` | Postselection: broadcast schedules, path partitions, binary detection, half-size codes and coherent circuits |
| `python -B src/transition.py smoke` | Bounds on posterior collision and two exponents for a separate capacity plot |
| `python -B src/locality.py smoke` | Complementary spin bases, outer code and fault propagation |
| `python -B src/placement.py smoke --task parity` | Hardware layouts, variance factors, objective bounds, calibration identifiers |
| `python -B src/circuit_check.py smoke` | Optimized repetition comparison, 18-case table in full mode, independent operator checks, standalone layout plot |
| `python -B src/plaquette.py smoke` | Two-layer square schedules, posterior information, distributions on circuits and parity queries, Figure 2 |
| `python -B src/budget.py smoke` | Two-layer circuits with arbitrary connectivity, exact four-input coefficients and a three-layer Hamming circuit |

Run `placement.py` before `circuit_check.py` with the same mode. `results/circuit_check_full.json` contains the rows of the comparison table. The `three` fields use depolarizing gates; `robust` fields are variance upper bounds for independent stochastic Pauli errors at the calibrated infidelities. `results/parity_placement_full.json` gives all selected sites and local gates, with block-local control and target indices. Each block lists data sites first. A variance ratio is a ratio of copy counts at equal variance for the sample mean, up to rounding to whole copies.

## Connectivity and circuit synthesis

`results/connectivity_full.json` contains the optimized input count and integer solver bound for each device. The graph retains exactly the links accepted by `load_device` in `placement.py`; the optimization uses connectivity alone. Each `layers` entry contains two lists of directed controlled-NOT pairs, control first, in physical site numbers. Initialize check sites to zero and rotate data to the chosen common axis before the two layers. The independent error model and ideal gates define the small-noise criterion. The `ladders` entries compare the packing optimum with a separate search over oriented matchings, input placements and nonzero binary differences on every subgraph of three small grids. Different solver versions may return different optimal schedules.

## Postselection

`results/selection_full.json` compares all auxiliary placements on every labeled graph with two through five vertices. In `by_inputs`, index `i` counts graphs with optimum `i` protected inputs per retained record. `accepted_by_weight` counts accepted error masks on two independent four-site paths. `half_codes` enumerates all half-size codebooks through length four and minimizes the sum of accepted purity loss and rejection weighted by `(m-1)/m` separately at each report. `coherent` tests the two-layer bound for 64 eight-site unitary circuits, alternating overlapping and disjoint auxiliary cones. Each two-qubit matrix is the unitary factor of a complex Gaussian matrix. The reported ratios divide the optimized filter cost at weight 3/4 by the finite-noise lower bound. The noise values test small errors, the calibration example, an intermediate point and the completely random limit.

## Four inputs with a variable auxiliary budget

`results/budget_full.json` lists the exact minimax first derivative of the excess variance for controlled-NOT schedules with ideal gates and arbitrary links. Each symbol is a four-bit mask for a binary linear form. Values are sorted up to output permutation. Two generators enumerate the images independently. An input permutation is sampled uniformly for each map in `mixture`; `dual` is a probability distribution over query weights one through four. Both certificates use fractions, evaluated against all profiles. The numerical check extrapolates the slope at two small positive flip probabilities from a full likelihood calculation. The separate three-layer example uses sites 0 to 3 for data and 4 to 6 for checks.

## Two layers on a square

The nine physical sites are numbered from zero in row-major order. The input order is 0, 2, 6, 8. Each pair in `layers` is a control and target. The `low_noise` curves are excess variance relative to the ideal two-axis value of two. The `rows` give the noise sweep, optimized deterministic and randomized variances, the optimal mixing probabilities and a dual distribution on the 15 nonconstant parities in binary order. `general` allows all enumerated schedules and `repetition` restricts additions to unused targets. Gates controlled by ideally blank wires are pruned. The homogeneous reference parameters are medians of six device summaries. The full run independently checks all 10,897 schedules at that reference point using probability propagation and binary Fourier transforms.

## Calibration inputs and example circuits

The source is [Qiskit IBM Runtime 0.40.1](https://pypi.org/project/qiskit-ibm-runtime/0.40.1/). The input files `props_<device>.json` come from the installed package under `fake_provider/backends/<device>/`. The program reads the six snapshots for Brisbane, Kyiv, Sherbrooke, Torino, Fez, and Marrakesh. The recorded dates, SHA-256 hashes and omitted gate records are in the layout file. The two assignment probabilities and the native two-site gate infidelity are used separately. Ideal local basis changes and storage are assumed. The hardware graphs and historical numerical parameters are provided by the dependency under its own terms.

`results/circuits/full` contains Open Quantum Assembly Language 2.0 examples for the 88-input Torino layouts. Each `labels.json` maps data positions, shifts, and classical outcomes to physical sites. The two circuits in a layout use one sampled shift. A statistical experiment draws a new uniform shift and basis for each shot, prepends the desired state preparation, and uses the recorded choices and calibrated block response in the estimator. The register numbering is retained, including idle sites.

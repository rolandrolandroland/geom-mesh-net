# Geom Mesh Net

**Calibrated simulation-based inference for clustered 3D point clouds.** Atom
probe tomography maps a material atom by atom in 3D. Given such a point cloud,
this project estimates the properties of the nanoscale clusters inside it and
reports how far to trust each estimate.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Two dot plots of the four cluster parameters. Left: the stated 90% intervals contain the true value between 88% and 92% of the time. Right: the data narrow three of the estimates by 65% to 90%, and the radius spread by only 4%.](docs/figures/readme_calibration.png)

*Left: how often the model's stated 90% interval contained the true value, in
ten-fold cross-validation over 1,000 simulated patterns. Right: how much the data
narrowed each estimate relative to the prior (1 − posterior sd / prior sd),
averaged over 100 held-out patterns.*

- **Honest error bars.** For all four cluster parameters, the 90% intervals
  contained the true value 88–92% of the time, cross-validated over 1,000
  simulated patterns of 216,000 atoms each. Where the data say almost nothing, as
  for the spread of cluster radii, the posterior stays 96% as wide as the prior
  instead of inventing precision.
- **Beats tuned baselines on a frozen benchmark.** Fitted only to the atoms a
  detector records in one pattern, a Fourier-feature network estimates the solute
  field better than tuned kernel smoothing in 48 of 52 test cells where smoothing
  left room, closing a median 68% of the gap. Every setting was frozen on
  development cells before a test cell was fitted.
- **Tested against closed forms.** 631 tests. Where a closed form exists they
  check against it rather than against a recorded output: Ripley's K against its
  analytic value on Poisson patterns, for example.

**Techniques:** simulation-based inference · conditional normalizing flows and
deep ensembles in PyTorch · simulation-based calibration · spatial statistics
(Ripley's K, G, F, cross-G) · implicit neural fields with Fourier features ·
staged experiments with gates stated in advance

[Experiment walkthroughs](docs/experiments/) · [Roadmap](project_roadmap.md) ·
[Full write-up](README_detailed.md) ·
[Method paper (*Ultramicroscopy*, 2023)](https://doi.org/10.1016/j.ultramic.2023.113687)

## Three questions

Atom probe tomography reconstructs a small volume of material as a point cloud:
one point per detected atom, labelled by element. Solute atoms often gather into
nanoscale clusters. The detector records only a fraction of the atoms, and a
single solute atom could belong to a cluster or to the matrix around it, so
structure has to be read from many labels at once.

The project asks three questions of such a cloud, each more detailed than the
last. All three are posed on simulations whose truth is known, so every answer
is scored against it.

| Question | The answer is | Status, on simulations |
| --- | --- | --- |
| [1. What are the clusters like?](#1-what-are-the-clusters-like) | Calibrated ranges for their concentrations and size | **Answered.** The 90% intervals hold the truth 88–92% of the time |
| [2. Where exactly is the solute?](#2-where-exactly-is-the-solute) | A probability of solute at every location | **Answered.** A neural field beats tuned smoothing in 48 of 52 cells with room to improve |
| [3. Can that map measure a physical constant?](#3-can-that-map-measure-a-physical-constant) | Each particle's radius and surface concentration, then the constant | **Open.** The law improves the map, but the constant needs the true radii |

### 1. What are the clusters like?

Three properties matter: the solute concentration inside the clusters, the
concentration left in the surrounding matrix, and the clusters' sizes. Standard
practice computes spatial summary functions (*G*, *F*, *K* and the guest-to-host
cross-*G*), compares them with a random baseline, and argues that clustering is
present. That establishes *whether* structure exists. It does not deliver the
parameters, or any error bars, because the likelihood of an observed point cloud
has no closed form.

This project treats the question as simulation-based inference. It simulates
point clouds whose parameters are known, summarizes each one, and trains a model
to return the posterior distribution of the parameters given the summaries.

### 2. Where exactly is the solute?

The answer here is a field: the probability that each location holds a solute
atom. Practitioners estimate it by kernel smoothing. On real data there is no
truth to score such a map against, so this project replays the simulator to get
the exact field. It then scores smoothing, and a neural field fitted to one
cloud's recorded atoms, against it.

### 3. Can that map measure a physical constant?

A second simulator adds physics. Solute in the matrix diffuses around each
precipitate, and smaller precipitates hold a higher surface concentration: the
Gibbs–Thomson effect. Its strength, the capillary length, is a material
constant. Reading it from a point cloud needs each particle's radius and the
concentration at its surface, so this question depends on finding the particles
accurately.

Imposing the diffusion law improves the map, but the capillary length comes out
right only when the true particle geometry is supplied. Fitting the geometry
together with the law does not yet converge, so this track is paused until the
deployment track's first release ships.

## How it works

### Parameter inference

```mermaid
flowchart LR
    sim["Simulator<br/>4 parameters drawn<br/>from known priors"] --> cloud["3D point cloud<br/>216,000 labelled atoms"]
    cloud --> stats["14 spatial statistics<br/>from G, F, K, cross-G"]
    stats --> flows["Ensemble of five<br/>normalizing flows"]
    flows --> post["Posterior over<br/>the 4 parameters"]
    post --> check["Checks: SBC ranks<br/>and interval coverage"]
```

1. **Simulate.** [`clustersim.py`](geom_mesh_net/simulation/clustersim.py) places
   clusters of guest atoms among host atoms. Each pattern draws four parameters
   from known uniform priors: the in-cluster concentration `rho_c`, the matrix
   concentration `rho_b`, the mean cluster radius `cr` and the relative spread of
   the radii `rb`.
2. **Summarize.**
   [`paper_spatial_features.py`](geom_mesh_net/statistics/paper_spatial_features.py)
   reduces each pattern to 14 scalar features of its observed-minus-expected
   summary curves, following Bennett et al. (2023): four from *G*, two from *F*,
   five from *K* and three from cross-*G*.
3. **Learn the posterior.** [`flow.py`](geom_mesh_net/inference/flow.py) fits a
   conditional normalizing flow by maximum likelihood on simulated
   (parameter, feature) pairs. Because the pairs come from the joint distribution,
   the minimizer of that loss is the true posterior. Five flows form an ensemble.
4. **Check it.** [`calibration.py`](geom_mesh_net/inference/calibration.py) runs
   simulation-based calibration (SBC) and interval coverage, cross-validated over
   all 1,000 patterns. The calibration claim belongs to the ensemble; a single flow
   covers less often.

### Field reconstruction

1. **An exact yardstick.** [`oracle.py`](geom_mesh_net/fields/oracle.py) replays
   the simulator's labelling to give every atom its exact probability of being
   solute.
2. **A frozen benchmark.** Test patterns are thinned to the atoms a detector
   would record at 10%, 37% or 80% efficiency. Splits, strata and masks are
   frozen and checksummed before the stages run.
3. **Baselines.** [`baselines.py`](geom_mesh_net/fields/baselines.py) provides a
   constant guess and two kernel smoothers: one with a single bandwidth, the
   standard atom probe method, and one whose bandwidth adapts to local solute
   density. Each is tuned by cross-validated log loss.
4. **A neural field.** [`implicit.py`](geom_mesh_net/neural/implicit.py) fits an
   MLP on random Fourier features of position to one pattern's recorded atoms.
   Its settings were fixed on development cells before any test cell was fitted.
5. **Scoring.** Each method sees only the recorded atoms and is scored on the
   atoms the detector missed, by its excess log loss per atom over the exact
   field.

## Quickstart

```bash
git clone https://github.com/rolandrolandroland/geom-mesh-net.git
cd geom-mesh-net
mamba create -n geom_mesh_net python=3.10
mamba activate geom_mesh_net
mamba install numpy scipy matplotlib pandas pyvista -c conda-forge
pip install torch plotly trame trame-vtk trame-vuetify
pip install -e ".[dev,notebooks]"
python -m pytest -q
```

The suite takes under two minutes on a laptop. On a fresh clone 627 tests pass
and 4 skip, because they need the simulated datasets, which are not in version
control; with the data generated, all 631 run. The tests compare against closed
forms wherever one exists, so they catch real errors rather than merely detecting
change: Ripley's K against the analytic CSR value on Poisson patterns, the
Kaplan-Meier estimator against a hand-worked censored example, and the CSR
baselines against their closed forms.

The trained model is not in the repository yet, so a posterior currently means
generating the data and refitting, as below. A packaged predictor, an API and a
web demo are planned; see
[Track 3 of the roadmap](project_roadmap.md#track-3--deployment).

## Reproducing the results

### Data

The datasets are not in version control. To regenerate the main one:

```bash
PYTHONPATH=. python scripts/generate_data.py
```

This writes 1,000 patterns totalling roughly 5 GB. Reduce `n_sims` in that file
for a smaller set. See [`docs/guides/data_factory.md`](docs/guides/data_factory.md).

The simulator varies four parameters but writes only two of them to
`data/pattern_stats.npy`. The other two are recovered by replaying the seeded
generator, which is Stage 0 below. Run it before modifying
`scripts/generate_data.py`; see `experiments/inference/ROADMAP.md` section 2.2.

### Inference pipeline

```bash
python -m experiments.inference.recover_ground_truth                        # Stage 0
python -m experiments.inference.extract_features --workers 7                 # Stage 1
python -m experiments.inference.screen_features                             # informativeness
python -m experiments.inference.fit_posterior                               # Stage 2
python -m experiments.inference.validate_posterior --ensemble 5 --samples 1000  # Stage 3, ~11 min
```

Stage 3 is where the calibration numbers come from. Without `--ensemble 5` it
validates a single flow, whose coverage is lower. See
[`experiments/inference/ROADMAP.md`](experiments/inference/ROADMAP.md) for the
staged protocol, the gates, and what each stage measured.

### Reconstruction pipeline

```bash
python -m experiments.reconstruction.generate_random_centres    # benchmark dataset, ~2 min, 5 GB
python -m experiments.reconstruction.freeze_benchmark           # splits, strata, mask checksums
python -m experiments.reconstruction.stage0_oracle              # Stage 0 oracle and Gate 0, ~2 min
python -m experiments.reconstruction.stage1_baselines           # Stage 1 baselines and Gate 1, ~30 min
python -m experiments.reconstruction.stage4_particles --phase run  # diffusion particle pilot; conditional test
PYTHONPATH=. python docs/make_reconstruction_figures.py         # E10+ figures
```

See [`experiments/reconstruction/ROADMAP.md`](experiments/reconstruction/ROADMAP.md)
for the stages, the gates, and the pilot measurements that set them.

### Figures

`PYTHONPATH=. python docs/make_figures.py` redraws this README's figure and the
inference walkthroughs' figures from committed results files.

## Results

### Cluster parameters

| Parameter | 90% interval coverage | Uncertainty removed | SBC ranks | Carried by |
| --- | ---: | ---: | --- | --- |
| In-cluster concentration, `rho_c` | 91.9% | 86% | uniform | cross-*G* |
| Matrix concentration, `rho_b` | 90.2% | 90% | small bias | *G*, *F* |
| Mean cluster radius, `cr` | 88.5% | 65% | uniform | *K* |
| Radius spread, `rb` | 88.2% | 4% | uniform | nothing |

Coverage and SBC come from an ensemble of five flows, ten-fold cross-validated
over 1,000 patterns with 1,000 posterior draws each
([E4](docs/experiments/E4_calibration.md)). Uncertainty removed is
1 − posterior sd / prior sd, averaged over 100 held-out patterns
([E3](docs/experiments/E3_posterior_estimation.md)). "Carried by" names the
statistics an ablation finds each parameter depends on
([E5](docs/experiments/E5_feature_sufficiency.md)).

`rb` governs the variance of the cluster radii, and with a median of eight
clusters per pattern there is almost nothing to estimate a variance from. The
posterior says so and stays calibrated. Reporting honest ignorance is the
property a point estimate cannot have.

`rho_b`'s rank bias is traced to a confounding with the radius spread
([E7](docs/experiments/E7_rho_b_diagnosis.md)). With the whole pipeline re-run on
patterns whose cluster centres are random rather than on a lattice, the 90%
coverages were 90.4%, 89.4%, 89.0% and 87.9%, in the order above.

### Solute-field reconstruction

- **An exact yardstick.** Replaying the simulator gives every atom its exact
  probability of being a solute atom. Against the realised labels of 2.9 million
  in-sphere atoms, its logistic recalibration slope is 1.0007 and no reliability
  bin misses by more than 0.0008 ([E10](docs/experiments/E10_replay_oracle.md)).
- **Where the baselines leave room.** Standard kernel smoothing comes within 10%
  of that truth for large clusters at realistic detection efficiency. It leaves
  room in 92% of small-cluster cells, mostly at cluster rims and cores. Adapting
  the kernel width to guest density closes 41% of the gap it leaves
  ([E11](docs/experiments/E11_baselines_headroom.md)).
- **A field fitted to one pattern.** A Fourier-feature network beats the better
  of the two smoothers in 48 of 52 headroom cells and closes a median 68% of the
  gap standard smoothing leaves. Its four losses are all small clusters at 10%
  detection efficiency, by under 0.007 nats per atom. It is also better
  calibrated, with a median expected calibration error of 0.0046 against 0.0233
  and 0.0137 for the smoothers ([E19](docs/experiments/E19_fourier_field.md)).

### Physics from the field

- **The law helps prediction.** Fitting the diffusion law's constants around the
  detected particles beat an unconstrained network on matrix prediction in 31 of
  36 correctly specified test cells ([E17](docs/experiments/E17_physics_fit.md)).
- **The capillary length needs accurate radii.** Its median error was 3.49 times
  the Cramér–Rao bound, against a gate limit of 2, so Gate 5.2 failed. The
  screening length passed at 1.71. With the true geometry supplied, the
  capillary length's error fell to 0.84 times the bound
  ([E17](docs/experiments/E17_physics_fit.md)).
- **Wrong physics is mostly caught.** The acceptance rule rejected 61 of 72
  deliberately misspecified cases while accepting 24 of 36 correct ones
  ([E17](docs/experiments/E17_physics_fit.md)).
- **A soft physics penalty failed first.** A physics-informed network's penalty
  favoured an almost flat field at the wrong constants, by 3 to 144 times the
  most the labels could gain over a constant
  ([E16](docs/experiments/E16_soft_pinn.md)).

## Limitations

- **Simulated data only.** Every number here is measured on simulations. A real
  measurement brings detector efficiency, trajectory aberrations and
  non-spherical clusters that the simulator does not model. A model trained on
  simulation can give confident, calibrated-looking, wrong answers on real data,
  and simulation-based calibration cannot detect that. Real data is a separate
  research problem; see section 5.4 of the [full write-up](README_detailed.md).
- **Calibration describes the procedure.** Cross-validation shows how the
  training procedure behaves. A single frozen model will get its own check on
  fresh simulations as part of the deployment track.
- **Only inside the simulated ranges.** The model has seen parameters only
  within the priors, and nothing yet flags an input from outside them.
- **One remaining bias.** `rho_b`'s SBC ranks depart slightly from uniform,
  although its coverage is on target.

## Research log

The research runs as staged protocols. Each stage states its gate in advance,
and a failed gate is recorded as a finding rather than tuned away. Every
stage has a walkthrough in [`docs/experiments/`](docs/experiments/). For where all
three tracks stand, including deployment, see
[`project_roadmap.md`](project_roadmap.md).

### Inference of cluster parameters

Specified in [`experiments/inference/ROADMAP.md`](experiments/inference/ROADMAP.md).
Its section 8 records corrections to the feature library, some of which affect
the earlier results.

| Stage | Outcome |
| --- | --- |
| 0. Ground-truth recovery | Done. Two parameters were never saved; replaying the factory's seeded generator recovers them ([E1](docs/experiments/E1_ground_truth_recovery.md)) |
| 1. Feature extraction | Done for all 1,000 patterns ([E2](docs/experiments/E2_feature_extraction.md)) |
| 2. Amortized posterior | Done ([E3](docs/experiments/E3_posterior_estimation.md)) |
| 3. Calibration and coverage | **Gate passed** ([E4](docs/experiments/E4_calibration.md)) |
| Follow-ups | Feature sufficiency ([E5](docs/experiments/E5_feature_sufficiency.md)), observation augmentation ([E6](docs/experiments/E6_observation_augmentation.md)) and the `rho_b` bias ([E7](docs/experiments/E7_rho_b_diagnosis.md)) |

### Neural-field experiments

| Experiment | Outcome |
| --- | --- |
| Global feature validation | Numerical validation of the ported summary functions on ten patterns ([E8](docs/experiments/E8_global_feature_validation.md)) |
| Local features in a neural field | **Finding:** the prespecified interpolation gate failed for all three patterns, so the work stopped as designed ([E9](docs/experiments/E9_local_feature_neural_field.md), [report](experiments/neural_field/methodology_01_results/report/REPORT.md)) |

### Reconstruction of the solute field

Specified in
[`experiments/reconstruction/ROADMAP.md`](experiments/reconstruction/ROADMAP.md).

| Stage | Outcome |
| --- | --- |
| 0. Replay oracle | **Gate passed** ([E10](docs/experiments/E10_replay_oracle.md)) |
| 1. Baselines and headroom map | **Gate passed:** 48% of test cells have headroom ([E11](docs/experiments/E11_baselines_headroom.md)) |
| 2. A field fitted to one pattern | **Gate passed** ([E19](docs/experiments/E19_fourier_field.md)) |
| 5.1. A simulator with a diffusion law | **Gate passed** ([E15](docs/experiments/E15_diffusion_simulator.md)) |
| 5.2. The law as a constraint | **Finding:** a physics-informed network preferred the wrong physics ([E16](docs/experiments/E16_soft_pinn.md)). Imposing the law exactly improves matrix prediction but misses the capillary-recovery criterion, so the gate failed ([E17](docs/experiments/E17_physics_fit.md)) |
| Joint fit of precipitates and law | Experimental ([E18](docs/experiments/E18_joint_geometry.md)) |
| Fields to measured precipitates | **Finding:** the pilot failed promotion. The Fourier field predicts better, but its detector missed 35 particles against the Gaussian detector's 8 across four confirmation patterns. The reserved test is unevaluated ([E20](docs/experiments/E20_field_to_particles.md)) |
| Constrained geometry fitting | **Paused (open problem).** The constrained fitter and the boundary comparison are implemented. Chemistry and profile fits converge with the geometry fixed, but none of the 15 fits that release it converge, even from sequential warm starts, so the comparison has not run ([E21](docs/experiments/E21_constrained_geometry.md), [solver diagnosis](docs/experiments/E21_solver_diagnosis.md)). Paused until the first deployment release ships |

**Scope of the physics-inference results** (corrected 29 October 2026). E18's
single-fit error-to-Fisher-scale ratios do not establish a precision floor or
calibrated uncertainty. The historical joint fitter can produce overlapping
spheres and clips probabilities; E20 flags these failures after fitting. Its
numerical diagnostics do not establish parameter identifiability. These are
synthetic-data research baselines. The
[physics-inference implementation plan](docs/guides/physics_inference_implementation_plan.md)
sets out feasible fitting, controlled boundary comparisons and uncertainty
validation.

## Repository layout

```
geom_mesh_net/                    the library (installed with pip install -e .)
  simulation/
    clustersim.py                 simulate clustered marked point patterns
    parameters.py                 the four parameters, their prior, the data factory's draws
  statistics/
    paper_spatial_features.py     G, F, K, cross-G and the 14 scalar features
    presets.py                    named feature configurations shared by both tracks
    feature_cache.py              offline feature caching
    barcode.py                    binned pair-correlation "spatial barcode"
  fields/
    oracle.py                     exact guest probabilities by replaying the simulator
    baselines.py                  kernel-smoothing baselines B0, B1, B2
    point_cloud.py                voxel guest-probability fields
    density_grid.py               density grids from simulation parameters (deprecated as ground truth)
    physics.py                    screened diffusion field around precipitates (Stage 5)
    misspecified.py               matrix fields that break that law (Stage 5.2 controls)
    cluster_extraction.py         precipitates and matrix atoms from a smoothed field (Stage 5.2)
    particle_detection.py         common field extraction, point clustering, matching and measurements (E20)
    particle_physics.py           joint-fit adapter with explicit physical-validity diagnostics (E20)
    joint_fit.py                  experimental joint geometry/constants fitter (E18)
  neural/
    datasets.py                   torch Dataset and collate function
    models.py                     neural field models
    implicit.py                   Fourier and SIREN fields; physics penalties and the analytic diffusion family
  inference/
    flow.py                       conditional normalizing flow
    calibration.py                simulation-based calibration and coverage
  viz/                            3D plotting and benchmark figures
  paths.py                        data, experiment and figure locations
  core_functions/                 deprecated aliases for the old module names

experiments/                      run from the repository root as python -m experiments.<track>.<script>
  inference/                      posterior inference of cluster parameters (E1-E7)
  reconstruction/                 reconstruction of the solute field (E10 onward)
  neural_field/                   neural field experiments and their results (E8, E9)
scripts/generate_data.py          the data factory that wrote data/
tests/                            regression tests
docs/
  experiments/                    one walkthrough per experiment
  guides/                         introductory explanatory documents and notebook
  figures/                        figures used by this README and the walkthroughs
deprecated_code/                  superseded scripts, kept for reference
data/                             1,000 simulated patterns (gitignored, ~5 GB)
data_random_centres/              the same parameters with random cluster centres (gitignored, ~5 GB)
data_diffusion/                   Stage 5 patterns: separated precipitates in a diffusion field (gitignored, ~0.8 GB)
```

## Implementation notes

The old imports, such as `from geom_mesh_net.core_functions import clustersim`,
still work but raise a `DeprecationWarning`. Each old name resolves to the same
module object as the new one. The datasets can live elsewhere: set
`GEOM_MESH_NET_DATA`, `GEOM_MESH_NET_DATA_RANDOM_CENTRES`,
`GEOM_MESH_NET_DATA_SHARED_UPP` or `GEOM_MESH_NET_DATA_DIFFUSION` (see
`geom_mesh_net/paths.py`).

### The K transform

The K transform is selectable via `PaperFeatureConfig.k_transform` and defaults
to `"sqrt"`, matching the Bennett et al. feature definitions the project ports.
`"cube_root"` is available for comparison — it is the variance-stabilizing form
for a 3D CSR process — but it changes the feature semantics, so it is opt-in.

The setting that *does* need attention is `k_r_max`. Under `sqrt` the default of
10.0 leaves roughly two thirds of patterns with no interior K extremum, so the
radius-valued features silently return a grid endpoint. Set it from the physical
cluster scale; for `data/` that is 40.0. `PaperFeatureResult.k_extrema_interior`
reports whether each extremum was real. See `experiments/inference/ROADMAP.md`
section 8.3.

## Further reading

- [`README_detailed.md`](README_detailed.md) — the full account in paper format,
  with an abstract, background, methods, results and discussion
- [`clustersim_introduction.md`](docs/guides/clustersim_introduction.md) — how
  the cluster simulation works
- [`data_factory.md`](docs/guides/data_factory.md) — generating the dataset
- [`load_data_train_network.md`](docs/guides/load_data_train_network.md) —
  loading patterns, voxelizing, and training a field
- [`clustersim_todo.md`](docs/guides/clustersim_todo.md) — open ideas
- [`field_to_particles_plan.md`](docs/guides/field_to_particles_plan.md) — detailed
  implementation and experiment outline for the neural-field particle pipeline
- [`physics_inference_implementation_plan.md`](docs/guides/physics_inference_implementation_plan.md)
  — proposed feasible fitter, fixed-candidate comparison, and calibrated
  uncertainty study
- [`EXPERIMENTAL_METHODOLOGY_01.md`](experiments/neural_field/EXPERIMENTAL_METHODOLOGY_01.md)
  and its [report](experiments/neural_field/methodology_01_results/report/REPORT.md)
  — whether spatially varying local features improve a per-pattern neural field;
  `experiments/inference/ROADMAP.md` section 12 revisits the interpretation
- [`PAPER_FEATURE_EXPERIMENTS.md`](experiments/neural_field/PAPER_FEATURE_EXPERIMENTS.md)
  — a six-stage staged comparison, implemented but not yet run

## Background and citation

The spatial statistics and the 14-feature extraction are ported from the R
packages [`rapt`](https://github.com/rolandrolandroland/rapt) and `rTEM`, and
follow

> Bennett, R. A., Proudian, A. P., & Zimmerman, J. D. (2023). Cluster
> characterization in atom probe tomography: Machine learning using multiple
> summary functions. *Ultramicroscopy* **247**, 113687.
> https://doi.org/10.1016/j.ultramic.2023.113687

`feature_method="rapt"` reproduces rapt's extraction exactly.
`feature_method="legacy_port"` keeps the earlier port used for the results above,
which matches rapt wherever rapt defines a feature.

## Licence

MIT, © 2026 Roland A. Bennett. See [`LICENSE`](LICENSE).

# Fractional Poro-Viscoelasticity

**How much can tracer concentrations reveal about the mechanical memory of a porous solid?** This repository contains the finite element solver and numerical experiments used to study that question. The solver computes deformation and fluid flow, then uses the resulting velocity to transport a passive tracer. The inverse experiments use simulated concentrations to estimate material and transport parameters.

[Installation](#installation) · [First experiment](#first-experiment) · [Experiment guide](#experiment-guide) · [BraTS data](#brats-data) · [Citation](#citation) · [MIT license](LICENSE)

> **Companion manuscript**  
> Giovanni Giuseppe Iacuzzo, Angela Ricciardello and Marianna Ruggieri. *Identifiability of mechanical memory from tracer measurements in fractional poro-viscoelasticity.*  
> See Sections 2–3 for the model and identifiability criteria, Section 4 for the numerical protocols and Section 5 for the results.

## Where to start

| Goal | Start with | Required inputs |
| --- | --- | --- |
| Check the installation | [Caputo time stepping tests](tests/test_01_caputo_l1.py) | Compiled solver |
| See how flow affects parameter recovery | [Unit square experiment](#first-experiment) | Compiled solver and included configuration files |
| Check convergence and balance laws | [Forward verification](#forward-verification) | Included configuration files. MRI overlay is optional. |
| Run a simulation on an anatomical domain | [BraTS workflow](#brats-data) | Five external NIfTI volumes |
| Compare sensor layouts and mesh resolutions | [Anatomical inverse studies](#anatomical-inverse-studies) | Meshes, sensor coordinates and reference outputs |

## Installation

The setup script was developed for **macOS on Apple Silicon**. Run the commands below from a Bash or Zsh terminal. The native solver requires a C++20 compiler and **[deal.II](https://github.com/dealii/dealii) 9.5.1 or later** built for the same architecture. On macOS, install the Xcode Command Line Tools with `xcode-select --install` if needed.

Install deal.II separately, for example with [candi](https://github.com/dealii/candi). Have Micromamba, Mamba or Conda available. The [environment specification](environment.yml) supplies Python 3.11, CMake, Ninja, Eigen, pybind11 and the scientific Python dependencies.

### Get the code

```bash
git clone https://github.com/GiovanniIacuzzo/Fractional-Poro-Viscoelastic.git
cd Fractional-Poro-Viscoelastic
```

If you already have a checkout, open its root directory. Run all subsequent commands there.

### Build and verify

[prepare.sh](prepare.sh) looks for the latest installation under `~/dealii-candi/deal.II-*`. For a custom installation, set `DEAL_II_DIR` to the installation prefix containing `lib/cmake/deal.II/` before running the build.

```bash
bash prepare.sh --build
source ./activate_reteco.sh
python -c "import reteco._core as core; print(core.__file__)"
python -m pytest -q tests/test_01_caputo_l1.py
```

The import prints the path to the compiled extension. The tests check convergence, the backward Euler limit and the derivative of a constant. Run `source ./activate_reteco.sh` again in each new terminal session.

<details>
<summary>Build options and troubleshooting</summary>

- **deal.II discovery fails.** Check the installation prefix, compiler and architecture. The setup script checks for version 9.5.1 even though [CMakeLists.txt](CMakeLists.txt) specifies 9.5.0.
- **Python cannot import the extension.** Run the build with `--build`, then source the activation script. Running the setup script without this flag only prepares the environment and checks deal.II.
- **Linux installations.** Install a native environment manager first. The automatic Micromamba download in the setup script selects a macOS binary.
- **After editing C++ sources**, run `cmake --build build --parallel`. To run the full [test suite](tests/), use `python -m pytest tests/`.

</details>

## First experiment

Start with the unit square. This experiment needs no MRI data. It compares two loading conditions using the same 36 sensors and five observation times. The four unknowns are the transport order, mechanical order, diffusivity and elastic modulus.

```bash
python experiments/02_run_identifiability_study.py \
  --output-dir artifacts/02_identifiability \
  --eps-step 1e-4
```

Read the final JSON summary in the terminal. The manuscript reports the following comparison for the reference setup.

| Summary field | Reference value | Interpretation |
| --- | ---: | --- |
| `zero_flow_rank` | 2 | Only the two transport parameters affect tracer concentrations. |
| `active_flow_rank` | 4 | All four parameter sensitivities are locally independent. |

Full rank alone does not guarantee precise estimates. Inspect `active_flow_condition_number` alongside the rank to assess how strongly the observations distinguish the parameter directions.

The [experiment script](experiments/02_run_identifiability_study.py) writes `identifiability_report.json`, `jacobians_and_slices.npz` and Jacobian CSV files under `artifacts/02_identifiability/`. The [synthetic protocol](configs/twin_experiment_synthetic.yaml) defines the grids, loading and observations. The [physical configuration](configs/scales_and_physics.yaml) defines scales and material parameters.

For nonlinear profiles, rerun the command with `--profiles` and a separate output directory. Each profile point refits the remaining parameters and requires additional forward solves. Inspect `non_converged_profile_points` before interpreting the curves.

## Experiment guide

### Forward verification

```bash
python experiments/01_run_forward_verification.py
```

Open `artifacts/01_forward_verification/forward_verification_summary.json`. Compare errors across refinement levels using the [manufactured solution settings](configs/mms_benchmark.yaml). Under `energy_and_mass_verification`, inspect the discrete identity error, the work residual under time refinement and the relative tracer mass drift. The [verification script](experiments/01_run_forward_verification.py) also checks for optional BraTS images.

### From verification to parameter estimation

The numbers identify studies. Choose the script for the question of interest. Two scripts share the prefix `02`, so use the full filename.

| Question | Entry points |
| --- | --- |
| How do forcing and noise affect recovery? | [Forcing check](experiments/03b_validate_twin_forcing.py) · [Noise-free multistart](experiments/03a_run_twin_noise_free_multistart.py) · [Robustness](experiments/11_run_final_twin_robustness.py) |
| How do regularization and discretization affect the estimated mechanical order? | [Objective diagnostics](experiments/04_run_objective_and_lambda_diagnostics.py) · [Profiles](experiments/09_beta_profile_analysis.py) · [Mesh sensitivity](experiments/10_beta_mesh_sensitivity.py) |
| How sensitive is the fit to the optimizer? | [Budget](experiments/06_cpso_budget_diagnostic.py) · [Random seeds](experiments/07_cpso_multiseed_variability.py) · [Optimizer comparison](experiments/12_run_optimizer_benchmark.py) |
| How do flow intensity and the two memory terms affect the observations? | [Flow sensitivity](experiments/13_run_reviewer_identifiability_extensions.py) · [Inverse controls](experiments/14_run_reviewer_inverse_controls.py) · [Model variants](experiments/15_run_fractional_model_variants.py) |

See [all experiment scripts](experiments/) for the full set of studies and [configuration files](configs/) for the available protocols.

## BraTS data

The anatomical example uses **BraTS20_Training_001** from the [BraTS 2020 benchmark](https://www.med.upenn.edu/cbica/brats2020/data.html). Obtain the images and segmentation under the dataset's access terms. The repository excludes the original volumes. MRI supplies the geometry and tissue labels. All tracer measurements are simulated.

Place these five uncompressed files directly in `data/01_raw/`, as specified in the [anatomical configuration](configs/brats_anatomical_forward.yaml).

```text
data/01_raw/
├── BraTS20_Training_001_t1.nii
├── BraTS20_Training_001_t1ce.nii
├── BraTS20_Training_001_t2.nii
├── BraTS20_Training_001_flair.nii
└── BraTS20_Training_001_seg.nii
```

Run the [anatomical forward experiment](experiments/02_run_anatomical_forward.py) to generate the geometry report, mesh study and forward results.

```bash
python experiments/02_run_anatomical_forward.py \
  --config configs/brats_anatomical_forward.yaml
```

In `artifacts/02_anatomical_forward_clinical/`, review `geometry_quality_report.json` and check `all_mandatory_checks_passed` in `anatomical_forward_experiment_summary.json` before using the meshes downstream.

### Anatomical inverse studies

**Additional inputs are required.** Experiment 16 reads a predefined balanced sensor layout from `artifacts/16_regional_identifiability_pilot/sensor_points.json`. This pilot file is absent from the source distribution. For a new design, pass `--sensor-spec` with a JSON file whose `sensor_points` field contains an array of coordinate pairs in the computational domain. Reproducing the manuscript's exact comparison requires the original coordinates.

| Study | Purpose and prerequisites |
| --- | --- |
| [16 · Sensor design](experiments/16_run_anatomical_inverse_identifiability.py) | Compare balanced and edema-focused sensors using the reference mesh, geometry report, [material settings](configs/brats_region_materials_phaseBC.yaml) and balanced layout. |
| [17 · Nonlinear profiles](experiments/17_run_anatomical_beta_profiles.py) | Refit the other parameters at fixed mechanical order using the anatomical reference design. |
| [18 · Mesh dependence](experiments/18_run_anatomical_mesh_independent_inverse.py) | Generate and fit observations on different discretizations with cellwise material assignments. |
| [19 · Noise study](experiments/19_run_anatomical_noise_monte_carlo.py) | Run repeated inversions. Use a fresh output directory for a new campaign. Resume only with a matching manifest. |
| [20 · Fixed material field](experiments/20_run_anatomical_fixed_material_crossmesh.py) | Compare forward predictions across three meshes with a shared material field. Use `--mode field` before `--mode run`. |

Experiments 19 and 20 look for reference outputs in `artifacts/16_anatomical_fd_refinement/` by default. Experiment 16 writes to `artifacts/16_anatomical_svd_pilot/` by default. Set `--phase16-reference` to the compatible reference directory for your run. Check input paths and numerical settings before starting a campaign.

## Code and reproducibility

| Location | Contents |
| --- | --- |
| [C++ solver](cpp_core/src/) and [Python bindings](cpp_core/bindings/pybind_module.cpp) | Finite element assembly, fractional time stepping, transport and balance diagnostics |
| [Python package](python/reteco/) | [Forward solves](python/reteco/forward/), [observation operators](python/reteco/observation/), [sensitivity analysis](python/reteco/identifiability/) and [inverse solvers](python/reteco/inverse/) |
| [Figure scripts](replot/) | Regeneration of figures from saved numerical outputs |
| [Tests](tests/) | Checks for numerical kernels, observation operators and experiment protocols |

The build records package versions in `artifacts/conda_lock.json` and system information in `artifacts/environment_provenance.json`. Keep these files with the exact command, YAML inputs, random seeds and output directory for each run. Record the current revision with `git rev-parse HEAD`.

Generated results are excluded from Git. Once the corresponding outputs exist, run the [figure driver](replot/run_all_replots.py) with `python replot/run_all_replots.py`. For a single study, use the relevant script in [replot](replot/) and check its expected input paths first.

## Citation

When reporting results, cite the companion manuscript listed above and identify the software revision used. The following citation identifies the code revision used to prepare this guide. If you use another revision, update the commit link accordingly.

> Iacuzzo, G. G. *Fractional Poro-Viscoelasticity* [Computer software]. GitHub. [Source at commit `a43f829`](https://github.com/GiovanniIacuzzo/Fractional-Poro-Viscoelastic/tree/a43f829c9724e27714ebce613c194be48b9c5022).

For anatomical studies, also follow the [BraTS citation instructions](https://www.med.upenn.edu/cbica/brats2020/data.html).

## License

Copyright © 2026 Giovanni Giuseppe Iacuzzo. The software is distributed under the [MIT License](LICENSE). Include the copyright and permission notices in copies or substantial portions of the software. The software is provided without warranty. BraTS data are subject to their own terms.

# LiFlow

[Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials](https://doi.org/10.1038/s42256-025-01125-4)

This directory contains a PaddlePaddle implementation of LiFlow, ported from the official [learningmatter-mit/liflow](https://github.com/learningmatter-mit/liflow) repository (reference commit `e6fc475`). The model definition, data pipeline, training, and inference interfaces follow the reference implementation so that the officially trained checkpoints can be loaded directly.

## Abstract

Molecular dynamics simulations of atomic transport, such as Li-ion diffusion in solid electrolytes, require many short stochastic steps and are therefore computationally expensive. LiFlow represents the temporal evolution of a structure as a continuous probability flow between time-delayed frame pairs and learns the corresponding velocity field with flow matching. A single integration of the learned field advances a structure by a fixed time delay, replacing step-by-step stochastic sampling.

The implementation provides two models that share a DualPaiNN backbone but differ in their conditioning:

- **Propagator.** Conditions on the start frame of a time-delayed pair together with a sampled adaptive Maxwell-Boltzmann prior, and learns the velocity field that transports the structure to the end frame of the pair.
- **Corrector.** Trained on individual frames. Each frame is perturbed with a uniform-scale Gaussian noise to form the input, and the clean frame is used as the target. This input perturbation is a distinct quantity from the Maxwell-Boltzmann prior that initialises the flow-matching integration.

Trajectory sampling is carried out by `IntegratorPredictor`, which requires only the initial structure, lattice, temperature, element table, and a random seed. It integrates the propagator velocity field with an Euler or Heun scheme and optionally applies the corrector every `corrector_every` steps.

## Datasets

LiFlow is trained on time-delayed frame pairs extracted from long molecular dynamics trajectories. The universal model is trained on trajectories derived from the Materials Project, and the LGPS variant is trained on ab initio molecular dynamics trajectories of Li10GeP2S12 at 650-1400 K. The data are organised as one trajectory-index CSV per split together with per-temperature position archives, atomic numbers, lattice matrices, and a global element lookup table. Splits are assigned at the trajectory level, so frames from the same trajectory never appear in different splits, and the validation frame selection is deterministic and seeded.

The official datasets and splits are distributed with the reference LiFlow release; see the upstream repository for the dataset link and license. To use them, place the extracted files under `data/liflow` with the following layout:

```
data/liflow/
├── train.csv, val.csv, test.csv   # columns: name, temp, t_start, t_end, prior_Li, prior_frame, comp
├── positions_{T}K.npz             # dict: name -> float32 [n_frames, n_atoms, 3], one file per temperature T
├── atomic_numbers.npy             # pickled dict: name -> integer array
├── lattice.npy                    # pickled dict: name -> 3x3 float array
└── element_index.npy              # integer table mapping atomic number -> embedding index
```

A split reads one `positions_{T}K.npz` file for each temperature listed in its `temp` column. The dataset root defaults to `data/liflow`; to use a different directory, override it on the command line, for example `Dataset.train.dataset.__init_params__.path=/path/to/liflow`.

A small fixture is bundled with this repository for loader and smoke-test verification:

| Dataset | Source | Train rows | Val rows | Test rows |
| --- | --- | --- | --- | --- |
| `dataset_mini` (800 K) | this repository | 3 | 2 | 1 |

The fixture contains six short trajectories of 120 frames each and is intended only for verifying data loading and a minimal training run; it does not represent the full training scale.

## Models

Given atomic coordinates and lattice vectors, DualPaiNN constructs an atom graph within a cutoff radius of `r_max = 5.0 Å`. Interatomic distances are expanded with 20 radial basis functions, node features are updated through three message-passing layers, and element embeddings are drawn from a vocabulary of 77 elements. The reference temperature is 1000 K.

Training follows the flow-matching objective. For a time-delayed frame pair `(x_start, x_end)` and a sampled prior, the interpolation path is constructed as

```
x0 = x_start + prior
xt = (1 - t) * x0 + t * x_end,   t ~ U(0, 1)
v  = x_end - x0
L  = mean_i sum_a (v_pred - v)_ia^2
```

The model can predict either the velocity field (`prediction_mode: velocity`) or the end frame (`prediction_mode: data`). All model parameters are registered directly on `LiFlow`, so the state dict matches the released `best.pdparams`.

At inference time, sampling starts from the initial structure plus a prior sample, integrates the propagator field from `t = 0` to `t = 1` with Euler or Heun steps, recentres the centre of mass, and optionally applies the corrector.

## Results

The following results quantify cross-framework consistency between this PaddlePaddle implementation and the official PyTorch implementation, using identical initial weights, real inputs, neighbour graphs, pre-generated priors, flow times, batch order, and optimizer settings.

### Numerical alignment

| Check | Setting | Result |
| --- | --- | --- |
| Weight alignment | Official `P_universal.ckpt` converted to `best.pdparams` | 45/45 state-dict keys match element-wise |
| Single forward pass | 200 atoms, 5130 edges, shared input and prior | Output max abs. difference `2.2e-6` (reference scale 3.23); loss abs. difference `9.5e-7` |
| Gradients | Same batch, 40 parameter tensors | Max abs. difference `1.9e-6`, max relative difference `7.2e-7` |
| Two training epochs | 6 LGPS 1400 K frame pairs, batch size 1, 6 batches per epoch, Adam `lr=1e-3`, identical initial weights and sample order | Loss agreement at the `1e-6` level across both epochs; maximum per-step loss abs. difference `6.0e-6` |

Per-epoch mean loss over the two full epochs, using the same pre-generated prior and flow time for each sample:

| Epoch | PaddlePaddle | PyTorch | Absolute difference |
| --- | --- | --- | --- |
| 1 | 1.4610952 | 1.4610943 | `8.9e-7` |
| 2 | 0.3805446 | 0.3805440 | `5.2e-7` |

Both frameworks complete two full epochs and 12 optimizer steps from identical starting weights. The maximum per-step loss difference is `6.0e-6`, and no step exceeds a `1e-4` relative difference.

### Sampling metrics

This check runs the universal propagator only, without the corrector, on a single LGPS 1400 K trajectory. Starting from frame 0 of `positions_1400K.npz`, it performs 25 trajectory advances of 10 Euler flow steps each (seed 42); both implementations consume the same pre-generated priors, so the differences reflect the implementation rather than sampling randomness. This is a single-trajectory alignment, and not a reproduction of the paper or of the LGPS-specific evaluation script, which defaults to 1000 steps with the LGPS propagator and corrector.

| Metric | PaddlePaddle | PyTorch | Relative difference |
| --- | --- | --- | --- |
| MSD, Li | 188.834495 | 188.834746 | `1.3e-6` |
| MSD, non-Li | 187.784673 | 187.784477 | `1.0e-6` |
| RDF mean absolute error | 0.12926738 | 0.12926741 | `2.0e-7` |

MSD is the final-frame squared displacement relative to the initial frame, summed over the three axes and averaged over the atom group, in Å²; coordinates are centre-of-mass recentred and not unwrapped, following the upstream definition. The non-Li group contains every atom with an atomic number other than 3. RDF MAE compares each predicted trajectory (frames 6-26) with the same AIMD reference (`positions_1400K.npz[500::100]`) using a 5.0 Å cutoff and 50 bins; the relative-difference column compares the two frameworks' MAE values. These are single-trajectory consistency checks and are not a full statistical reproduction of the paper.

### Compiler performance

Steady-state latency of the eager and CINN backends on identical weights, inputs, and precision (PaddlePaddle 3.1.0, single GPU with CUDA, float32, warmed up and synchronised). Inference timing covers `model.predict` under `no_grad`; training timing covers one forward pass, one backward pass, and one optimizer step. Each value is the median of 20 inference runs and 10 training runs; first-call compilation overhead is excluded.

| Workload | Backend | Inference (ms) | Training (ms) | Inference gain | Training gain |
| --- | --- | --- | --- | --- | --- |
| 200 atoms, 5130 edges | eager | 7.99 | 19.90 | - | - |
| 200 atoms, 5130 edges | CINN | 7.90 | 15.84 | +1.1% | +25.7% |
| 800 atoms, 20520 edges | eager | 13.30 | 19.85 | - | - |
| 800 atoms, 20520 edges | CINN | 8.29 | 11.73 | +60.4% | +69.2% |

The gain is computed as `eager / CINN - 1`. The CINN output and gradient match eager to `5.1e-6` and `2.4e-6` (200 atoms) and `6.8e-6` and `9.5e-7` (800 atoms). The gain depends on workload size: the 200-atom single cell stays below the 30% merge threshold, while the 800-atom supercell exceeds both the 30% merge threshold and the 60% project-completion threshold. These are single-workload measurements and are not extrapolated to a global acceptance result. The three configurations default to the eager backend because the atom and edge counts vary across batches during training; fixed-shape inference workloads can switch to CINN.

## Get Started

### Environment

- Python 3.10
- PaddlePaddle 3.1.0 with CUDA support

### Pretrained weights

The universal propagator checkpoint is released as a model package:

```bash
wget https://paddle-org.bj.bcebos.com/paddlematerials/checkpoints/molecular_dynamics_integrator/liflow/liflow_universal.zip
```

The package contains the propagator configuration and `best.pdparams`, and is loaded through the standard model-package mechanism. The corrector is trained with the provided configuration and is not included in the released package.

### Training

```bash
# Propagator
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml

# Corrector
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_corrector.yaml
```

### Smoke test on the bundled fixture

The following commands use the official training entrypoint with the bundled `dataset_mini` and run from the repository root without external data. They override the train, validation, and test roots and the worker count so that no download is required.

```bash
# Two training iterations (also runs one validation pass)
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml Trainer.max_epochs=1 Trainer.max_iter=2 Trainer.output_dir=output/liflow_smoke Dataset.train.dataset.__init_params__.path=test/fixtures/liflow/dataset_mini Dataset.val.dataset.__init_params__.path=test/fixtures/liflow/dataset_mini Dataset.train.loader.num_workers=0 Dataset.val.loader.num_workers=0

# Validation with a checkpoint
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml Global.do_train=False Global.do_eval=True Global.do_test=False Trainer.pretrained_model_path=/path/to/best.pdparams Trainer.output_dir=output/liflow_eval Dataset.val.dataset.__init_params__.path=test/fixtures/liflow/dataset_mini Dataset.val.loader.num_workers=0

# Testing with a checkpoint
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml Global.do_train=False Global.do_eval=False Global.do_test=True Trainer.pretrained_model_path=/path/to/best.pdparams Trainer.output_dir=output/liflow_test Dataset.test.dataset.__init_params__.path=test/fixtures/liflow/dataset_mini Dataset.test.loader.num_workers=0
```

### Validation

```bash
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml Global.do_eval=True Global.do_train=False Global.do_test=False Trainer.pretrained_model_path='your checkpoint path (*.pdparams)'
```

### Testing

```bash
python molecular_dynamics_integrator/train.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_propagator.yaml Global.do_test=True Global.do_train=False Global.do_eval=False Trainer.pretrained_model_path='your checkpoint path (*.pdparams)'
```

### Prediction

```bash
python molecular_dynamics_integrator/predict.py -c molecular_dynamics_integrator/liflow/configs/liflow_universal_inference.yaml -i molecular_dynamics_integrator/liflow/example_data/initial_structure.npz -o output
```

The input is a `.npz` file containing `positions`, `atomic_numbers`, `lattice`, and `element_index`. Optional arguments are `--temperature`, `--steps`, `--flow_steps`, `--solver` (`euler` or `heun`), and `--seed`. Prediction writes `trajectory.npy` (initial frame plus the requested number of steps), `trajectory.xyz`, and `run_metadata.json`.

The MSD and RDF metrics are computed by `molecular_dynamics_integrator/liflow/run_universal_evaluation.py`, which compares a predicted trajectory with a reference trajectory.

## License

The original implementation is released under the MIT License (Copyright (c) 2024 Learning Matter @ MIT). The MIT copyright and license notice is retained in the header of each ported source file, including `ppmat/models/liflow/`, `ppmat/datasets/liflow_dataset.py`, `ppmat/datasets/liflow_noised_frame_dataset.py`, `ppmat/metrics/liflow_metric.py`, `molecular_dynamics_integrator/train.py`, `molecular_dynamics_integrator/predict.py`, `molecular_dynamics_integrator/evaluate.py`, and `molecular_dynamics_integrator/liflow/run_universal_evaluation.py`.

## Citation

```bibtex
@article{nam2025flow,
  title={Flow Matching for Accelerated Simulation of Atomic Transport in Crystalline Materials},
  author={Juno Nam and Sulin Liu and Gavin Winter and KyuJung Jun and Soojung Yang and Rafael Gómez-Bombarelli},
  journal={Nature Machine Intelligence},
  year={2025},
  doi={10.1038/s42256-025-01125-4},
}
```

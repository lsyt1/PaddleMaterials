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

LiFlow is trained on time-delayed frame pairs extracted from long molecular dynamics trajectories. The universal model is trained on trajectories derived from the Materials Project, and the LGPS variant is trained on ab initio molecular dynamics trajectories of Li10GeS2P12 at 650-1400 K. The data are organised as one trajectory-index CSV per split together with per-temperature position archives, atomic numbers, lattice matrices, and a global element lookup table. Splits are assigned at the trajectory level, so frames from the same trajectory never appear in different splits, and the validation frame selection is deterministic and seeded.

The official datasets, splits, and protocol are distributed with the reference LiFlow release (Zenodo record `10.5281/zenodo.14889658`). A small fixture is bundled with this repository for loader and smoke-test verification:

| Dataset | Source | Train | Val | Test |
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

Sampled with the official evaluation protocol (25 physical steps, 10 flow steps, Euler solver, seed 42) on an LGPS 1400 K trajectory. Both implementations consume the same pre-generated priors, so the differences reflect the implementation rather than sampling randomness.

| Metric | PaddlePaddle | PyTorch | Relative difference |
| --- | --- | --- | --- |
| MSD, Li | 188.834495 | 188.834746 | `1.3e-6` |
| MSD, non-Li | 187.784673 | 187.784477 | `1.0e-6` |
| RDF mean absolute error | 0.12926738 | 0.12926741 | `2.0e-7` |

These are single-trajectory consistency checks and are not a full statistical reproduction of the paper.

### Compiler performance

Steady-state latency of the eager and CINN backends on identical weights, inputs, and precision (PaddlePaddle 3.1.0, single GPU, warmed up and synchronised). Each timing is the median over 20 inference runs and 10 training runs; first-call compilation overhead is measured separately.

| Workload | Inference speed-up | Training speed-up | Output / gradient max abs. difference |
| --- | --- | --- | --- |
| 200 atoms, 5130 edges | 1.01x | 1.26x | `5.1e-6` / `2.4e-6` |
| 800 atoms, 20520 edges | 1.60x | 1.69x | `6.8e-6` / `9.5e-7` |

The speed-up depends strongly on the workload size. For the 200-atom single cell the inference and training speed-ups are 1.01x and 1.26x, below the 30% merge threshold. For the 800-atom supercell the inference and training speed-ups are 1.60x (60.4%) and 1.69x (69.2%); both exceed the 30% merge threshold, and both are above the 60% project-completion threshold. The three configurations default to the eager backend because the atom and edge counts vary across batches during training; fixed-shape inference workloads can switch to CINN.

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

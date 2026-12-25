<div align="center">

<img src="Figure/icon.png" width="120" alt="PDE-Codesign logo">

# PDE-Codesign

### A Unified Framework for Joint Design-Control Optimization in PDE-Governed Systems

**Yuze Hao · Linchao Zhu · Yi Yang · Gang Bao**<br>
Zhejiang University

[![arXiv](https://img.shields.io/badge/arXiv-2612.34102-b31b1b.svg)](https://arxiv.org/pdf/2612.34102v1)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C.svg)](requirements.txt)

</div>

**Physical design and feedback control are tightly coupled in systems governed by partial differential equations.** The design shapes how the system responds to control, and the choice of controller can change which design performs best.

**PDE-Codesign** brings these two decisions into a unified policy gradient framework. It jointly trains a design policy that selects a fixed configuration for each episode and a feedback controller that responds to the evolving physical state at every step.

![Sequential optimization and joint design-control optimization](Figure/teaser.png)

## Results

[Table 1 of the paper](https://arxiv.org/pdf/2612.34102v1#page=5) reports the following returns with the trained controller (mean ± standard deviation).

| Task | Controlled return ↑ |
|---|---:|
| 1D Reaction–Diffusion | −304.38 ± 0.63 |
| 1D Transport | −141.98 ± 0.40 |
| 2D Airfoil–Jet Control | 2.06 ± 0.54 |
| 3D Reaction–Diffusion Source Control | −2.83 ± 0.03 |

## Installation

Run these commands from the repository root. The PDE solvers generate trajectories during training, so no external dataset is required.

```bash
conda create -n pde-codesign python=3.10 -y
conda activate pde-codesign
python -m pip install -r requirements.txt
```

## Training

![PDE-Codesign training pipeline](Figure/pipeline.png)

Choose one task. Training runs on CPU by default. Add `--device cuda` to train the networks on a GPU.

```bash
python -m script.train reaction_diffusion --out outputs/rd
python -m script.train transport --out outputs/transport
python -m script.train reaction_diffusion_3d --out outputs/rd3d
```

Each run saves `latest.pt`, epoch metrics in `metrics.jsonl`, and step rewards in `rewards/`. To resume training, repeat the command with `--resume`.

## Checkpoint inference

Load a checkpoint to sample one design and run its deterministic controller on CPU. Change `--seed` to sample another design.

```bash
python -m script.infer --checkpoint outputs/transport/latest.pt --seed 42
```

The command prints a JSON record with the task, design, actions, episode return, and truncation flag.

## Airfoil VQ-VAE (optional)

Place AFBench contours in `data/Shape_data`. Each headerless `.dat` file should contain 257 ordered rows of x and y coordinates. Replace `000001.dat` with the contour you want to reconstruct.

```bash
python -m script.airfoil prepare --data data/Shape_data --out outputs/airfoils.npz
python -m script.train_vqvae --data outputs/airfoils.npz --out outputs/vqvae
python -m script.airfoil reconstruct --input data/Shape_data/000001.dat \
  --checkpoint outputs/vqvae/best.pt --out outputs/reconstruction
```

## Citation

```bibtex
@article{hao2026pde,
  title={PDE-Codesign: A Unified Framework for Joint Design-Control Optimization in PDE-Governed Systems},
  author={Hao, Yuze and Zhu, Linchao and Yang, Yi and Bao, Gang},
  journal={arXiv preprint arXiv:2612.34102},
  year={2026}
}
```

## License

Original PDE-Codesign code is licensed under the [MIT License](LICENSE). PDE Control Gym material and its adaptations remain under [CC BY-NC-SA 4.0](THIRD_PARTY_NOTICES.md#pde-control-gym).

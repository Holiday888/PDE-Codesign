# Third-party notices

## PDE Control Gym

Luke Bhan, Yuexin Bian, Miroslav Krstic and Yuanyuan Shi, [PDE Control Gym: A Benchmark for Data-Driven Boundary Control of Partial Differential Equations](https://arxiv.org/abs/2405.11401), 2024.

The [upstream repository](https://github.com/lukebhan/PDEControlGym#licensing) identifies its work as licensed under [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) for full terms, including attribution, the noncommercial restriction, share-alike conditions and the disclaimer of warranties.

The experiments were developed using a locally modified PDEControlGym tree. The field implementation in `env/` consolidates the solvers into a common Gymnasium interface, adds a fixed design per episode, custom targets and reward terms, implements the 3D source task and enforces a finite action horizon. This code runs without installing PDEControlGym. No upstream endorsement is implied.

## Airfoil data

The airfoil tokenizer was developed for the AFBench dataset (Liu et al., 2024). The data preparation code reads a local copy supplied by the user. No AFBench coordinates, derived token arrays or model checkpoints are distributed here. See the dataset provider's terms for permitted uses.

## License scope

The [MIT License](LICENSE) covers original PDE-Codesign code. It excludes third-party material and adaptations of PDE Control Gym in `env/`, which remain subject to the upstream terms described above.

NumPy, Gymnasium and PyTorch are installed separately and retain their respective licenses.

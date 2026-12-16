# Snow MPM with a learned implicit-solve warm start

A CUDA material point method (MPM) snow simulator, and tooling to learn a
warm start for its implicit grid solve.

- `src/`: the simulator (CUDA). Stomakhin-style snow plasticity, FLIP/APIC
  transfers, an implicit backward-Euler grid solve (matrix-free conjugate
  residuals, an elastic pass then yield-aware passes; the default is 8x the
  explicit time step), multi-body contact, static and moving obstacles, and
  GPU dataset collection (`dataset=`; per-body cropped training pairs).
- `tools/`: dataset generator (`gen_dataset.py`), reader (`mpmds.py`),
  validator, statistics, and the format description (`dataset_format.md`).
- `surrogate/`: PyTorch training and evaluation. 3D U-Net, supervised
  training (`train.py`, `train_op.py`), solver-in-the-loop training
  (`train_sil.py`), a differentiable PyTorch replica of the implicit
  operator and the full three-pass solve (`operator_torch.py`), and
  evaluation scripts.
- `tuning/`: renderer (`render.cu`), run scripts and scene files used while
  tuning the snow.
- `runs/`: training configurations, logs and evaluation results (no
  checkpoints).
- `reports/`, `research_notes/`: literature research.

Build: `cmake -B build && cmake --build build -j` (needs CUDA and zlib).
Datasets, caches, checkpoints and renders are not in the repository.

# PSO Benchmark Visualization (Rosenbrock / Rastrigin / Ackley)

Particle Swarm Optimization(PSO)을 2D 대표 목적함수 3개에 적용하고,
입자 이동(GIF)과 수렴 곡선(Convergence curve)을 비교하는 프로젝트입니다.

- Rosenbrock (global min at (1,1))
- Rastrigin (global min at (0,0))
- Ackley (global min at (0,0))

## Folder Structure

pso-project/
├─ src/ # core modules (config/functions/pso/viz)
├─ scripts/ # runnable scripts
├─ data/ # saved histories (.npy)
├─ outputs/ # generated gifs & plots
├─ requirements.txt
└─ README.md


## Requirements

- Python 3.x
- numpy, matplotlib, pillow

Install:

```bash
pip install -r requirements.txt
Run (Generate all outputs)
프로젝트 루트에서 실행:

python -m scripts.run_all
This will generate:

data/
best_hist_rosenbrock.npy

best_hist_rastrigin.npy

best_hist_ackley.npy

outputs/
pso_rosenbrock.gif

pso_rastrigin.gif

pso_ackley.gif

convergence_compare.png

convergence_compare_log.png

Results
Particle Movement (GIF)
Rosenbrock

Rastrigin

Ackley

Convergence Curves
Linear scale

Log scale

Notes / Interpretation
Ackley: 중앙에 강한 basin → swarm이 빠르게 중심으로 수렴하는 경향

Rosenbrock: 좁고 휘어진 valley → 직선 기반 업데이트 특성상 경로가 곡선으로 형성

Rastrigin: local minima가 매우 많음 → pbest/gbest “기억” 때문에 trapping이 발생해 상대적으로 느릴 수 있음

References
Kennedy, J. and Eberhart, R. (1995). Particle Swarm Optimization.

Standard benchmark optimization functions (Rosenbrock, Rastrigin, Ackley)
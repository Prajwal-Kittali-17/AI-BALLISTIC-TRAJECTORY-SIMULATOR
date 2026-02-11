# AI Ballistic Trajectory Simulator

A research-grade, modular Python project that simulates 2D projectile motion using **physics** (gravity + wind + quadratic drag) and improves realism via an **ML residual correction model** trained on synthetic data.

## Explain it like I’m 10 (super simple)

Imagine you throw a ball.

- The **red line (Physics)** is the computer doing the “school math” version: gravity pulls down, wind pushes sideways, and air slows it.
- The **blue line (ML-corrected)** is like the computer saying: “In the real world, my math is _close_, but not perfect. I learned a small fix from examples, so I nudge the red path to be more realistic.”

So the app shows **two guesses** of where the ball goes, and where it lands.

## Glossary (tiny dictionary)

- **Trajectory**: the path the ball makes in the air.
- **Velocity**: how fast you throw.
- **Angle**: how upward you throw.
- **Wind**: air moving left/right.
- **Drag / air resistance**: air “rubbing” that slows the ball.
- **ML (machine learning)**: a pattern-finder that learns a correction from data.

## Project overview

This project contains:

- A deterministic physics simulator for projectile trajectories with drag + wind.
- A synthetic data generator that creates paired **nominal vs “true”** trajectories.
- A Scikit-learn regression model that learns **trajectory residuals** $(\Delta x(t), \Delta y(t))$.
- A Streamlit dashboard to visualize trajectories in real time and compare:
  - **Physics (nominal)** vs **ML-corrected**
  - Flight metrics (apex, impact speed, energy loss)
  - Optional angle sweep sensitivity plot and speed-vs-time diagnostics

## How ML is used

The simulator produces a nominal trajectory $\big(x_{nom}(t), y_{nom}(t)\big)$.

Real-world behavior deviates due to unmodeled effects (parameter drift, turbulence, measurement noise). We model that gap by training ML to predict residuals:

- Inputs: `v0_mps`, `angle_deg`, `wind_mps`, `drag_coeff_nominal`, `t_s`
- Targets: `dx_m = x_true - x_nominal`, `dy_m = y_true - y_nominal`

At inference time, we:

1. Simulate nominal physics.
2. Predict residuals at each simulated time step.
3. Add them to produce an ML-corrected trajectory.

This keeps the ML component simple (Scikit-learn) but extensible to more advanced models later.

## Folder structure

```
/data
  raw_simulated_data.csv
  processed_data.csv

/model
  generate_data.py
  train_model.py
  trajectory_model.pkl

/physics
  equations.py
  environment.py

/ui
  dashboard.py

app.py
requirements.txt
README.md
```

## How to run locally

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Generate synthetic datasets

```bash
python model/generate_data.py --n 800 --dt 0.05 --tmax 12
```

This writes:

- `data/raw_simulated_data.csv`
- `data/processed_data.csv`

### 3) Train and save the ML model

```bash
python model/train_model.py
```

This writes:

- `model/trajectory_model.pkl`

### 4) Run the Streamlit app

```bash
python -m streamlit run app.py
```

If the model file is missing, the UI still runs in physics-only mode.

## Using the app (no math)

- **Velocity + Angle** = how you throw.
- **Wind** pushes the ball left/right.
- **Air resistance (Cd)** makes it slow down more.
- **Red line** is the physics simulator.
- **Blue line** is physics + ML “small learned fix”.

Tip: start with wind = 0 and Cd ≈ 0.05–0.08, then change one slider at a time.

## What to try (quick demo)

- Set **Wind** to +15 m/s and see the landing point move.
- Increase **Air resistance (Cd)** and see the range reduce.
- Turn on **Angle sweep** to see which angle gives the best range.

## Screenshots

Add screenshots here after running the UI:

- `docs/screenshot_dashboard.png`
- `docs/screenshot_comparison.png`

(These are placeholders; create the images and update this section.)

## Future improvements

- Extend to 3D trajectories (crosswind + yaw).
- Calibrate parameters from real measurements (Bayesian/optimization).
- Support varying wind fields (gusts) and altitude-dependent air density.
- Add uncertainty bounds (quantile regression or ensembles).
- Replace residual model with sequence models for richer dynamics.

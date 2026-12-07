# Adaptive Multirate Compression with Reinforcement Learning

A Q-learning agent that learns which **wavelet compression settings** to use for each type of sensor signal, trading compression ratio against reconstruction error. A React dashboard streams the agent's decisions live.

**Live:** [multirate-project.onrender.com](https://multirate-project.onrender.com/)

## The problem

Wearables and IoT nodes send signals with very different structure: a spiky ECG, a periodic accelerometer trace, a slowly drifting temperature. A single fixed compression setting is wasteful for some signals and lossy for others. This project lets an agent learn a policy per signal type.

## Approach

| Part | Design |
|---|---|
| **State** | Signal type: ECG, accelerometer or temperature |
| **Actions** | 24 settings: wavelet ∈ {haar, db4, sym4, coif2} × decomposition level ∈ {2, 3, 4} × threshold ∈ {soft, hard} |
| **Reward** | `0.6 · compression_ratio − 0.35 · 100·MSE − 0.05 · latency` |
| **Agent** | Tabular Q-learning with ε-greedy exploration (ε decays from 1.0 to 0.05) |
| **Compression** | PyWavelets: decompose, zero small coefficients, reconstruct |

**Data:** real ECG from the PhysioNet MIT-BIH Arrhythmia Database (record 100, downloaded with `wfdb`), plus simulated accelerometer and temperature signals.

## Results

Compared against three fixed wavelet baselines (`backend/baseline_results.json`):

| Signal | Best fixed baseline (CR / MSE) | RL agent (CR / MSE) | Agent's choice |
|---|---|---|---|
| ECG | sym4-L4: 10.72 / 2.07e-4 | **12.84** / 2.92e-4 | haar-L4-soft |
| Accelerometer | sym4-L4: 2.49 / 1.44e-4 | 2.29 / **4.8e-5** | db4-L3-hard |
| Temperature | sym4-L4: 2.72 / 3.96e-4 | 2.34 / **1.29e-4** | sym4-L3-hard |

On ECG, the agent finds a more aggressive setting with higher compression. On the smoother signals, it trades a little compression for roughly **3× lower reconstruction error**. That is the balance its reward function asks for.

## Dashboard

The React + Recharts frontend polls the Flask API about every 0.8 s and shows:

- the original and reconstructed signal
- compression ratio and error over time
- the exploration rate (ε gauge)
- a log of the agent's actions

The layout is responsive on mobile.

## Tech stack

Python · NumPy · PyWavelets · wfdb · Flask · Gunicorn · React · Vite · Recharts · Docker · Render

## Run locally

**With Docker**

```bash
docker build -t multirate .
docker run -p 5000:5000 multirate
```

**Without Docker**

```bash
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
gunicorn --chdir backend --bind 0.0.0.0:5000 app:app
```

Open http://localhost:5000.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/step/<signal>` | Run one compress → reward → learn step |
| GET | `/api/stats` | Agent statistics for the reward curve |
| POST | `/api/reset` | Reset the agent |
| GET | `/api/signals` | List the available signal types |

## Project structure

```
backend/
  agent.py                 Q-learning agent
  compress.py              Action space, wavelet compression, reward
  data.py                  PhysioNet ECG loader and signal generators
  baseline_comparison.py   Fixed-setting baselines
  app.py                   Flask API that also serves the built frontend
frontend/                  React dashboard
Dockerfile                 Multi-stage build: Node builds the UI, Python serves it
```

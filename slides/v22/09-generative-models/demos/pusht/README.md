# PushT lab: diffusion policy and flow policy (CS 549, Lecture 9)

`pusht_lab_9.html` opens in any current browser and replays 28 recorded runs; nothing to install.
On the course site it is at
https://oz-oguz.github.io/cs549-materials/slides/v22/09-generative-models/demos/pusht/pusht_lab_9.html?pusht.mode=replay

## Live mode (optional)

Live mode runs the physics and the two policies on your own computer. You can then choose other
settings than the recorded ones and drag the T-block with the mouse while the robot works.

1. Install [uv](https://docs.astral.sh/uv/).
2. Download this folder (the whole repository is the simplest way) and open a terminal in it.
3. Run `uv run python serve.py --check` once. It verifies the two model files and prints "check PASSED".
4. Run `uv run python serve.py` and open http://127.0.0.1:8549/ . The badge at the top right says LIVE.
   Ctrl-C stops the service.

The page on the course site and a copy opened from a web server always replay recordings. Live mode
needs the address above (or the file opened from disk while the service runs).

## What is here

| File | Role |
|---|---|
| `pusht_lab_9.html` | the page, with the recorded runs inside it |
| `serve.py` | the local service: physics and policy inference, on the loopback address only |
| `pusht_engine_9.py`, `pusht_policy_9.py` | the PushT scene and the two samplers (DDIM, Euler) |
| `models/` | the two policies as ONNX files (4,131,202 parameters each) and their manifest |
| `results/` | the measured tables and the example starts that the page shows |

Both policies were trained on 176 of the 206 human demonstrations of Chi et al., *Diffusion Policy*
(2023); 30 episodes were held out. Numbers on the page come from the files in `results/`.

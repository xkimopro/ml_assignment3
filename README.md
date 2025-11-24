RLHF for Hopper (Assignment 3)
================================

Short description
-----------------
This repository contains an end-to-end RLHF (Reinforcement Learning from Human Feedback) pipeline applied to MuJoCo's Hopper-v4. The goal is simple: "Walk forward quickly without falling." We collect short trajectory clips, gather pairwise human preferences via a Streamlit UI, train a small supervised reward model, and fine-tune a PPO policy on the learned reward.

Quick start
-----------
Make sure your environment has the dependencies from `requirements.txt` and MuJoCo configured.

Recommended commands (run from project root):

```bash
# Train a baseline PPO on the true environment and log metrics
python rlhf_hopper.py train_baseline

# Generate clips from current policy (iteration 0 or later)
python rlhf_hopper.py run --exp-id exp1  # advances the pipeline and can generate clips

# Launch annotation UI (Streamlit)
python rlhf_hopper.py annotate --exp-id exp1

# Train reward model manually (from scratch)
python rlhf_hopper.py --exp-id exp1 train_reward

# Evaluate current iteration policy
python rlhf_hopper.py evaluate --exp-id exp1 --n-eval 10
```

Where files are saved
--------------------
- models/
  - `reward_model.pt`             : latest learned reward model
  - `reward_model_iter_{i}.pt`    : per-iteration reward checkpoints
  - `ppo_hopper_iter_{i}.zip`     : policy checkpoints
  - `ppo_hopper_baseline.zip`     : baseline policy (trained on true reward)
- data/
  - `clips_metadata.json`         : metadata for saved clips
  - `preferences.csv`             : pairwise labels (clip1, clip2, label, annotator, iteration)
  - `eval_iter_{i}.csv`           : evaluation per-episode metrics
  - `baseline_training_log.csv`    : baseline training metrics over time
- clips/ and videos/                : mp4 clips and npz replay data
- experiments/                      : `experiment_{id}.json` (experiment state and history)

Notes
-----
- Clip length is configured with `CLIP_LENGTH` (default 90 frames ≈ 3s at 30 FPS).
- Reward training uses a Bradley–Terry loss implemented with `BCEWithLogitsLoss` for stability.
- Policy training uses PPO with VecNormalize for observation/reward normalization.
- For annotation, Streamlit UI is provided; it assigns disjoint clip pools to annotators and appends labels to `data/preferences.csv`.

If something goes wrong
----------------------
- Check `data/baseline_training_log.csv` and `data/eval_iter_{i}.csv` for metrics.
- The reward model can sometimes become corrupted by NaNs; the code includes NaN checks and will refuse to save corrupted models.
- If you want to restart reward learning from scratch, run the `train_reward` mode with `from_scratch=True` (or use the CLI mode `train_reward`).

Contact / Authors
-----------------
This project was built for CS395T Assignment 3. For questions, open an issue or contact the authors in your group.

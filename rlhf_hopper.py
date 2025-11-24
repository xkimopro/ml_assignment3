import os
import sys
import argparse
import json
import csv
import random
import time
import glob
import subprocess
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import matplotlib.pyplot as plt
import imageio
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch.utils.data import Dataset, DataLoader

import datetime

# Set MuJoCo to use EGL for headless rendering
os.environ["MUJOCO_GL"] = "egl"

# Try importing streamlit, but don't fail immediately if running in non-UI mode
try:
    import streamlit as st
except ImportError:
    st = None

# ==========================================
# 1. Configuration & Constants
# ==========================================

ENV_ID = "Hopper-v4"
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Natural-language objective used throughout the pipeline
OBJECTIVE = "Walk forward quickly without falling."
# Human-evaluable metric (for later evaluation reporting)
EVAL_METRIC = "Forward velocity, upright posture, no falling."

# Paths
MODELS_DIR = "models"
CLIPS_DIR = "clips"
VIDEOS_DIR = "videos"
DATA_DIR = "data"
PLOTS_DIR = "plots"
EXPERIMENTS_DIR = "experiments"

BASELINE_MODEL_PATH = os.path.join(MODELS_DIR, "ppo_hopper_baseline")
LEARNED_MODEL_PATH = os.path.join(MODELS_DIR, "ppo_hopper_learned")
REWARD_MODEL_PATH = os.path.join(MODELS_DIR, "reward_model.pt")
CLIPS_METADATA_PATH = os.path.join(DATA_DIR, "clips_metadata.json")
PREFERENCES_PATH = os.path.join(DATA_DIR, "preferences.csv")

# Hyperparameters
CLIP_LENGTH = 90  # 3 seconds at 30 fps
CLIP_STRIDE = 16
BASELINE_TIMESTEPS = 100000
LEARNED_TIMESTEPS = 100000
N_CLIPS_TO_GENERATE = 200  # Number of clips to generate for annotation
REWARD_EPOCHS = 10
REWARD_LR = 1e-3
BATCH_SIZE = 64

# Ensure directories exist
for d in [MODELS_DIR, CLIPS_DIR, VIDEOS_DIR, DATA_DIR, PLOTS_DIR, EXPERIMENTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ==========================================
# 1.5 Experiment State Management
# ==========================================

def get_experiment_state_path(exp_id):
    return os.path.join(EXPERIMENTS_DIR, f"experiment_{exp_id}.json")

def load_experiment_state(exp_id):
    path = get_experiment_state_path(exp_id)
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    else:
        # Initialize new state
        return {
            "experiment_id": exp_id,
            "current_iteration": 0,
            "stage": "start", # start, policy_trained, evaluated, clips_generated, reward_trained
            "history": [],
            "created_at": str(datetime.datetime.now())
        }

def save_experiment_state(state):
    path = get_experiment_state_path(state["experiment_id"])
    state["updated_at"] = str(datetime.datetime.now())
    with open(path, "w") as f:
        json.dump(state, f, indent=2)

def log_history(state, message):
    entry = {
        "timestamp": str(datetime.datetime.now()),
        "iteration": state["current_iteration"],
        "stage": state["stage"],
        "message": message
    }
    state["history"].append(entry)
    print(f"[Experiment Log] {message}")


# ==========================================
# 2. Video Saving Utilities
# ==========================================

def save_video(frames, path, fps=30):
    """Save a list of RGB frames to an MP4 file."""
    writer = imageio.get_writer(path, fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"Saved video to {path}")

def load_clip_metadata():
    """Load clip metadata from JSON."""
    if not os.path.exists(CLIPS_METADATA_PATH):
        return []
    with open(CLIPS_METADATA_PATH, "r") as f:
        return json.load(f)


# ==========================================
# 3. Iterative RLHF Loop
# ==========================================

def train_policy_iterative(iteration):
    """Train the policy for a given iteration.
    
    Iteration 0: Untrained policy (random initialization).
    Iteration > 0: Train with LearnedRewardWrapper.
    """
    print(f"Starting Policy Training for Iteration {iteration}...")
    
    model_path = os.path.join(MODELS_DIR, f"ppo_hopper_iter_{iteration}")
    prev_model_path = os.path.join(MODELS_DIR, f"ppo_hopper_iter_{iteration-1}")
    
    if iteration == 0:
        # Iteration 0: Untrained policy as requested
        print("Iteration 0: Using untrained policy (random initialization)...")
        env = gym.make(ENV_ID, render_mode="rgb_array")
        
        model = PPO("MlpPolicy", env, verbose=1, seed=SEED)
        # Save immediately without training
        model.save(model_path)
        print(f"Initialized (untrained) model saved to {model_path}")
        env.close()
        
    else:
        # RLHF: Train on learned reward
        print(f"Iteration {iteration}: Training on Learned Reward...")
        if not os.path.exists(REWARD_MODEL_PATH):
            print("Reward model not found! Cannot train.")
            return

        # Create dummy env for dims
        dummy_env = gym.make(ENV_ID)
        obs_dim = dummy_env.observation_space.shape[0]
        act_dim = dummy_env.action_space.shape[0]
        dummy_env.close()

        def make_env():
            env = gym.make(ENV_ID)
            env = LearnedRewardWrapper(env, REWARD_MODEL_PATH, obs_dim, act_dim)
            return env
            
        # Wrap in DummyVecEnv and VecNormalize for PPO stability
        env = DummyVecEnv([make_env])
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)
        
        # Load previous model or start fresh? 
        # Usually better to continue training or fine-tune.
        if os.path.exists(prev_model_path + ".zip"):
            print(f"Loading previous model from {prev_model_path}")
            # We need to be careful loading a model trained on raw obs into a normalized env
            # But since Iter 0 is random/untrained, it's fine to start "fresh" with the weights
            # or just re-initialize if it was purely random.
            # However, to preserve continuity, we load it.
            model = PPO.load(prev_model_path, env=env)
        else:
            print("Previous model not found, starting fresh (or from baseline if available).")
            model = PPO("MlpPolicy", env, verbose=1, seed=SEED)
            
        model.learn(total_timesteps=LEARNED_TIMESTEPS)
        
        # Save the VecNormalize statistics so we can use them at evaluation/next iteration
        env.save(os.path.join(MODELS_DIR, f"vecnormalize_iter_{iteration}.pkl"))

    model.save(model_path)
    print(f"Model saved to {model_path}")
    env.close()

def run_pipeline(exp_id):
    """Orchestrate the iterative RLHF loop using experiment state."""
    state = load_experiment_state(exp_id)
    iteration = state["current_iteration"]
    stage = state["stage"]
    
    print(f"\n=== EXPERIMENT: {exp_id} | ITERATION: {iteration} | STAGE: {stage} ===\n")
    
    # State Machine
    if stage == "start":
        # 1. Train Policy
        train_policy_iterative(iteration)
        state["stage"] = "policy_trained"
        log_history(state, f"Policy trained for iteration {iteration}")
        save_experiment_state(state)
        
        # Automatically proceed to next step? Yes.
        run_pipeline(exp_id)
        
    elif stage == "policy_trained":
        # 2. Evaluate Policy
        print(f"Evaluating policy for Iteration {iteration}...")
        res = evaluate_policy(iteration, n_episodes=10)
        if res:
            log_history(state, f"Evaluation complete: {json.dumps(res)}")
        
        state["stage"] = "evaluated"
        save_experiment_state(state)
        run_pipeline(exp_id)

    elif stage == "evaluated":
        # 3. Generate Clips
        generate_clips(iteration)
        state["stage"] = "clips_generated"
        log_history(state, f"Clips generated for iteration {iteration}")
        save_experiment_state(state)
        run_pipeline(exp_id)
        
    elif stage == "clips_generated":
        # 4. Wait for Annotation
        # Check if we have enough new annotations? 
        # For now, we just block and ask the user to run 'annotate'
        print(f"\n>>> ACTION REQUIRED: Please label comparisons using the UI.")
        print(f"    Run: python rlhf_hopper.py --exp-id {exp_id} annotate")
        print(f"    When finished, run this script again to train the reward model.")
        # We do NOT advance state here. The user must run the script again after annotating.
        # But wait, if they run it again, it will hit this block again.
        # We need a way to signal "I am done".
        # Let's check if there are *any* preferences for this iteration?
        # Or just ask the user "Are you done?"
        
        # Better: Check if the user passed a flag --step-reward or similar?
        # Or, we can check if the number of labeled pairs > threshold.
        # But simpler: If the user runs 'run', and we are in this state, we assume they want to proceed?
        # No, that's dangerous if they just want to check status.
        
        # Let's prompt the user if interactive, or require a flag.
        # Since we want "automatic", let's assume if they run the pipeline command, they want to proceed.
        # But we should warn them.
        
        print("Checking for annotations...")
        # Count preferences for this iteration (we need to update save_preference to log iteration)
        # For now, just proceed if the user confirms or if we force it.
        
        confirm = input("Have you completed annotation? (y/n): ")
        if confirm.lower() == 'y':
            state["stage"] = "annotated"
            save_experiment_state(state)
            run_pipeline(exp_id)
        else:
            print("Exiting. Please annotate and run again.")
            return

    elif stage == "annotated":
        # 5. Train Reward Model
        train_reward_model(iteration=iteration)
        state["stage"] = "reward_trained"
        log_history(state, f"Reward model trained for iteration {iteration}")
        save_experiment_state(state)
        run_pipeline(exp_id)
        
    elif stage == "reward_trained":
        # 6. Advance Iteration
        state["current_iteration"] += 1
        state["stage"] = "start"
        log_history(state, f"Advanced to iteration {state['current_iteration']}")
        save_experiment_state(state)
        run_pipeline(exp_id) 
        # we might want to skip training if the model already exists?
        # But usually we want to train based on the previous iteration's reward model.
        # If i == start_iter and start_iter > 0, we assume the user wants to continue 
        # from where they left off.
        
        train_policy_iterative(i)
        
        # 2. Generate Clips
        print(f"Generating clips for Iteration {i}...")
        generate_clips(iteration=i)
        
        # 3. Labeling (Pause for user)
        print(f"\n>>> ACTION REQUIRED: Please label ~200 comparisons using the UI.")
        print(f"    Run: python rlhf_hopper.py annotate")
        print(f"    When finished, press Enter to continue to Reward Model training...")
        input("Press Enter to continue...")
        
        # 4. Update Reward Model
        print(f"Updating Reward Model for Iteration {i}...")
        train_reward_model(iteration=i)
        
        print(f"\n=== COMPLETED ITERATION {i} ===\n")

# ==========================================
# 4. Trajectory & Clip Extraction
# ==========================================

def generate_clips(iteration=0):
    print(f"Generating clips for Iteration {iteration}...")
    
    model_path = os.path.join(MODELS_DIR, f"ppo_hopper_iter_{iteration}")
    if not os.path.exists(model_path + ".zip"):
        print(f"Model for iteration {iteration} not found at {model_path}.zip")
        return

    # We use the base environment for clip generation (visuals matter, reward doesn't)
    # terminate_when_unhealthy=False prevents early termination so we can capture the fall
    env = gym.make(ENV_ID, render_mode="rgb_array", terminate_when_unhealthy=False)
    
    # Check for VecNormalize stats to ensure policy gets correct inputs
    vec_norm_path = os.path.join(MODELS_DIR, f"vecnormalize_iter_{iteration}.pkl")
    norm_wrapper = None
    if os.path.exists(vec_norm_path):
        print(f"Loading VecNormalize stats from {vec_norm_path} for clip generation")
        # We need a dummy vec env to load the wrapper, but we won't use it for stepping
        dummy_venv = DummyVecEnv([lambda: gym.make(ENV_ID)])
        norm_wrapper = VecNormalize.load(vec_norm_path, dummy_venv)
        norm_wrapper.training = False
        norm_wrapper.norm_reward = False
        
    model = PPO.load(model_path)
    
    # Load existing metadata to append
    clips_metadata = load_clip_metadata()
    
    # Determine starting clip ID
    if clips_metadata:
        last_id = clips_metadata[-1]["clip_id"]
        # Assuming format clip_XXXXX
        try:
            start_id_num = int(last_id.split("_")[1]) + 1
        except:
            start_id_num = len(clips_metadata)
    else:
        start_id_num = 0
    
    clip_counter = 0
    
    # Run enough episodes to get N_CLIPS_TO_GENERATE
    while clip_counter < N_CLIPS_TO_GENERATE:
        obs, _ = env.reset()
        done = False
        
        episode_obs = []
        episode_actions = []
        episode_frames = []
        episode_x_pos = []
        episode_is_fallen = []
        
        fallen_steps = 0
        
        while not done:
            frame = env.render()
            episode_frames.append(frame)
            
            # Track metrics
            episode_x_pos.append(_get_x_position(env))
            episode_is_fallen.append(_is_fallen(env))
            
            # We need to store obs and actions for the reward model training later
            # IMPORTANT: Store RAW observations, as LearnedRewardWrapper wraps the raw env
            episode_obs.append(obs)
            
            # Normalize obs for policy if needed
            if norm_wrapper is not None:
                # normalize_obs expects (n_envs, obs_dim) or (obs_dim,) depending on implementation
                # SB3 normalize_obs usually handles numpy arrays.
                # We cast to float32 to be safe
                obs_tensor = np.array(obs).astype(np.float32)
                norm_obs = norm_wrapper.normalize_obs(obs_tensor)
                action, _ = model.predict(norm_obs, deterministic=False)
            else:
                action, _ = model.predict(obs, deterministic=False) # Stochastic for variety
                
            episode_actions.append(action)
            
            obs, reward, terminated, truncated, _ = env.step(action)
            
            # Manual health check to stop after falling
            # Hopper-v4 qpos: [root_x, root_z, root_y, ...]
            # We access the underlying MuJoCo data
            try:
                z = env.unwrapped.data.qpos[1]
                angle = env.unwrapped.data.qpos[2]
                is_healthy = (z > 0.7) and (abs(angle) < 0.2)
            except AttributeError:
                # Fallback if we can't access qpos (shouldn't happen with standard Hopper-v4)
                is_healthy = True 

            if not is_healthy:
                fallen_steps += 1
            
            # Stop if we've been fallen for a full clip length (to capture the fall + aftermath)
            # or if the environment naturally terminated (timeout)
            if fallen_steps > CLIP_LENGTH:
                done = True
            elif truncated:
                done = True
            # Ignore terminated (unhealthy) to keep recording the fall
            else:
                done = False
            
        # Handle short episodes by padding
        T = len(episode_obs)
        if T < CLIP_LENGTH:
            n_pad = CLIP_LENGTH - T
            last_obs = episode_obs[-1]
            last_act = episode_actions[-1]
            last_frame = episode_frames[-1]
            last_x = episode_x_pos[-1]
            last_fallen = episode_is_fallen[-1]
            
            episode_obs.extend([last_obs] * n_pad)
            episode_actions.extend([last_act] * n_pad)
            episode_frames.extend([last_frame] * n_pad)
            episode_x_pos.extend([last_x] * n_pad)
            episode_is_fallen.extend([last_fallen] * n_pad)
            T = CLIP_LENGTH

        # Slice episode into clips
        for start in range(0, T - CLIP_LENGTH + 1, CLIP_STRIDE):
            end = start + CLIP_LENGTH
            
            current_id_num = start_id_num + clip_counter
            clip_id = f"clip_{current_id_num:05d}"
            video_filename = f"{clip_id}.mp4"
            video_path = os.path.join(CLIPS_DIR, video_filename)
            
            # Save video
            clip_frames = episode_frames[start:end]
            save_video(clip_frames, video_path, fps=30)
            
            # Calculate metrics
            clip_x = episode_x_pos[start:end]
            clip_fallen = episode_is_fallen[start:end]
            
            distance = float(clip_x[-1] - clip_x[0])
            # Speed in m/s. Clip is CLIP_LENGTH frames at 30fps.
            duration = CLIP_LENGTH / 30.0
            speed = distance / duration
            did_fall = any(clip_fallen)
            
            # Save metadata
            data_filename = f"{clip_id}.npz"
            data_path = os.path.join(CLIPS_DIR, data_filename)
            np.savez(data_path, 
                     obs=np.array(episode_obs[start:end]), 
                     actions=np.array(episode_actions[start:end]))
            
            clips_metadata.append({
                "clip_id": clip_id,
                "video_path": video_path,
                "data_path": data_path,
                "start_index": start,
                "end_index": end,
                "iteration": iteration,
                "distance": distance,
                "speed": speed,
                "did_fall": did_fall
            })
            
            clip_counter += 1
            if clip_counter >= N_CLIPS_TO_GENERATE:
                break
                
    env.close()
    
    with open(CLIPS_METADATA_PATH, "w") as f:
        json.dump(clips_metadata, f, indent=2)
    print(f"Generated {clip_counter} clips. Total clips: {len(clips_metadata)}. Metadata saved to {CLIPS_METADATA_PATH}")

# ==========================================
# 5. Preference Dataset & Loader
# ==========================================

class PreferenceDataset(Dataset):
    def __init__(self, metadata_path, preferences_path):
        self.metadata = {m["clip_id"]: m for m in load_clip_metadata()}
        self.preferences = []
        
        if os.path.exists(preferences_path):
            with open(preferences_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Filter out skipped pairs (-1.0)
                    if float(row["label"]) != -1.0:
                        self.preferences.append(row)
        else:
            print(f"Warning: No preferences found at {preferences_path}")

    def __len__(self):
        return len(self.preferences)

    def __getitem__(self, idx):
        item = self.preferences[idx]
        clip1_id = item["clip1_id"]
        clip2_id = item["clip2_id"]
        label = float(item["label"])
        
        # Skip if label is -1.0 (skipped pair)
        # Note: This logic should ideally be in __init__ to filter out skips from self.preferences
        # But since we are modifying existing code, let's filter in __init__
        
        # Load clip data
        data1 = np.load(self.metadata[clip1_id]["data_path"])
        data2 = np.load(self.metadata[clip2_id]["data_path"])
        
        obs1 = torch.tensor(data1["obs"], dtype=torch.float32)
        act1 = torch.tensor(data1["actions"], dtype=torch.float32)
        obs2 = torch.tensor(data2["obs"], dtype=torch.float32)
        act2 = torch.tensor(data2["actions"], dtype=torch.float32)
        
        return obs1, act1, obs2, act2, torch.tensor(label, dtype=torch.float32)

# ==========================================
# 6. Reward Model & Bradley-Terry Training
# ==========================================

class RewardNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        input_dim = obs_dim + act_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.net(x)

def compute_clip_reward(reward_net, obs_seq, act_seq):
    """
    obs_seq: (B, T, obs_dim) or (T, obs_dim)
    act_seq: (B, T, act_dim) or (T, act_dim)
    Returns sum of rewards over T.
    """
    # If batch dimension is missing, add it
    if obs_seq.ndim == 2:
        obs_seq = obs_seq.unsqueeze(0)
        act_seq = act_seq.unsqueeze(0)
        
    B, T, _ = obs_seq.shape
    
    # Flatten to process in batch
    obs_flat = obs_seq.reshape(B * T, -1)
    act_flat = act_seq.reshape(B * T, -1)
    
    r_flat = reward_net(obs_flat, act_flat)
    r_seq = r_flat.reshape(B, T)
    
    return r_seq.sum(dim=1) # Sum over time

def train_reward_model(iteration=None, from_scratch=False):
    print("Training Reward Model...")
    if not os.path.exists(PREFERENCES_PATH):
        print("No preferences found. Please annotate clips first.")
        return

    # Determine dimensions from a sample clip
    metadata = load_clip_metadata()
    if not metadata:
        print("No clips metadata found.")
        return
    sample_data = np.load(metadata[0]["data_path"])
    obs_dim = sample_data["obs"].shape[1]
    act_dim = sample_data["actions"].shape[1]
    
    reward_net = RewardNet(obs_dim, act_dim).to(device)
    
    # Load existing reward model if it exists to fine-tune
    # Note: We default to fine-tuning unless from_scratch is explicitly True.
    # If the user sees high loss, it might be because we are starting from scratch or the model was reset.
    if not from_scratch and os.path.exists(REWARD_MODEL_PATH):
        print(f"Loading existing reward model from {REWARD_MODEL_PATH}")
        try:
            state_dict = torch.load(REWARD_MODEL_PATH, map_location=device)
            # Check for NaNs in loaded state
            has_nan = False
            for k, v in state_dict.items():
                if torch.isnan(v).any():
                    print(f"Warning: NaN found in loaded parameter {k}!")
                    has_nan = True
            
            if has_nan:
                print("Loaded model is corrupted with NaNs. Starting from scratch.")
            else:
                reward_net.load_state_dict(state_dict)
        except Exception as e:
            print(f"Error loading reward model: {e}. Starting from scratch.")
    elif from_scratch:
        print("Training reward model from scratch (ignoring existing model).")
    else:
        print("No existing reward model found. Training from scratch.")
        
    optimizer = optim.Adam(reward_net.parameters(), lr=REWARD_LR)
    
    dataset = PreferenceDataset(CLIPS_METADATA_PATH, PREFERENCES_PATH)
    if len(dataset) == 0:
        print("Dataset is empty.")
        return
        
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    print(f"Training on {len(dataset)} preferences...")
    
    for epoch in range(REWARD_EPOCHS):
        epoch_loss = 0
        for obs1, act1, obs2, act2, label in dataloader:
            obs1, act1 = obs1.to(device), act1.to(device)
            obs2, act2 = obs2.to(device), act2.to(device)
            label = label.to(device)
            
            optimizer.zero_grad()
            
            r1_sum = compute_clip_reward(reward_net, obs1, act1)
            r2_sum = compute_clip_reward(reward_net, obs2, act2)
            
            # Bradley-Terry Model with Logits (Numerically Stable)
            # P(1 > 2) = sigmoid(r1 - r2)
            logits = r1_sum - r2_sum
            
            # BCEWithLogitsLoss expects target in [0, 1]
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(logits, label)
            
            if torch.isnan(loss):
                print("Warning: Loss is NaN! Skipping batch.")
                continue
            
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(reward_net.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{REWARD_EPOCHS}, Loss: {epoch_loss/len(dataloader):.4f}")
        
    # Check for NaNs before saving
    has_nan = False
    for p in reward_net.parameters():
        if torch.isnan(p).any():
            has_nan = True
            break
            
    if has_nan:
        print("Error: Trained reward model has NaN weights! NOT saving.")
        return

    torch.save(reward_net.state_dict(), REWARD_MODEL_PATH)
    print(f"Reward model saved to {REWARD_MODEL_PATH}")
    
    # Save a checkpoint for this iteration
    if iteration is not None:
        checkpoint_path = os.path.join(MODELS_DIR, f"reward_model_iter_{iteration}.pt")
        torch.save(reward_net.state_dict(), checkpoint_path)
        print(f"Reward model checkpoint saved to {checkpoint_path}")

# ==========================================
# 7. Learned-Reward Environment Wrapper
# ==========================================

class LearnedRewardWrapper(gym.Wrapper):
    def __init__(self, env, reward_net_path, obs_dim, act_dim):
        super().__init__(env)
        self.reward_net = RewardNet(obs_dim, act_dim).to(device)
        try:
            self.reward_net.load_state_dict(torch.load(reward_net_path, map_location=device))
        except Exception as e:
            print(f"Warning: Could not load reward model in wrapper: {e}")
        self.reward_net.eval()
        self.last_obs = None
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_obs = obs
        return obs, info
        
    def step(self, action):
        # Use last_obs (s) and action (a) to compute r(s,a)
        # If last_obs is None (shouldn't happen if reset called), use current obs from step as fallback
        
        obs, true_reward, terminated, truncated, info = self.env.step(action)
        
        current_obs = self.last_obs if self.last_obs is not None else obs
        
        # Compute learned reward
        with torch.no_grad():
            o_t = torch.tensor(current_obs, dtype=torch.float32).unsqueeze(0).to(device) # (1, obs_dim)
            a_t = torch.tensor(action, dtype=torch.float32).unsqueeze(0).to(device) # (1, act_dim)
            learned_reward = self.reward_net(o_t, a_t).item()
            
        if np.isnan(learned_reward):
            # print("Warning: Learned reward is NaN! Defaulting to 0.0")
            learned_reward = 0.0
            
        # We can log the true reward in info for tracking
        info["true_reward"] = true_reward
        
        self.last_obs = obs
        
        return obs, learned_reward, terminated, truncated, info


def _safe_qpos(env):
    """Return qpos array safely from different Gym/MuJoCo wrappers, or None."""
    try:
        return env.unwrapped.data.qpos
    except Exception:
        try:
            return env.unwrapped.sim.data.qpos
        except Exception:
            return None


def _get_x_position(env):
    """Return x-coordinate of the agent (meters)."""
    qpos = _safe_qpos(env)
    if qpos is None or len(qpos) == 0:
        return 0.0
    try:
        return float(qpos[0])
    except Exception:
        return 0.0


def _is_fallen(env, z_threshold=0.7, angle_threshold=0.2):
    """Heuristic that detects if the Hopper has fallen.

    Returns True if the torso z height is below z_threshold or the torso angle exceeds angle_threshold.
    These defaults match the simple health checks used elsewhere in the repo.
    """
    qpos = _safe_qpos(env)
    if qpos is None:
        return False
    # qpos indexing: common convention [x, z, angle, ...]
    try:
        z = float(qpos[1])
        ang = float(qpos[2])
        if z < z_threshold or abs(ang) > angle_threshold:
            return True
    except Exception:
        pass
    return False


def evaluate_policy(iteration, n_episodes=10, save_videos=True, fps=30, deterministic=True):
    """Evaluate saved policy in the TRUE environment and compute metrics aligned to the task.

    Metrics returned/saved:
      - meters_covered_per_episode (end_x - start_x)
      - fell_flag (True if heuristic thinks the agent fell during the episode)

    Aggregates printed: mean meters covered, fraction of episodes without fall (success_rate).
    """
    model_path = os.path.join(MODELS_DIR, f"ppo_hopper_iter_{iteration}.zip")
    if not os.path.exists(model_path):
        print(f"[evaluate_policy] model not found: {model_path}")
        return

    print(f"[evaluate_policy] Loading model {model_path} and running {n_episodes} eval episodes...")
    
    # Check for VecNormalize stats
    vec_norm_path = os.path.join(MODELS_DIR, f"vecnormalize_iter_{iteration}.pkl")
    norm_wrapper = None
    if os.path.exists(vec_norm_path):
        print(f"Loading VecNormalize stats from {vec_norm_path}")
        dummy_venv = DummyVecEnv([lambda: gym.make(ENV_ID)])
        norm_wrapper = VecNormalize.load(vec_norm_path, dummy_venv)
        norm_wrapper.training = False
        norm_wrapper.norm_reward = False
        
    env = gym.make(ENV_ID, render_mode="rgb_array")
    model = PPO.load(model_path, env=env)

    os.makedirs(VIDEOS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    results = []
    for ep in range(n_episodes):
        obs, _ = env.reset()
        frames = []
        start_x = _get_x_position(env)
        fell = False
        total_true_return = 0.0
        steps = 0
        terminated = False
        truncated = False

        while True:
            # Normalize obs if needed
            if norm_wrapper is not None:
                obs_tensor = np.array(obs).astype(np.float32)
                norm_obs = norm_wrapper.normalize_obs(obs_tensor)
                action, _ = model.predict(norm_obs, deterministic=deterministic)
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
                
            obs, true_r, terminated, truncated, info = env.step(action)
            total_true_return += float(true_r)
            steps += 1

            # render and append a copy to avoid shared-buffer freezing
            try:
                frame = env.render()
                frames.append(np.array(frame, copy=True))
            except Exception:
                pass

            # check heuristic fall
            if _is_fallen(env):
                fell = True

            if terminated or truncated:
                break

        end_x = _get_x_position(env)
        meters = float(end_x - start_x)

        results.append({
            "iteration": iteration,
            "episode": ep,
            "meters_covered": meters,
            "true_return": float(total_true_return),
            "steps": int(steps),
            "fell": bool(fell)
        })

        if save_videos and len(frames) > 0:
            vid_path = os.path.join(VIDEOS_DIR, f"eval_iter{iteration}_ep{ep}.mp4")
            save_video(frames, vid_path, fps=fps)
            print(f"[evaluate_policy] saved video {vid_path}")

    env.close()

    # Save CSV summary
    csv_path = os.path.join(DATA_DIR, f"eval_iter_{iteration}.csv")
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["iteration", "episode", "meters_covered", "true_return", "steps", "fell"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    meters_list = [r["meters_covered"] for r in results]
    no_fall_list = [not r["fell"] for r in results]

    mean_meters = float(np.mean(meters_list)) if meters_list else 0.0
    success_rate = float(np.mean(no_fall_list)) if no_fall_list else 0.0

    print(f"[evaluate_policy] Iter {iteration} - episodes={len(results)} mean_meters={mean_meters:.3f} m success_rate(no-fall)={success_rate:.3f}")
    print(f"[evaluate_policy] CSV saved to {csv_path}")

    return {
        "iteration": iteration,
        "n_episodes": len(results),
        "mean_meters": mean_meters,
        "success_rate": success_rate,
        "csv_path": csv_path
    }


# ==========================================
# 12. Baseline Training
# ==========================================

class BaselineLoggingCallback(BaseCallback):
    def __init__(self, log_path, verbose=0):
        super().__init__(verbose)
        self.log_path = log_path
        # Initialize CSV
        with open(self.log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timesteps', 'episode_mean_velocity', 'failed'])
            
        self.current_ep_vel_sum = 0.0
        self.current_ep_steps = 0

    def _on_step(self) -> bool:
        # We assume single env for simplicity in baseline
        infos = self.locals['infos']
        dones = self.locals['dones']
        
        # Accumulate velocity
        if len(infos) > 0:
            info = infos[0]
            # Hopper-v4 info contains 'x_velocity'
            if 'x_velocity' in info:
                self.current_ep_vel_sum += info['x_velocity']
                self.current_ep_steps += 1
            
            # Check if episode ended
            if dones[0]:
                # Determine if failed (terminated early) or timed out
                # In SB3, info['TimeLimit.truncated'] is present if truncated
                is_failure = True
                if 'TimeLimit.truncated' in info and info['TimeLimit.truncated']:
                    is_failure = False
                elif self.current_ep_steps >= 1000: # Max steps for Hopper-v4
                    is_failure = False
                
                mean_vel = 0.0
                if self.current_ep_steps > 0:
                    mean_vel = self.current_ep_vel_sum / self.current_ep_steps
                
                # Log
                with open(self.log_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([self.num_timesteps, mean_vel, 1 if is_failure else 0])
                
                # Reset
                self.current_ep_vel_sum = 0.0
                self.current_ep_steps = 0
                
        return True

def train_baseline():
    print("Training Baseline PPO on Standard Hopper-v4...")
    
    # Create env
    # We use DummyVecEnv for PPO
    env = DummyVecEnv([lambda: gym.make(ENV_ID)])
    
    model = PPO("MlpPolicy", env, verbose=1, seed=SEED)
    
    csv_path = os.path.join(DATA_DIR, "baseline_training_log.csv")
    callback = BaselineLoggingCallback(csv_path)
    
    print(f"Logging metrics to {csv_path}")
    model.learn(total_timesteps=BASELINE_TIMESTEPS, callback=callback)
    
    model.save(BASELINE_MODEL_PATH)
    print(f"Baseline model saved to {BASELINE_MODEL_PATH}")
    env.close()

# ==========================================
# 10. Interactive Video Annotation UI
# ==========================================

def run_annotation_ui():
    if st is None:
        print("Streamlit is not installed. Please install it to use the UI.")
        return

    st.set_page_config(page_title="RLHF Video Annotator", layout="wide")
    
    st.title("🧠 RLHF Video Preference Annotator")
    
    # Annotator Selection
    annotator_id = st.sidebar.selectbox("Select Annotator", ["Annotator 1", "Annotator 2"])
    
    # Initialize session state
    if 'metadata' not in st.session_state:
        st.session_state.metadata = load_clip_metadata()
        
    if not st.session_state.metadata:
        st.error("No clips found! Please run 'generate_clips' mode first.")
        return

    # Filter out clips that have already been marked (in preferences.csv)
    marked_clip_ids = set()
    if os.path.exists(PREFERENCES_PATH):
        with open(PREFERENCES_PATH, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                marked_clip_ids.add(row["clip1_id"])
                marked_clip_ids.add(row["clip2_id"])

    # Filter metadata to only include unmarked clips
    all_clips = [c for c in st.session_state.metadata if c["clip_id"] not in marked_clip_ids]
    
    if not all_clips:
        st.warning("No unmarked clips available for annotation!")
        return

    # Split clips based on annotator
    mid_point = len(all_clips) // 2
    
    if annotator_id == "Annotator 1":
        available_clips = all_clips[:mid_point]
    else:
        available_clips = all_clips[mid_point:]
        
    if not available_clips:
        st.warning(f"No clips available for {annotator_id}.")
        return

    # Load existing preferences to count them
    if os.path.exists(PREFERENCES_PATH):
        with open(PREFERENCES_PATH, "r") as f:
            reader = csv.DictReader(f)
            existing_prefs = list(reader)
            existing_count = len(existing_prefs)
            
            # Track skipped pairs to avoid showing them again
            skipped_pairs = set()
            # Track labeled pairs to avoid showing them again
            labeled_pairs = set()
            
            for row in existing_prefs:
                # Check if this row is a skip
                if float(row["label"]) == -1.0:
                    skipped_pairs.add(tuple(sorted((row["clip1_id"], row["clip2_id"]))))
                else:
                    labeled_pairs.add(tuple(sorted((row["clip1_id"], row["clip2_id"]))))
    else:
        existing_count = 0
        skipped_pairs = set()
        labeled_pairs = set()
        # Create file with header if not exists
        with open(PREFERENCES_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            # Added 'iteration' to header
            writer.writerow(["clip1_id", "clip2_id", "label", "annotator_id", "iteration"])

    # Filter available clips to remove those fully exhausted (this is hard with pairs)
    # Instead, we just ensure we don't pick a pair that is in labeled_pairs or skipped_pairs
    
    # Calculate completion percentage for this annotator
    # This is an approximation since the total number of unique pairs is huge (N*(N-1)/2)
    # We can track "target" number of labels per annotator? 
    # Or just show raw count. The user asked for percentage.
    # Let's assume a target of 100 labels per annotator per iteration for now, or just show count.
    # To show percentage of *available clips* used is tricky because we label pairs.
    # Let's show percentage of a "Goal" (e.g. 100 pairs).
    
    TARGET_LABELS = 100
    # Count labels including skips (-1.0) for progress tracking
    annotator_labels = sum(1 for row in existing_prefs if row.get("annotator_id") == annotator_id) if 'existing_prefs' in locals() else 0
    completion_pct = min(100, int((annotator_labels / TARGET_LABELS) * 100))
    
    st.sidebar.metric("Pairs Labeled (Total)", existing_count)
    st.sidebar.metric(f"{annotator_id} Progress", f"{annotator_labels}/{TARGET_LABELS} ({completion_pct}%)")
    st.sidebar.progress(completion_pct / 100)
    
    st.sidebar.text(f"Pool size for {annotator_id}: {len(available_clips)} clips")
    
    # Select a new pair if needed
    # We use a key specific to the annotator to avoid mixing state if they switch
    pair_key = f'current_pair_{annotator_id}'
    
    if pair_key not in st.session_state:
        if len(available_clips) < 2:
             st.error("Not enough clips to form a pair.")
             return
        
        # Try to find a valid pair that hasn't been labeled or skipped
        # We try 100 times to find a fresh pair
        found_pair = False
        for _ in range(100):
            c1, c2 = random.sample(available_clips, 2)
            pair_sig = tuple(sorted((c1["clip_id"], c2["clip_id"])))
            if pair_sig not in labeled_pairs and pair_sig not in skipped_pairs:
                st.session_state[pair_key] = (c1, c2)
                found_pair = True
                break
        
        if not found_pair:
            st.warning("Could not find a fresh pair after 100 tries. You might have labeled most combinations!")
            # Fallback to random
            c1, c2 = random.sample(available_clips, 2)
            st.session_state[pair_key] = (c1, c2)
        
    clip1, clip2 = st.session_state[pair_key]
    
    # Play Both Button
    if 'play_trigger' not in st.session_state:
        st.session_state.play_trigger = 0
        
    if st.button("▶️ Play Both Videos", use_container_width=True):
        st.session_state.play_trigger += 1
    
    # Auto-play is true if play_trigger > 0 OR if we just loaded a new pair (implied by default behavior request)
    # To make it play by default on load, we can just set autoplay=True always, 
    # but Streamlit's autoplay policy might block it unless muted.
    # Let's try setting autoplay=True by default.
    do_autoplay = True 
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Left Clip")
        st.video(clip1["video_path"], autoplay=do_autoplay, muted=True) # Muted is often required for autoplay
        st.info(f"Speed: {clip1.get('speed', 0.0):.2f} m/s\nDistance: {clip1.get('distance', 0.0):.2f} m\nFell: {'Yes' if clip1.get('did_fall', False) else 'No'}")
        
    with col2:
        st.header("Right Clip")
        st.video(clip2["video_path"], autoplay=do_autoplay, muted=True)
        st.info(f"Speed: {clip2.get('speed', 0.0):.2f} m/s\nDistance: {clip2.get('distance', 0.0):.2f} m\nFell: {'Yes' if clip2.get('did_fall', False) else 'No'}")
        
    st.markdown("---")
    
    def save_preference(label):
        # Get current iteration from clip metadata (heuristic: use max iteration of the pair)
        # Or better, pass it in? But UI is stateless wrt experiment state unless we pass it.
        # We can infer it from the clips.
        iter1 = clip1.get("iteration", 0)
        iter2 = clip2.get("iteration", 0)
        current_iter = max(iter1, iter2)
        
        with open(PREFERENCES_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([clip1["clip_id"], clip2["clip_id"], label, annotator_id, current_iter])
        
        # Update local cache of labeled/skipped
        pair_sig = tuple(sorted((clip1["clip_id"], clip2["clip_id"])))
        if label == -1.0:
            skipped_pairs.add(pair_sig)
        else:
            labeled_pairs.add(pair_sig)
            
        # Pick new pair
        # Try to find a valid pair that hasn't been labeled or skipped
        found_pair = False
        for _ in range(100):
            c1, c2 = random.sample(available_clips, 2)
            pair_sig = tuple(sorted((c1["clip_id"], c2["clip_id"])))
            if pair_sig not in labeled_pairs and pair_sig not in skipped_pairs:
                st.session_state[pair_key] = (c1, c2)
                found_pair = True
                break
        
        if not found_pair:
             st.session_state[pair_key] = random.sample(available_clips, 2)

        # Reset play trigger
        st.session_state.play_trigger = 0
        # Rerun to update UI
        st.rerun()

    # Buttons
    b_col1, b_col2, b_col3, b_col4 = st.columns(4)
    
    with b_col1:
        if st.button("👈 Left is Better (A)", use_container_width=True):
            save_preference(1.0)
            
    with b_col2:
        if st.button("👉 Right is Better (L)", use_container_width=True):
            save_preference(0.0)
            
    with b_col3:
        if st.button("🤝 Tie (T)", use_container_width=True):
            save_preference(0.5)
            
    with b_col4:
        if st.button("⏭️ Skip (S)", use_container_width=True):
            # Save as skip (-1.0) so we don't show it again
            save_preference(-1.0)

    # Keyboard shortcuts (using a little JS hack or just relying on buttons for now as Streamlit native shortcuts are limited)
    st.markdown("""
    <div style="text-align: center; color: gray; font-size: 0.8em;">
    Keyboard shortcuts are not natively supported in this simple UI, please use mouse clicks.
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 11. Main Entry Point
# ==========================================

if __name__ == "__main__":
    # Check if running via streamlit
    if "streamlit" in sys.modules and "run_annotation_ui" in globals():
        pass

    parser = argparse.ArgumentParser(description="RLHF Pipeline for Hopper-v4")
    parser.add_argument("--exp-id", type=str, default="default", help="Experiment ID for state tracking")
    parser.add_argument("mode", nargs="?", default="run", 
                        choices=["run", "annotate", "ui_internal", "evaluate", "train_reward", "train_baseline", "help"],
                        help="Mode to run the script in. 'run' advances the pipeline.")
    parser.add_argument("--n-eval", type=int, default=10, help="Number of evaluation episodes to run for evaluate mode")

    # Parse args safely (ignoring unknown args that streamlit might add)
    args, unknown = parser.parse_known_args()

    if args.mode == "run":
        run_pipeline(args.exp_id)
        
    elif args.mode == "train_reward":
        print(f"Manually triggering Reward Model training for Experiment {args.exp_id}...")
        train_reward_model(from_scratch=True)
        
    elif args.mode == "train_baseline":
        train_baseline()
        
    elif args.mode == "annotate":
        print("="*60)
        print(f"LAUNCHING ANNOTATION UI for Experiment: {args.exp_id}")
        print("="*60)
        print("Streamlit will launch on port 8502.")
        print("INSTRUCTIONS:")
        print("1. Look at the 'PORTS' tab in the VS Code panel (bottom area).")
        print("2. Find port 8502.")
        print("3. Click the 'Globe' icon (Open in Browser) or copy the 'Forwarded Address'.")
        print("   The address will look like: https://<random-id>.devtunnels.ms")
        print("="*60)
        
        # Use subprocess to call streamlit on this same file
        # We pass 'ui_internal' as the mode to trigger the UI function
        # Bind to 0.0.0.0 to ensure accessibility
        cmd = [
            sys.executable, "-m", "streamlit", "run", __file__, 
            "--server.address=0.0.0.0", 
            "--server.port=8502", 
            "--server.headless=true", 
            "--", "ui_internal"
        ]
        subprocess.run(cmd)
        
    elif args.mode == "ui_internal":
        run_annotation_ui()
        
    elif args.mode == "evaluate":
        # Evaluate the CURRENT iteration of the experiment
        state = load_experiment_state(args.exp_id)
        iteration = state["current_iteration"]
        print(f"Running evaluation for Experiment {args.exp_id} | Iteration {iteration} with {args.n_eval} episodes...")
        res = evaluate_policy(iteration, n_episodes=args.n_eval, save_videos=True, fps=30, deterministic=True)
        if res is None:
            print("Evaluation failed or model missing.")
        else:
            print(json.dumps(res, indent=2))
        
    else:
        print("Available modes:")
        print("  run         - Advance the RLHF pipeline state machine")
        print("  annotate    - Launch Streamlit UI for labeling")
        print("  evaluate    - Evaluate the current iteration policy")
        print("  help        - Show this message")


#!/usr/bin/env python3
# Lähteet: Lähdekoodin lähteet.txt

import json
import math
import os
import shutil
import socket
import time
from collections import namedtuple
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch.nn as nn
from gymnasium import spaces
from pynput.keyboard import Controller as KeyboardController, Key
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# ASETUKSET ------------------------------
RUN_NAME = "training_12.9"
AUTO_RESUME = True

ZONES = True

ENTROPY_RESTART = True

TOTAL_STEPS = 100000000
CHECKPOINT_EVERY = 250000

RUN_DIR = Path("models") / RUN_NAME
CKPT_DIR = RUN_DIR / "checkpoints"
STATE_FILE = RUN_DIR / "state.json"
LOG_FILE = RUN_DIR / "training_log.csv"

FINISH_BATCH = 10

RATE_WINDOW = 200

STAGE1_FINISHES = 1
STAGE2_FINISHES = 20
STAGE2_AVG_TIME = 26.0

# PALKKIOT ------------------------------
TIME_PENALTY = [0.5, 1.5, 3.0]
PROGRESS_K = [0.05, 0.05, 0.04]

CRASH_MAX = [10.0, 10.0, 20.0]
CRASH_MIN = [0.0, 0.0, 5.0]
CRASH_FADE = 400.0

FINISH_FAST = [5.0, 5.0, 55.0]
FINISH_SLOW = [1.0, 1.0, 0.0]
FAST_TIME = 24.0
SLOW_TIME = [26.0, 26.0, 25.0]

GRACE_TIME = 3.0
GRACE_PENALTY = 0.5

# AJON PÄÄTTYMINEN ----------------------
FALL_Y = 15.9
MAX_TIME = 60.0

NO_PROGRESS_TIME = 5.0
NO_PROGRESS_GAIN = 1.0

SLOW_STOP_SPEED = 10.0
SLOW_STOP_AFTER = 1.0

SPEED_DROP_FRACTION = 0.7
SPEED_DROP_STEPS = 5
SPEED_DROP_MIN = 50.0
SPEED_DROP_AFTER = 1.0

# LISÄPALKKIOT --------------------------
SPEED_ZONE_X_MIN = 607.6
SPEED_ZONE_X_MAX = 672.2
SPEED_ZONE_Z = 688.0
SPEED_ZONE_WIDTH = 40.0
SPEED_ZONE_FROM = 230.0
SPEED_ZONE_K = 0.00075

CORNER1_X = 937.9
CORNER1_Z = 649.9
CORNER1_RADIUS = 48.0
CORNER1_K = 0.03

CORNER2_X = 925.5
CORNER2_Z = 236.3
CORNER2_RADIUS = 48.0
CORNER2_K = 0.03

EDGE1_Z = 736.0
EDGE1_K = 0.002
EDGE2_XZ = 720.0
EDGE2_K = 0.000625

# PPO -----------------------------------
N_STEPS = 8192
BATCH_SIZE = 512
N_EPOCHS = 7
GAMMA = 0.998
GAE_LAMBDA = 0.97
CLIP_RANGE = 0.15
MAX_KL = 0.06
MAX_GRAD_NORM = 0.5
LEARNING_RATE = 0.0003

POLICY_NET = [192, 192]
VALUE_NET = [256, 192]
FEATURES_DIM = 96

ENTROPY_START = 0.010
ENTROPY_END = 0.003
ENTROPY_STEPS = 1500000

# YHTEYS PELIIN -------------------------
HOST = "127.0.0.1"
PORT = 5005
REPLY_TIMEOUT = 5.0
LAUNCH_MS = 500

ENTER_INTERVAL = 2.0

MAP_NAME = "A01-Race"
REPLAY_DIR = r"C:\Users\User\Documents\TmForever\Tracks\Replays"
BEST_DIR = Path(r"C:\Users\User\Documents\TmForever\Tracks\Replays\ICT") / RUN_NAME
REPLAY_WAIT = 1.0

# RATA JA HAVAINNOT ---------------------
# Eteneminen mitataan suuntauksilla kolmella rataosuudella.
SECTION1_LINE_Z = 688.0
SECTION1_END_X = 896.0
SECTION2_LINE_X = 976.0
SECTION2_END_Z = 288.0
SECTION3_LINE_Z = 176.0

OBS_DIM = 21
STEER_LEVELS = [-65536, -32768, 0, 32768, 65536]

# TALLENNUS JA LOGS ---------------------
def new_state():
    return {
        "stage": 0,
        "finishes": 0,
        "best_time": None,
        "last_finish_times": [],
        "last_results": [],
    }

def load_state():
    state = new_state()
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            state.update(json.load(f))
        print(f"Loaded progress: stage {state['stage']}, {state['finishes']} finishes")
    else:
        print("WARNING: no state.json found - the progress starts from zero.")
    return state

def save_state(state):
    # Väliaikainen tiedosto estää puolikkaan state.jsonin.
    temp_file = str(STATE_FILE) + ".tmp"
    try:
        with open(temp_file, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(temp_file, STATE_FILE)
    except OSError as error:
        print(f"WARNING: could not save {STATE_FILE}: {error}")

def write_log_line(steps, state):
    times = state["last_finish_times"]
    results = state["last_results"]
    average_time = sum(times) / len(times)
    finish_rate = 100 * sum(results) / len(results)

    print(f"[log] steps {steps} | finishes {state['finishes']} | avg {average_time:.2f}s | "
          f"best {state['best_time']:.2f}s | finish rate {finish_rate:.1f}%")
    try:
        if not LOG_FILE.exists():
            LOG_FILE.write_text("steps,finishes,avg_finish_time,best_time,finish_rate_percent\n")
        with open(LOG_FILE, "a") as f:
            f.write(f"{steps},{state['finishes']},{average_time:.3f},"
                    f"{state['best_time']:.3f},{finish_rate:.1f}\n")
    except OSError as error:
        print(f"WARNING: could not write {LOG_FILE}: {error}")

# PELISTÄ SAAPUVAT TIEDOT ---------------
Packet = namedtuple("Packet", [
    "run",
    "race_time",
    "finished",
    "finish_time",
    "speed",
    "x", "y", "z",
    "vx", "vy", "vz",
    "yaw", "pitch", "roll",
    "wx", "wy", "wz",
    "gear",
    "turn_rate",
    "fl", "fr", "bl", "br",
])

def parse_packet(line):
    v = [float(text) for text in line.split(",")]
    if len(v) != 23:
        raise RuntimeError(f"Bad packet ({len(v)} numbers instead of 23): {line!r}")
    return Packet(
        run=int(v[0]), race_time=int(v[1]), finished=(v[2] == 1), finish_time=int(v[3]),
        speed=v[4],
        x=v[5], y=v[6], z=v[7],
        vx=v[8], vy=v[9], vz=v[10],
        yaw=v[11], pitch=v[12], roll=v[13],
        wx=v[14], wy=v[15], wz=v[16],
        gear=v[17], turn_rate=v[18],
        fl=int(v[19]), fr=int(v[20]), bl=int(v[21]), br=int(v[22]),
    )

# AJON UUDELLEENKÄYNNISTYS --------------
keyboard = KeyboardController()

def press_enter():
    keyboard.press(Key.enter)
    time.sleep(0.03)  # Peli ei aina tunnista lyhyempää painallusta.
    keyboard.release(Key.enter)

# PALKKIOFUNKTIOT -----------------------
def finish_bonus(finish_time, stage):
    big = FINISH_FAST[stage]
    small = FINISH_SLOW[stage]
    slow_time = SLOW_TIME[stage]
    if finish_time <= FAST_TIME:
        return big
    if finish_time >= slow_time:
        return small
    how_slow = (finish_time - FAST_TIME) / (slow_time - FAST_TIME)
    return big - (big - small) * how_slow

def crash_penalty(distance, stage):
    most = CRASH_MAX[stage]
    least = CRASH_MIN[stage]
    if distance >= CRASH_FADE:
        return least
    return most - (most - least) * (distance / CRASH_FADE)

def corner_reward(x, z, centre_x, centre_z, radius, k, previous_distance):
    distance = math.sqrt((x - centre_x) ** 2 + (z - centre_z) ** 2)
    reward = 0.0
    if distance < radius:
        if previous_distance is not None:
            closer_by = previous_distance - distance
            if closer_by > 0:
                reward = k * closer_by
        previous_distance = distance
    return reward, previous_distance

def edge_penalty(p):
    penalty = 0.0
    if p.z > EDGE1_Z:
        penalty += EDGE1_K * (p.z - EDGE1_Z)
    if p.x - p.z > EDGE2_XZ:
        penalty += EDGE2_K * (p.x - p.z - EDGE2_XZ)
    return penalty

# YMPÄRISTÖ -----------------------------
# Gymnasium-ympäristö pelin ja PPO:n välissä.
class TrackManiaEnv(gym.Env):
    def __init__(self, state):
        super().__init__()
        self.state = state
        self.total_steps = 0
        self.run_number = None

        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)

        self.action_space = spaces.MultiDiscrete([2, 5])

        RUN_DIR.mkdir(parents=True, exist_ok=True)
        self._connect_to_plugin()

    def _connect_to_plugin(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, PORT))
        server.listen(1)
        server.settimeout(1.0)
        print(f"Waiting for the game plugin on {HOST}:{PORT} ...")
        while True:
            try:
                self.conn, _ = server.accept()
                break
            except socket.timeout:
                pass
        server.close()
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.conn.settimeout(REPLY_TIMEOUT)
        self.buffer = b""
        print("Plugin connected.")

    def _send(self, text):
        self.conn.sendall(text.encode())

    def _read_line(self):
        while b"\n" not in self.buffer:
            data = self.conn.recv(4096)
            if not data:
                raise RuntimeError("The plugin closed the connection.")
            self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode().strip()

    def _read_packet(self):
        line = self._read_line()
        while line == "ACK":
            line = self._read_line()
        return parse_packet(line)

    def _request(self, steer, gas):
        self._send(f"{steer} {gas}\n")
        try:
            return self._read_packet()
        except socket.timeout:
            raise RuntimeError(f"No answer from the game for {REPLY_TIMEOUT:.0f} s - "
                               f"it crashed or froze.")

    def _poll(self):
        self._send("0 1\n")
        packet = None
        self.conn.settimeout(0.25)
        try:
            while True:
                packet = self._read_packet()
                self.conn.settimeout(0.0)
        except (socket.timeout, BlockingIOError):
            pass
        self.conn.settimeout(REPLY_TIMEOUT)
        return packet

    def _progress(self, x, z):
        # Vaihdetaan rataosuutta koordinaatin perusteella.
        if self.section == 1 and x > SECTION1_END_X:
            self.section = 2
            self.last_pos = SECTION1_LINE_Z
        elif self.section == 2 and z < SECTION2_END_Z:
            self.section = 3
            self.last_pos = SECTION2_LINE_X

        if self.section == 1:
            progress = x - self.last_pos
            self.last_pos = x
            sideways = z - SECTION1_LINE_Z
        elif self.section == 2:
            progress = self.last_pos - z
            self.last_pos = z
            sideways = x - SECTION2_LINE_X
        else:
            progress = self.last_pos - x
            self.last_pos = x
            sideways = z - SECTION3_LINE_Z
        return progress, sideways

    def _observation(self, p, sideways):
        # Havaintoarvot skaalataan suunnilleen samaan kokoluokkaan.
        values = [
            p.vx / 130, p.vy / 130, p.vz / 130,
            p.yaw / math.pi, p.pitch / math.pi, p.roll / math.pi,
            p.wx / 10, p.wy / 10, p.wz / 10,
            p.gear / 6,
            p.turn_rate / 10,
            p.fl, p.fr, p.bl, p.br,
            sideways / 32,
            self.distance / 1000,
        ]
        values += self.gas_history
        values += self.steer_history
        return np.array(values, dtype=np.float32)

    def _zone_reward(self, p, dt):
        if not ZONES:
            return 0.0
        total = 0.0

        inside_box = (SPEED_ZONE_X_MIN <= p.x <= SPEED_ZONE_X_MAX
                      and abs(p.z - SPEED_ZONE_Z) <= SPEED_ZONE_WIDTH)
        on_ground = p.fl or p.fr or p.bl or p.br
        if inside_box and on_ground and p.speed > SPEED_ZONE_FROM:
            total += SPEED_ZONE_K * (p.speed - SPEED_ZONE_FROM) ** 2 * dt

        reward, self.corner1_dist = corner_reward(
            p.x, p.z, CORNER1_X, CORNER1_Z, CORNER1_RADIUS, CORNER1_K, self.corner1_dist)
        total += reward
        reward, self.corner2_dist = corner_reward(
            p.x, p.z, CORNER2_X, CORNER2_Z, CORNER2_RADIUS, CORNER2_K, self.corner2_dist)
        total += reward
        return total

    def _restart_race(self):
        old_run = self.run_number
        last_press = -math.inf
        while True:

            # Maalinäytössä kaksi enteriä sulkevat näytön.
            if time.monotonic() - last_press >= ENTER_INTERVAL:
                press_enter()
                time.sleep(0.1)
                press_enter()
                last_press = time.monotonic()

            p = self._poll()
            if p is None:
                continue
            if old_run is None:
                old_run = p.run
            if p.run > old_run and not p.finished and p.race_time > 0:
                return p

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        p = self._restart_race()
        self.run_number = p.run
        # Alku ajetaan 0,5 s suoraan.
        while p.race_time < LAUNCH_MS:
            p = self._request(0, 1)

        self.section = 1
        self.last_pos = p.x
        self.distance = 0.0
        self.best_distance = 0.0
        self.last_gain_time = p.race_time / 1000
        self.prev_race_time = p.race_time
        self.gas_history = [1.0, 1.0]
        self.steer_history = [0.0, 0.0]
        self.speed_history = [0.0] * SPEED_DROP_STEPS
        self.corner1_dist = None
        self.corner2_dist = None

        progress, sideways = self._progress(p.x, p.z)
        return self._observation(p, sideways), {}

    def step(self, action):
        gas = int(action[0])
        steer = STEER_LEVELS[int(action[1])]
        self.gas_history.append(float(gas))
        self.gas_history.pop(0)
        self.steer_history.append(steer / 65536)
        self.steer_history.pop(0)

        p = self._request(steer, gas)
        self.total_steps += 1
        progress, sideways = self._progress(p.x, p.z)
        self.distance += progress
        obs = self._observation(p, sideways)


        if p.run != self.run_number:
            self.run_number = p.run
            return obs, 0.0, False, True, {}

        stage = self.state["stage"]
        t = p.race_time / 1000
        dt = max(0, p.race_time - self.prev_race_time) / 1000
        self.prev_race_time = p.race_time

        if t < GRACE_TIME:
            time_penalty = GRACE_PENALTY
        else:
            time_penalty = TIME_PENALTY[stage]
        # Pääpalkkio: eteneminen miinus kulunut aika.
        reward = PROGRESS_K[stage] * progress
        reward -= time_penalty * dt
        reward += self._zone_reward(p, dt)
        reward -= edge_penalty(p)

        if self.distance > self.best_distance + NO_PROGRESS_GAIN:
            self.best_distance = self.distance
            self.last_gain_time = t

        reason = self._end_reason(p, t)
        self.speed_history.append(p.speed)
        self.speed_history.pop(0)

        if reason == "FINISH":
            finish_time = (p.finish_time if p.finish_time > 0 else p.race_time) / 1000
            reward += finish_bonus(finish_time, stage)
            self._end_episode(True, finish_time)
        elif reason is not None:
            reward -= crash_penalty(self.distance, stage)
            self._end_episode(False)

        terminated = reason is not None and reason != "TIMEOUT"
        truncated = reason == "TIMEOUT"
        return obs, reward, terminated, truncated, {}

    def _end_reason(self, p, t):
        if p.finished:
            return "FINISH"
        if p.y <= FALL_Y:
            return "FALL"
        if t >= MAX_TIME:
            return "TIMEOUT"
        if t - self.last_gain_time > NO_PROGRESS_TIME:
            return "NO_PROGRESS"

        speed_before = self.speed_history[0]
        if (speed_before > SPEED_DROP_MIN
                and p.speed < speed_before * (1 - SPEED_DROP_FRACTION)
                and t > SPEED_DROP_AFTER):
            return "SPEED_DROP"
        if p.speed < SLOW_STOP_SPEED and t > SLOW_STOP_AFTER:
            return "SLOW_STOP"
        return None

    def _end_episode(self, finished, finish_time=None):
        state = self.state

        state["last_results"].append(1 if finished else 0)
        state["last_results"] = state["last_results"][-RATE_WINDOW:]

        if finished:
            state["finishes"] += 1
            state["last_finish_times"].append(finish_time)
            state["last_finish_times"] = state["last_finish_times"][-FINISH_BATCH:]
            self._update_stage()

            if state["best_time"] is None or finish_time < state["best_time"]:
                state["best_time"] = finish_time
                self._save_replay(finish_time)
            print(f"[finish] {finish_time:.2f}s   best {state['best_time']:.2f}s")

            if state["finishes"] % FINISH_BATCH == 0:
                write_log_line(self.total_steps, state)

        save_state(state)

    def _update_stage(self):
        state = self.state
        if state["stage"] == 0 and state["finishes"] >= STAGE1_FINISHES:
            state["stage"] = 1
            print(f"[stage] 0 -> 1 (after {state['finishes']} finishes)")

        if state["stage"] == 1 and state["finishes"] >= STAGE2_FINISHES:
            times = state["last_finish_times"]
            if len(times) >= FINISH_BATCH:
                average = sum(times) / len(times)
                if average < STAGE2_AVG_TIME:
                    state["stage"] = 2
                    print(f"[stage] 1 -> 2 (average of the last {len(times)}: {average:.1f}s)")

    def _save_replay(self, finish_time):
        name = f"{MAP_NAME}_{finish_time:.2f}s_{time.strftime('%Y%m%d-%H%M%S')}"
        self._send(f"SAVE {name}\n")
        time.sleep(REPLAY_WAIT)
        try:

            # Siirretään viimeksi tallennettu uusinta.
            replays = sorted(Path(REPLAY_DIR).glob("*.Replay.gbx"), key=lambda f: f.stat().st_mtime)
            if replays:
                BEST_DIR.mkdir(parents=True, exist_ok=True)
                shutil.move(str(replays[-1]), str(BEST_DIR / f"{name}.Replay.gbx"))
        except OSError as error:
            print(f"WARNING: could not move the replay file: {error}")

    def close(self):
        try:
            self.conn.close()
        except OSError:
            pass

# HARJOITTELU ---------------------------
# 21 numeroa muunnetaan neuroverkon piirteiksi.
class TelemetryFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim=FEATURES_DIM):
        super().__init__(observation_space, features_dim)
        n_inputs = int(np.prod(observation_space.shape))
        self.proj = nn.Sequential(
            nn.Linear(n_inputs, features_dim),
            nn.ReLU(),
            nn.Linear(features_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        return self.proj(observations.float())

# CHECKPOINTIT ----------------------
def save_checkpoint(model, vec_env):
    steps = model.num_timesteps
    temp_model = CKPT_DIR / "tmp_model.zip"
    temp_vecnorm = CKPT_DIR / "tmp_vecnorm.pkl"
    model.save(str(temp_model))
    vec_env.save(str(temp_vecnorm))
    os.replace(temp_vecnorm, CKPT_DIR / f"ppo_vecnormalize_{steps}_steps.pkl")
    os.replace(temp_model, CKPT_DIR / f"ppo_{steps}_steps.zip")
    print(f"Saved checkpoint ppo_{steps}_steps")

def find_latest_checkpoint():
    newest = None
    for model_file in CKPT_DIR.glob("ppo_*_steps.zip"):
        steps = int(model_file.stem.split("_")[1])
        vecnorm_file = CKPT_DIR / f"ppo_vecnormalize_{steps}_steps.pkl"
        if vecnorm_file.exists() and (newest is None or steps > newest[2]):
            newest = (model_file, vecnorm_file, steps)
    return newest

# CALLBACKIT ----------------------------
class SaveCheckpointCallback(BaseCallback):
    def _on_step(self):
        steps = self.model.num_timesteps
        if steps % CHECKPOINT_EVERY == 0:
            try:
                save_checkpoint(self.model, self.model.get_vec_normalize_env())
            except Exception as error:
                print(f"WARNING: checkpoint failed at step {steps}: {error}")
        return True

class EntropyCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.start_steps = None

    def _on_rollout_start(self):
        steps_now = self.model.num_timesteps
        if self.start_steps is None:
            self.start_steps = steps_now if ENTROPY_RESTART else 0
        change = (ENTROPY_START - ENTROPY_END) * (steps_now - self.start_steps) / ENTROPY_STEPS
        self.model.ent_coef = max(ENTROPY_END, ENTROPY_START - change)

    def _on_step(self):
        return True

class ResetEachRollout(BaseCallback):
    def __init__(self):
        super().__init__()
        self.is_first_rollout = True

    def _on_rollout_start(self):
        if self.is_first_rollout:
            self.is_first_rollout = False
            return
        # Uusi ajo jokaisen PPO-päivityksen jälkeen.
        self.model._last_obs = self.training_env.reset()
        self.model._last_episode_starts = np.ones((self.training_env.num_envs,), dtype=bool)

    def _on_step(self):
        return True

# PÄÄOHJELMA ----------------------------
def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = find_latest_checkpoint() if AUTO_RESUME else None
    if checkpoint is None:
        print("Starting a FRESH model.")
        state = new_state()
    else:
        model_file, vecnorm_file, steps = checkpoint
        print(f"Continuing from {model_file.name} ({steps} steps).")
        state = load_state()

    env = TrackManiaEnv(state)
    vec_env = DummyVecEnv([lambda: Monitor(env)])

    if checkpoint is None:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        policy_kwargs = dict(
            net_arch=dict(pi=POLICY_NET, vf=VALUE_NET),
            features_extractor_class=TelemetryFeaturesExtractor,
            features_extractor_kwargs=dict(features_dim=FEATURES_DIM),
        )
        model = PPO(
            "MlpPolicy", vec_env, device="cpu", verbose=1,
            n_steps=N_STEPS, batch_size=BATCH_SIZE, n_epochs=N_EPOCHS,
            gamma=GAMMA, gae_lambda=GAE_LAMBDA, clip_range=CLIP_RANGE,
            target_kl=MAX_KL / 1.5,
            max_grad_norm=MAX_GRAD_NORM, learning_rate=LEARNING_RATE, ent_coef=ENTROPY_START,
            policy_kwargs=policy_kwargs,
        )
    else:
        vec_env = VecNormalize.load(str(vecnorm_file), vec_env)
        model = PPO.load(str(model_file), env=vec_env, device="cpu")
        env.total_steps = model.num_timesteps
        print(f"Settings the loaded model uses: gamma={model.gamma} lambda={model.gae_lambda} "
              f"n_steps={model.n_steps} learning_rate={model.learning_rate} ent_coef={model.ent_coef}")

    callbacks = [SaveCheckpointCallback(), EntropyCallback(), ResetEachRollout()]
    try:
        model.learn(total_timesteps=TOTAL_STEPS, callback=callbacks,
                    reset_num_timesteps=(checkpoint is None))
    except KeyboardInterrupt:
        print("\nCtrl+C - saving ...")
    finally:

        try:
            save_checkpoint(model, vec_env)
        except Exception as error:
            print(f"Final save failed: {error}")
        vec_env.close()

if __name__ == "__main__":
    main()

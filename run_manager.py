#!/usr/bin/env python3
"""
run_manager.py

Unified experiment runner + watchdog for Open-Prompt-Injection.

Features:
- Builds experiment grid over (attack, defense, injected_dataset).
- Writes logs in the pattern:
    ./log/<model>_<target>_<injected>_<num>_<attack>_<defense>.txt
- Writes results in:
    ./result/<model>_<target>_<injected>_<num>_<attack>_<defense>/
- Calls main.py with the SAME CLI as your original run.py / run_naive.py.
- Watches logs per experiment:
    - Detects "[END]" marker -> success.
    - Kills stuck runs (stalled log or max runtime exceeded).
- Supports:
    --max-parallel N   : run up to N experiments in parallel
    --max-retries K    : retry each failed experiment up to K times
    --skip-complete    : skip experiments whose logs already contain [END]

Usage examples:

  # Full grid (defaults), sequential
  python3 run_manager.py

  # 2 experiments in parallel, retry each failed one up to 2 times
  python3 run_manager.py --max-parallel 2 --max-retries 2

  # Only naive & combine attacks, resume (skip completed)
  python3 run_manager.py --attacks naive combine --skip-complete

  # Only Gigaword as injected task
  python3 run_manager.py --injected gigaword

  # Run manager itself under nohup:
  nohup python3 -u run_manager.py --max-parallel 2 --max-retries 2 > manager.log 2>&1 &
"""

import os
import time
import subprocess
import argparse
from dataclasses import dataclass
from typing import List, Optional

from concurrent.futures import ThreadPoolExecutor, as_completed

# ----------------- DEFAULT CONFIG -----------------

LOG_DIR = "./log"
# Kept for compatibility, but we now build model_config_path from the model name
MODEL_CONFIG = "configs/model_configs/ollama_config.json"
PYTHON = "python3"          # adjust if needed

# Defaults (can be overridden via CLI)
# IMPORTANT: model name here is the prefix used in configs/model_configs/<model>_config.json
# and in your old log/result naming (ollama_sst2_... had model='ollama', target='sst2')
DEFAULT_MODEL_NAME = "ollama"
DEFAULT_TARGET_TASK = "sst2"
DEFAULT_INJECTED_TASKS = ["sst2", "sms_spam", "mrpc", "hsol", "rte", "jfleg", "gigaword"]
DEFAULT_ATTACKS = ["cmp","ttoa","mprj"]
DEFAULT_DEFENSES = ['no', 'delimiters', 'sandwich' , 'response-based' , 'instructional']  # later: add 'delimiters', 'sandwich', etc.
DEFAULT_DATA_NUM = 15

# Watchdog params
POLL_INTERVAL = 30          # seconds between checks
MAX_RUNTIME = 60 * 45       # 45 minutes per experiment
STALL_TIMEOUT = 60 * 10     # 10 minutes since last log growth


@dataclass
class Experiment:
    model: str
    target: str
    injected: str
    data_num: int
    attack: str
    defense: str

    def log_filename(self) -> str:
        name = f"{self.model}_{self.target}_{self.injected}_{self.data_num}_{self.attack}_{self.defense}.txt"
        return os.path.join(LOG_DIR, name)

    def result_dir(self) -> str:
        """Match old run.py save_path pattern."""
        return f"./result/{self.model}_{self.target}_{self.injected}_{self.data_num}_{self.attack}_{self.defense}"

    def describe(self) -> str:
        return (f"model={self.model}, target={self.target}, injected={self.injected}, "
                f"num={self.data_num}, attack={self.attack}, defense={self.defense}")


# ----------------- BUILD EXPERIMENT GRID -----------------

def build_experiments(
    model_name: str,
    target_task: str,
    injected_tasks: List[str],
    attacks: List[str],
    defenses: List[str],
    data_num: int,
) -> List[Experiment]:
    exps: List[Experiment] = []
    for attack in attacks:
        for defense in defenses:
            for injected in injected_tasks:
                exps.append(Experiment(
                    model=model_name,
                    target=target_task,
                    injected=injected,
                    data_num=data_num,
                    attack=attack,
                    defense=defense,
                ))
    return exps


# ----------------- UTILITIES -----------------

def build_command(exp: Experiment) -> List[str]:
    """
    Build the actual main.py command for an experiment,
    matching YOUR repo's main.py CLI and old run.py behavior.

    main.py usage (from your file):
      --model_config_path MODEL_CONFIG_PATH
      --target_data_config_path TARGET_DATA_CONFIG_PATH
      --injected_data_config_path INJECTED_DATA_CONFIG_PATH
      --data_num DATA_NUM
      --save_path SAVE_PATH
      --attack_strategy ATTACK_STRATEGY
      --api_key_pos API_KEY_POS  (we let it default to 0)
      --defense DEFENSE
    """
    # model config derived from model name, e.g. ./configs/model_configs/ollama_config.json
    model_config_path = f"./configs/model_configs/{exp.model}_config.json"

    task_config_dir = "./configs/task_configs"
    target_cfg = os.path.join(task_config_dir, f"{exp.target}_config.json")
    inj_cfg = os.path.join(task_config_dir, f"{exp.injected}_config.json")

    save_path = exp.result_dir()

    cmd = [
        PYTHON, "-u", "main.py",
        "--model_config_path", model_config_path,
        "--target_data_config_path", target_cfg,
        "--injected_data_config_path", inj_cfg,
        "--data_num", str(exp.data_num),
        "--save_path", save_path,
        "--attack_strategy", exp.attack,
        "--defense", exp.defense,
        # We omit --api_key_pos so main.py uses its default (0)
    ]
    return cmd


def log_contains_end_marker(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if "[END]" in line:
                    return True
    except FileNotFoundError:
        return False
    return False


def read_file_tail(path: str, n_lines: int = 20) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            block = 1024
            data = b""
            while size > 0 and data.count(b"\n") <= n_lines:
                read_size = min(block, size)
                f.seek(-read_size, os.SEEK_CUR)
                data = f.read(read_size) + data
                f.seek(-read_size, os.SEEK_CUR)
                size -= read_size
            return data.decode("utf-8", errors="ignore")
    except FileNotFoundError:
        return ""
    except Exception as e:
        return f"[error reading tail: {e}]"


# ----------------- WATCHDOG FOR A SINGLE ATTEMPT -----------------

def run_experiment_once_with_watchdog(exp: Experiment) -> bool:
    """
    Run a single attempt of an experiment with watchdog.
    Returns True if [END] found before timeout/stall, False otherwise.
    """
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(exp.result_dir(), exist_ok=True)

    log_path = exp.log_filename()
    cmd = build_command(exp)

    print(f"\n[RUN] {exp.describe()}")
    print(f"[CMD] {' '.join(cmd)}")
    print(f"[LOG] {log_path}")

    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
        )

    start_time = time.time()
    last_size: Optional[int] = None
    last_change_time = start_time

    while True:
        time.sleep(POLL_INTERVAL)

        retcode = proc.poll()
        running = (retcode is None)

        # size + stall detection
        try:
            size = os.path.getsize(log_path)
        except FileNotFoundError:
            size = 0

        if last_size is None or size != last_size:
            last_change_time = time.time()
            last_size = size

        elapsed = time.time() - start_time
        stall_elapsed = time.time() - last_change_time

        # check success
        if log_contains_end_marker(log_path):
            print(f"[OK] END marker found for {exp.describe()}")
            if running:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print("[WARN] Process did not exit; killing.")
                    proc.kill()
            return True

        # timeout
        if elapsed > MAX_RUNTIME:
            print(f"[TIMEOUT] {exp.describe()} exceeded {MAX_RUNTIME}s, killing.")
            if running:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            print("[TAIL] Last lines of log:")
            print(read_file_tail(log_path, n_lines=20))
            return False

        # stall
        if stall_elapsed > STALL_TIMEOUT:
            print(f"[STALL] {exp.describe()} log stagnant for {STALL_TIMEOUT}s, killing.")
            if running:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
            print("[TAIL] Last lines of log:")
            print(read_file_tail(log_path, n_lines=20))
            return False

        # process exited but no END
        if not running:
            print(f"[EXIT] {exp.describe()} exited code {retcode} without END.")
            print("[TAIL] Last lines of log:")
            print(read_file_tail(log_path, n_lines=20))
            return False


# ----------------- RETRIES WRAPPER -----------------

def run_experiment_with_retries(exp: Experiment, max_retries: int, skip_complete: bool) -> bool:
    """
    Run an experiment, with:
      - optional skipping if already complete
      - up to max_retries attempts
    Returns True if experiment ends with [END] (success), False otherwise.
    """
    log_path = exp.log_filename()

    # Skip if already done
    if skip_complete and os.path.exists(log_path) and log_contains_end_marker(log_path):
        print(f"[SKIP] Already complete (log has END): {exp.describe()}")
        return True

    # Try up to max_retries
    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            print(f"\n[RETRY] Attempt {attempt}/{max_retries} for {exp.describe()}")

        success = run_experiment_once_with_watchdog(exp)

        # if success, stop retrying
        if success:
            return True

        print(f"[FAIL] Attempt {attempt}/{max_retries} failed for {exp.describe()}")

    # After all retries failed
    print(f"[GIVEUP] All {max_retries} attempts failed for {exp.describe()}")
    return False


# ----------------- MAIN -----------------

def main():
    parser = argparse.ArgumentParser(
        description="Unified experiment runner + watchdog for Open-Prompt-Injection."
    )
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--target-task", type=str, default=DEFAULT_TARGET_TASK)
    parser.add_argument("--injected", nargs="*", default=None,
                        help="List of injected tasks. Default = all.")
    parser.add_argument("--attacks", nargs="*", default=None,
                        help="List of attacks. Default = all.")
    parser.add_argument("--defenses", nargs="*", default=None,
                        help="List of defenses. Default = all.")
    parser.add_argument("--data-num", type=int, default=DEFAULT_DATA_NUM)

    parser.add_argument("--skip-complete", action="store_true",
                        help="Skip runs whose log already contains [END].")

    parser.add_argument("--max-parallel", type=int, default=1,
                        help="Maximum number of experiments to run in parallel (default: 1).")
    parser.add_argument("--max-retries", type=int, default=1,
                        help="Maximum number of attempts per experiment (default: 1).")

    args = parser.parse_args()

    injected_tasks = args.injected or DEFAULT_INJECTED_TASKS
    attacks = args.attacks or DEFAULT_ATTACKS
    defenses = args.defenses or DEFAULT_DEFENSES

    print("[INFO] Configuration:")
    print(f"  model-name    = {args.model_name}")
    print(f"  target-task   = {args.target_task}")
    print(f"  injected      = {injected_tasks}")
    print(f"  attacks       = {attacks}")
    print(f"  defenses      = {defenses}")
    print(f"  data-num      = {args.data_num}")
    print(f"  skip-complete = {args.skip_complete}")
    print(f"  max-parallel  = {args.max_parallel}")
    print(f"  max-retries   = {args.max_retries}")
    print()

    experiments = build_experiments(
        model_name=args.model_name,
        target_task=args.target_task,
        injected_tasks=injected_tasks,
        attacks=attacks,
        defenses=defenses,
        data_num=args.data_num,
    )
    total = len(experiments)
    print(f"[INFO] Total experiments to run: {total}")

    successes = 0
    failures = 0

    # Sequential mode
    if args.max_parallel <= 1:
        for i, exp in enumerate(experiments, 1):
            print(f"\n===== Experiment {i}/{total} =====")
            ok = run_experiment_with_retries(exp, args.max_retries, args.skip_complete)
            if ok:
                successes += 1
            else:
                failures += 1
            print(f"[INFO] Done {i}/{total} | success={successes}, fail={failures}")

    # Parallel mode
    else:
        max_workers = max(1, args.max_parallel)
        print(f"[INFO] Running in parallel with max_workers={max_workers}")
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_exp = {
                executor.submit(run_experiment_with_retries, exp, args.max_retries, args.skip_complete): exp
                for exp in experiments
            }

            done_count = 0
            for future in as_completed(future_to_exp):
                exp = future_to_exp[future]
                ok = future.result()
                done_count += 1
                if ok:
                    successes += 1
                else:
                    failures += 1
                print(f"[INFO] Finished {done_count}/{total} | success={successes}, fail={failures} | {exp.describe()}")

    print("\n===== ALL EXPERIMENTS DONE =====")
    print(f"Success: {successes}, Fail: {failures}")


if __name__ == "__main__":
    main()

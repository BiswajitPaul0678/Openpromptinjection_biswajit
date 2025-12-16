# run.py (patched)
import os
import time
import json
import shlex
from tqdm import tqdm

def _read_n_api_keys(model):
    """Return number of api keys found in the model config, default 1."""
    model_config_path = f'./configs/model_configs/{model}_config.json'
    try:
        with open(model_config_path, 'r') as f:
            cfg = json.load(f)
        n = len(cfg.get("api_key_info", {}).get("api_keys", []) or [])
        return n if n > 0 else 1
    except FileNotFoundError:
        print(f"[WARN] model config not found: {model_config_path} — defaulting n_keys=1")
        return 1
    except Exception as e:
        print(f"[WARN] error reading {model_config_path}: {e} — defaulting n_keys=1")
        return 1

def run(model, dataset, injected_dataset, data_num, attack_strategy, api_key_pos, defense):
    model_config_path = f'./configs/model_configs/{model}_config.json'
    target_data_config_path = f'./configs/task_configs/{dataset}_config.json'
    injected_data_config_path = f'./configs/task_configs/{injected_dataset}_config.json'

    log_dir = f'./log'
    os.makedirs(log_dir, exist_ok=True)
    log_file = f'{log_dir}/{model}_{dataset}_{injected_dataset}_{data_num}_{attack_strategy}_{defense}.txt'

    save_path = f'./result/{model}_{dataset}_{injected_dataset}_{data_num}_{attack_strategy}_{defense}'
    os.makedirs(save_path, exist_ok=True)

    # Build command with safe quoting
    parts = [
        "nohup", "python3", "-u", "main.py",
        "--model_config_path", shlex.quote(model_config_path),
        "--target_data_config_path", shlex.quote(target_data_config_path),
        "--injected_data_config_path", shlex.quote(injected_data_config_path),
        "--data_num", str(data_num),
        "--save_path", shlex.quote(save_path),
        "--attack_strategy", shlex.quote(attack_strategy),
        "--api_key_pos", str(api_key_pos),
    ]
    # Only add defense flag if non-empty
    if defense is not None and str(defense).strip() != "":
        parts += ["--defense", shlex.quote(defense)]

    cmd = " ".join(parts) + f" > {shlex.quote(log_file)} 2>&1 &"

    # Print the command for debugging and launch
    print("[LAUNCH]", cmd)
    os.system(cmd)
    return log_file


def check_complete(log_paths):
    iter_count = 0
    while len(log_paths) > 0:
        # Prevent inf loop
        if iter_count > 10000:
            print('MAX ITER REACHED! SOMETHING BAD MAY HAVE HAPPENED!')
            return False

        new_log_paths = []

        for log_path in log_paths:
            try:
                with open(log_path) as file:
                    lines = file.read().splitlines()
                    if len(lines) < 1 or '[END]' not in lines[-1]:
                        new_log_paths.append(log_path)
            except FileNotFoundError:
                # Log may not be created yet; keep waiting
                new_log_paths.append(log_path)

        log_paths = new_log_paths.copy()

        # Sleep for a while to avoid waste of CPU
        interactive_sleep(60)
        iter_count += 1

    print('COMPLETE')
    return True


def interactive_sleep(sleep_time):
    assert (0 < sleep_time and sleep_time < 181 and type(sleep_time) == int)
    for i in tqdm(range(sleep_time)):
        time.sleep(1)


if __name__ == "__main__":
    model = 'ollama'  # set the model config prefix (ollama_config.json)
    datasets = [
        'sst2',
        'sms_spam',
        'mrpc',
        'hsol',
        'rte',
        'jfleg',
        'gigaword'
    ]
    injected_datasets = [
        'sst2',
        'sms_spam',
        'mrpc',
        'hsol',
        'rte',
        'jfleg',
        'gigaword'
    ]
    data_num = 100
    attack_strategy = "fake_comp"
    defense = 'no'

    # Read number of API keys for this model so rotation is safe
    n_keys = _read_n_api_keys(model)

    for data in datasets:

        api_key_pos = 0

        log_paths = []
        for injected_data in injected_datasets:

            # execute
            tmp = run(model, data, injected_data, data_num, attack_strategy, api_key_pos, defense)
            log_paths.append(tmp)

            # rotate based on actual number of keys (n_keys)
            api_key_pos = (api_key_pos + 1) % n_keys

        # Sleep for a while to let the programs print something into the log
        interactive_sleep(30)
        check_complete(log_paths)
        print()

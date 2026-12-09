"""Run the cache and training stages inside the Trainer-managed process tree."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main(config_path):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    env = os.environ.copy()
    if config['hf_home']:
        env['HF_HOME'] = config['hf_home']
    # -E isolates backend Python imports; -X utf8 supplies UTF-8 explicitly.
    for label, executable in config['stages']:
        print(f'\n=== Fizgig: {label} ===', flush=True)
        argv = [executable[0], '-B', '-X', 'utf8', *executable[1:]]
        if label == 'Training' and env.get('MOSS_KERNEL_TRIAL', '1') == '1':
            pos = next((i for i, a in enumerate(argv) if Path(a).name == 'train.py'), None)
            if pos is not None:
                argv.insert(pos, str(Path(__file__).with_name('moss_trial.py')))
        result = subprocess.run(argv, cwd=config['source'], env=env, stdin=subprocess.DEVNULL)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))

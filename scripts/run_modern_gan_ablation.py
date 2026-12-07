"""CLI da ablação; --no-time-limit retoma uma configuração já congelada."""
import argparse
from pathlib import Path
import json
import sys
from milho_experiment import modern_gan_ablation as runtime


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--no-time-limit', action='store_true')
    parser.add_argument('--out', type=Path, default=runtime.DEFAULT_OUT)
    options, _ = parser.parse_known_args()
    if options.no_time_limit:
        out = options.out.resolve()
        if not (out / 'preflight.json').is_file():
            parser.error('--no-time-limit requires an existing frozen preflight.json')
        frozen = json.loads((out / 'preflight.json').read_text())
        from milho_experiment.ablation_runtime import install_unlimited_runtime
        install_unlimited_runtime(runtime)
        runtime.write(out / 'budget_override.json', {
            'runtime_unlimited': True, 'changed_utc': runtime.utc(),
            'reason': 'User explicitly removed the six-hour time limit',
            'epochs_unchanged': frozen['epochs'], 'architectures_unchanged': frozen['architectures'],
            'service': 'abc-modern-gan-ablation-unlimited.service',
        })
        sys.argv.remove('--no-time-limit')
    runtime.main()

if __name__ == '__main__':
    main()

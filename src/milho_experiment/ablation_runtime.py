"""Operational overrides for a frozen experiment, without changing its recipe.

The archived controller's source hash is part of checkpoint identity. Keep
runtime policy separate so removing a deadline does not invalidate trained GANs.
"""
from pathlib import Path


def install_unlimited_runtime(runtime):
    original_status = runtime.status
    original_report = runtime.report

    def check_deadline(_deadline):
        if runtime.STOP_REQUESTED:
            raise runtime.BudgetExpired('Termination requested; checkpointing unlimited execution')

    def status(out, phase, **values):
        values.pop('deadline_unix', None)
        if phase == 'incomplete_budget':
            phase = 'interrupted'
        return original_status(out, phase, **values, runtime_unlimited=True, time_limit_seconds=None)

    def report(out, complete):
        original_report(out, complete)
        path = Path(out) / 'RELATORIO.md'
        text = path.read_text()
        heading, separator, body = text.partition('\n')
        path.write_text(heading + separator + '\n**Limite de tempo removido a pedido do usuário. '
                        'Épocas, sementes e protocolo de avaliação permanecem os mesmos.**\n' + body)

    runtime.check_deadline = check_deadline
    runtime.status = status
    runtime.report = report

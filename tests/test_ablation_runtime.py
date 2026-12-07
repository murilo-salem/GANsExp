from types import SimpleNamespace
import pytest
from milho_experiment.ablation_runtime import install_unlimited_runtime


def test_unlimited_runtime_ignores_deadlines_but_preserves_stop_and_recipe(tmp_path):
    class Interrupted(RuntimeError):
        pass
    events = []
    def report(out, complete):
        (out / 'RELATORIO.md').write_text('# Results\n\nOriginal results preserved.\n')
    runtime = SimpleNamespace(STOP_REQUESTED=False, BudgetExpired=Interrupted,
                              status=lambda out, phase, **values: events.append((phase, values)),
                              report=report, epochs=250)
    install_unlimited_runtime(runtime)
    runtime.check_deadline(0)
    runtime.status(tmp_path, 'training', deadline_unix=1, epoch=100)
    assert events == [('training', {'epoch':100, 'runtime_unlimited':True, 'time_limit_seconds':None})]
    assert runtime.epochs == 250
    runtime.report(tmp_path, True)
    text = (tmp_path / 'RELATORIO.md').read_text()
    assert 'Limite de tempo removido' in text and 'Original results preserved.' in text
    runtime.STOP_REQUESTED = True
    with pytest.raises(Interrupted):
        runtime.check_deadline(float('inf'))
    runtime.status(tmp_path, 'incomplete_budget', reason='stop')
    assert events[-1][0] == 'interrupted'

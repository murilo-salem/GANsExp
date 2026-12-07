"""Integra e executa a seção R5 corrigida no notebook principal, sem retreinar."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import textwrap

import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'Notebook_GANs.ipynb'


def md(text, cell_id):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()+'\n', id=cell_id)


def code(text, cell_id):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip()+'\n', id=cell_id)


def main():
    current = nbf.read(NOTEBOOK, as_version=4)
    existing = current.metadata.get('abc_parcel131_consolidation')
    if existing:
        backup = ROOT / existing['historical_backup']
        historical = nbf.read(backup, as_version=4)
        original_hash = existing['historical_sha256']
        assert hashlib.sha256(backup.read_bytes()).hexdigest() == original_hash
    else:
        original_bytes = NOTEBOOK.read_bytes()
        original_hash = hashlib.sha256(original_bytes).hexdigest()
        backup = ROOT / 'artifacts/archive/notebooks' / f'Notebook_GANs_antes_parcela131_{original_hash[:12]}.ipynb'
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            assert backup.read_bytes() == original_bytes
        else:
            backup.write_bytes(original_bytes)
        historical = current
    cells = [md('''
        # GAN temporal — resultados consolidados R5 · safra 2023/24

        Esta é a seção atual da reanálise de **biomassa e produtividade**, com
        **24 parcelas, quatro blocos externos e sementes 7/11/23**. A máscara exclui
        **cinco pixels somente do CIrededge real da parcela 131 em R5**.
        Outras parcelas, atributos e imagens sintéticas permanecem preservados.

        **A avaliação testa aumento de dados:** todos os regressores recebem R5 real
        no teste externo. Ela é distinta da previsão antecipada por histórico/fusão
        mantida na seção histórica ao final deste notebook.

        Foram refeitas as regressões e a seleção entre as seis variantes já treinadas,
        a ablação de mapas auxiliares, as tabelas e as figuras 1–7. A reanálise é
        exploratória: a correção foi definida após a inspeção dos erros externos.

        **Como usar:** execute as células em ordem. Por padrão, elas apenas leem e
        verificam o pacote consolidado. Não iniciam treino nem executam as análises
        históricas. Os gráficos e as tabelas já estão incorporados nas saídas salvas.
    ''', 'c131-introduction'), md('''
        ## 1. Origem dos dados e protocolo aplicado

        Fonte única desta seção: `artifacts/runs/2324_parcel131_only/`.
        As figuras vêm de `artifacts/analysis/temporal_visual_comparison/parcela131_corrigida/`.
        A consulta verifica o marcador de conclusão e a política de correção.
    ''', 'c131-source-description'), code('''
        from pathlib import Path
        import hashlib
        import json
        import sys
        import numpy as np
        import pandas as pd
        from IPython.display import display, Markdown, Image
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

        C131_ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
                          if (p / 'pyproject.toml').is_file() and (p / 'src/milho_experiment').is_dir()), None)
        if C131_ROOT is None:
            raise RuntimeError('Abra o notebook dentro do checkout ABC.')
        if str(C131_ROOT / 'src') not in sys.path:
            sys.path.insert(0, str(C131_ROOT / 'src'))
        from milho_experiment.parcel131_correction import POLICY as C131_POLICY
        from milho_experiment.temporal import paired_stratified_bootstrap_delta

        C131_RUN = C131_ROOT / 'artifacts/runs/2324_parcel131_only'
        C131_FIGURES = C131_ROOT / 'artifacts/analysis/temporal_visual_comparison/parcela131_corrigida'
        C131_COMPLETION = json.loads((C131_RUN / 'completion.json').read_text())
        C131_PROTOCOL = json.loads((C131_RUN / 'protocol.json').read_text())
        assert C131_COMPLETION['completed'] and C131_COMPLETION['policy'] == C131_POLICY
        assert C131_PROTOCOL['policy'] == C131_POLICY
        C131_SUMMARY = pd.read_csv(C131_RUN / 'summary_multiscale.csv')
        C131_CHOICES = pd.read_csv(C131_RUN / 'choices_multiscale.csv')
        EXECUTAR_HISTORICO = False  # permite os protocolos antigos somente quando habilitado explicitamente
        REGERAR_PACOTE = False      # reprodução longa opcional, desativada por padrão
        print('Safra: 2023/24 | alvo de imagem: R5 | 24 parcelas | 4 blocos | 3 sementes')
        print('Origem:', C131_RUN)
        print('Máscara exclusiva: parcela 131 / R5 real / CIrededge; demais dados preservados.')
    ''', 'c131-setup'), md('''
        ## 2. Resultados atuais, recalculados das predições externas

        Cada cenário contém as mesmas 24 parcelas em cada semente. Primeiro se toma
        a média das três predições por parcela; depois se calculam R², RMSE e MAE.
        O código confere identificadores, blocos, alvos e concordância com o resumo salvo.
        O resultado de **0,582** da correção geral anterior não pertence a este protocolo.
    ''', 'c131-results-description'), code('''
        C131_PREDICTIONS = pd.read_csv(C131_RUN / 'oof_selected_multiscale.csv')
        assert len(C131_PREDICTIONS) == 432
        assert not C131_PREDICTIONS.duplicated(['target', 'scenario', 'seed', 'fid']).any()
        assert np.isfinite(C131_PREDICTIONS[['y', 'prediction']].to_numpy()).all()
        assert set(C131_PREDICTIONS.target) == {'Biomassa', 'Produtividade'}
        for (target, scenario, seed), group in C131_PREDICTIONS.groupby(['target', 'scenario', 'seed']):
            assert group.fid.nunique() == 24
            assert group.groupby('outer_block').size().to_dict() == {1: 6, 2: 6, 3: 6, 4: 6}
        for target, group in C131_PREDICTIONS.groupby('target'):
            assert group.groupby('fid').y.nunique().eq(1).all()
            assert group.groupby('fid').outer_block.nunique().eq(1).all()
            assert group.groupby(['scenario', 'fid']).seed.nunique().eq(3).all()
        C131_ENSEMBLE = C131_PREDICTIONS.groupby(
            ['target', 'scenario', 'fid', 'outer_block', 'y'], as_index=False).prediction.mean()
        C131_METRICS = pd.DataFrame([
            dict(target=target, scenario=scenario, n=len(group),
                 r2=r2_score(group.y, group.prediction),
                 rmse=np.sqrt(mean_squared_error(group.y, group.prediction)),
                 mae=mean_absolute_error(group.y, group.prediction))
            for (target, scenario), group in C131_ENSEMBLE.groupby(['target', 'scenario'])
        ])
        C131_KEYS = ['target', 'scenario']
        C131_SAVED = C131_SUMMARY[C131_SUMMARY.scenario != 'hybrid_minus_real'].set_index(C131_KEYS)
        C131_CALCULATED = C131_METRICS.set_index(C131_KEYS).loc[C131_SAVED.index]
        np.testing.assert_allclose(C131_CALCULATED[['r2', 'rmse', 'mae']],
                                   C131_SAVED[['r2', 'rmse', 'mae']], rtol=1e-10, atol=1e-8)
        display(C131_METRICS.sort_values(C131_KEYS).reset_index(drop=True))
    ''', 'c131-results'), md('''
        ### Ganho pareado e incerteza

        O contraste é **Real + Sintético − Real**, nas mesmas parcelas.
        O IC95% usa 10.000 reamostragens de parcelas dentro de cada bloco,
        sem retreinar modelos em cada reamostragem e sem incorporar a incerteza
        da busca de arquiteturas. **O intervalo da produtividade inclui zero.**
    ''', 'c131-gain-description'), code('''
        C131_CONTRASTS = []
        for target, group in C131_ENSEMBLE.groupby('target'):
            paired = group.pivot(index=['fid', 'outer_block', 'y'],
                                 columns='scenario', values='prediction').reset_index()
            gain = r2_score(paired.y, paired.augment_hybrid) - r2_score(paired.y, paired.augment_real)
            lo, hi = paired_stratified_bootstrap_delta(
                paired.y, paired.augment_real, paired.augment_hybrid,
                paired.outer_block, n_bootstrap=10_000, seed=2026)
            saved = C131_SUMMARY[(C131_SUMMARY.target == target) &
                                (C131_SUMMARY.scenario == 'hybrid_minus_real')].iloc[0]
            np.testing.assert_allclose([gain, lo, hi], [saved.r2, saved.ci95_low, saved.ci95_high],
                                       rtol=1e-10, atol=1e-10)
            C131_CONTRASTS.append(dict(target=target, delta_r2=gain, ci95_low=lo, ci95_high=hi,
                                       intervalo_inclui_zero=bool(lo <= 0 <= hi)))
        display(pd.DataFrame(C131_CONTRASTS))
    ''', 'c131-gains'), md('''
        ## 3. Diagnóstico e máscara exclusiva da parcela 131

        A parcela 131 é o `fid=131` da safra 2023/24, **bloco 4, Dose_N=50**.
        Na imagem R5, cinco pixels com RedEdge zero passam pelo filtro NDVI.
        Eles elevam a média de CIrededge de aproximadamente **0,485 para 72,893**.
        A máscara é aplicada somente à média desse índice real em R5: as imagens,
        os demais atributos, a parcela 130 e todos os sintéticos permanecem intactos.
    ''', 'c131-mask-description'), code('''
        C131_MASK_INFO = json.loads((C131_RUN / 'mask.json').read_text())
        C131_MASK = np.load(C131_RUN / 'excluded_pixels_R5_real_fid131.npy')
        assert C131_MASK.dtype == np.bool_ and C131_MASK.shape == (256, 256)
        assert int(C131_MASK.sum()) == C131_MASK_INFO['excluded_pixels'] == 5
        assert hashlib.sha256(C131_MASK.tobytes()).hexdigest() == C131_MASK_INFO['mask_sha256']
        assert C131_MASK_INFO['policy'] == C131_POLICY
        display(pd.DataFrame([{
            'fid': 131, 'bloco': 4, 'Dose_N': 50, 'estagio': 'R5',
            'pixels_excluidos': int(C131_MASK.sum()),
            'CIrededge_original': C131_MASK_INFO['old_cire'],
            'CIrededge_corrigido': C131_MASK_INFO['new_cire'],
        }]))
        display(pd.read_csv(C131_RUN / 'parcel131.csv'))
        display(Image(filename=str(C131_ROOT / 'artifacts/analysis/auditoria_parcela131/parcela131_pixels_invalidos.png')))
    ''', 'c131-mask'), md('''
        ## 4. Escolha das variantes e validação

        As regressões foram selecionadas novamente dentro dos folds internos,
        para cada alvo, cenário, semente e variante. A escolha das variantes por
        etapas usa somente os escores internos médios das três sementes.

        O conjunto disponível é **baseline, robust, hinge, LSGAN,
        multiscale_vanilla e multiscale_lsgan**. Biomassa/bloco 1 passa a escolher
        hinge. Não existe checkpoint multiscale_hinge: nessa situação, o executor
        original mantém a variante de escala única. A busca cobre as variantes
        disponíveis e não é apresentada como busca exaustiva de arquiteturas.
    ''', 'c131-selection-description'), code('''
        display(C131_CHOICES)
        display(pd.read_csv(C131_RUN / 'selection_availability.csv'))
        C131_VERIFICATION = json.loads((C131_RUN / 'verification.json').read_text())
        assert C131_VERIFICATION['other_parcels_bit_identical']
        assert C131_VERIFICATION['all_synthetic_vectors_bit_identical']
        assert C131_VERIFICATION['only_changed_coordinate'] == '131_T.CIrededge'
        assert C131_VERIFICATION['excluded_pixels'] == 5
        display(pd.DataFrame([C131_VERIFICATION]))
        # Confere os arquivos do pacote, sem refazer treino ou gravar artefatos.
        C131_INVENTORY = pd.read_csv(C131_RUN / 'artifact_manifest.csv')
        for item in C131_INVENTORY.itertuples():
            path = C131_ROOT / item.path
            assert path.stat().st_size == item.bytes, item.path
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item.sha256, item.path
        print(f'{len(C131_INVENTORY)} arquivos conferidos por tamanho e SHA-256.')
    ''', 'c131-verification'), md('''
        ## 5. Figuras consolidadas 1–7

        Os PNGs exibidos abaixo correspondem aos PDFs e SVGs da mesma pasta.
        Esta seção consulta os artefatos finalizados; não gera imagens com GANs
        ou reconstrói figuras usando caches históricos.
    ''', 'c131-figures-description')]
    figures = [
        ('figura1_temporal', 'Histórico fenológico e geração de R5',
         'V6, V8, V13 e R2 reais, R5 real e R5 sintético. Exemplos das parcelas 1 e 132; variantes selecionadas para biomassa.'),
        ('figura2_reconstrucao', 'Reconstrução espectral de R5',
         'Comparação visual e erro absoluto em Red, RedEdge e NIR para os mesmos exemplos e checkpoints da figura 1.'),
        ('figura3_atributos', 'Concordância dos atributos',
         '24 parcelas, médias de três sementes e variantes selecionadas para biomassa. Os valores extremos sintéticos de CIrededge foram preservados; os eixos symlog permitem visualizá-los. Correlação e MAE são calculados na escala original.'),
        ('figura4_cenarios', 'Cenários de treinamento dos regressores',
         'Real, sintético e real + sintético; teste externo com R5 real em todos os cenários. Biomassa e produtividade são avaliadas separadamente.'),
        ('figura5_ganho', 'Ganho pareado por parcela',
         'Contribuições individuais ao ganho híbrido versus real e IC95% por bootstrap pareado dentro de bloco. O intervalo da produtividade inclui zero.'),
        ('figura6_mapas_auxiliares', 'Ablação dos mapas auxiliares',
         'Experimento separado com ExtraTrees fixo e os mesmos checkpoints/seleções de mapas. A comparação sem/com mapas não é a baseline de seleção de regressores da figura 4. Somente o CIrededge real da parcela 131 foi corrigido; SSIM confere com a origem.'),
        ('figura7_importancia_atributos', 'Importância dos atributos',
         'Importância por permutação no teste externo do regressor real + sintético, com dez permutações por atributo selecionado e fold. É uma medida descritiva, sem interpretação causal.'),
    ]
    for i, (name, title, description) in enumerate(figures, 1):
        cells.extend([
            md(f'### Figura {i} — {title}\n\n{description}', f'c131-figure-{i}-description'),
            code(f"display(Image(filename=str(C131_FIGURES / '{name}.png')))\n", f'c131-figure-{i}'),
        ])
        if i == 6:
            cells.append(code("display(pd.read_csv(C131_RUN / 'glcm_band_gan/summary.csv'))", 'c131-glcm-summary'))
        if i == 7:
            cells.append(code('''
                C131_RECONSTRUCTION = pd.read_csv(C131_FIGURES / 'figura7_reconstrucao_modelos.csv')
                assert len(C131_RECONSTRUCTION) == 24
                assert C131_RECONSTRUCTION.max_prediction_difference.max() < .001
                display(C131_RECONSTRUCTION)
            ''', 'c131-model-reconstruction'))
    cells.extend([
        md('''
            ## 6. Relatório e reprodução opcional

            O relatório registra o escopo, os limites estatísticos e as fontes dos
            resultados. Para repetir a consolidação, habilite `REGERAR_PACOTE` na
            primeira célula e execute a célula de reprodução abaixo. O padrão é
            consulta e verificação, sem novos treinos.
        ''', 'c131-report-description'),
        code("display(Markdown((C131_RUN / 'RELATORIO.md').read_text()))", 'c131-report'),
        code('''
            if REGERAR_PACOTE:
                import os
                import subprocess
                subprocess.run(
                    [sys.executable, str(C131_ROOT / 'scripts/consolidar_correcao_parcela131.py'), 'all'],
                    cwd=C131_ROOT, check=True,
                    env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'},
                )
            else:
                print('Reprodução desativada. O notebook consultou somente o pacote já concluído.')
        ''', 'c131-reproduction'),
        md('''
            # Histórico preservado — execução opcional

            As células seguintes mantêm o conteúdo anterior do notebook, incluindo
            a previsão antecipada por histórico/fusão, horizontes V13/R5 e testes
            controlados anteriores à máscara exclusiva da parcela 131. Seus números
            pertencem aos protocolos originais e não substituem os resultados atuais
            apresentados acima.

            Todas as células de código históricas estão protegidas por
            `if EXECUTAR_HISTORICO:`. Para executá-las, habilite essa variável na
            configuração inicial. O conteúdo original também está preservado em
            uma cópia integral cujo caminho consta nos metadados deste notebook.
        ''', 'c131-history-description'),
    ])
    for i, old in enumerate(historical.cells):
        cell = deepcopy(old)
        cell.id = f'historical-{i:03}'
        cell.metadata['abc_historical_cell'] = True
        cell.metadata['abc_original_source_sha256'] = hashlib.sha256(old.source.encode()).hexdigest()
        if cell.cell_type == 'code':
            cell.source = '# Histórico: habilite EXECUTAR_HISTORICO na configuração inicial.\nif EXECUTAR_HISTORICO:\n' + textwrap.indent(old.source, '    ')
            cell.execution_count = None
            cell.outputs = []
            cell.metadata.setdefault('jupyter', {})['source_hidden'] = True
        cells.append(cell)
    notebook = nbf.v4.new_notebook(cells=cells, metadata=deepcopy(historical.metadata))
    notebook.metadata['abc_parcel131_consolidation'] = {
        'run_id': '2324_parcel131_only', 'season': '2023/24',
        'historical_backup': str(backup.relative_to(ROOT)), 'historical_sha256': original_hash,
        'historical_cells_preserved': len(historical.cells),
        'read_only_by_default': True,
    }
    # Validate all historical bodies before executing the guarded notebook.
    preserved = [c for c in notebook.cells if c.metadata.get('abc_historical_cell')]
    assert len(preserved) == len(historical.cells)
    for old, cell in zip(historical.cells, preserved):
        expected = ('# Histórico: habilite EXECUTAR_HISTORICO na configuração inicial.\nif EXECUTAR_HISTORICO:\n' +
                    textwrap.indent(old.source, '    ')) if old.cell_type == 'code' else old.source
        assert cell.source == expected
    shell = InteractiveShell.instance()
    execution_count = 0
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        execution_count += 1
        with capture_output() as captured:
            result = shell.run_cell(cell.source, store_history=True)
        if result.error_before_exec or result.error_in_exec:
            raise RuntimeError(f'Falha na célula {cell.id}: {captured.stdout}\n{captured.stderr}') from (result.error_before_exec or result.error_in_exec)
        cell.execution_count = execution_count
        cell.outputs = []
        if captured.stdout:
            cell.outputs.append(nbf.v4.new_output('stream', name='stdout', text=captured.stdout))
        if captured.stderr:
            cell.outputs.append(nbf.v4.new_output('stream', name='stderr', text=captured.stderr))
        for output in captured.outputs:
            cell.outputs.append(nbf.v4.new_output('display_data', data=output.data, metadata=output.metadata))
    assert shell.user_ns['EXECUTAR_HISTORICO'] is False
    assert shell.user_ns['REGERAR_PACOTE'] is False
    assert not any(c.outputs for c in preserved if c.cell_type == 'code')
    nbf.validate(notebook)
    nbf.write(notebook, NOTEBOOK)
    check = nbf.read(NOTEBOOK, as_version=4)
    nbf.validate(check)
    print(json.dumps({'notebook': str(NOTEBOOK), 'cells': len(check.cells),
                      'code_cells_executed': execution_count,
                      'historical_cells_preserved': len(preserved),
                      'backup': str(backup), 'bytes': NOTEBOOK.stat().st_size,
                      'error_outputs': sum(o.output_type == 'error' for c in check.cells
                                           if c.cell_type == 'code' for o in c.outputs)}, indent=2))


if __name__ == '__main__':
    main()

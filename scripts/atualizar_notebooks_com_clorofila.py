"""Insert an idempotent, read-only three-target figure section in the notebooks.

Executes each new consultation cell and embeds its display outputs. Existing
cells, including historic outputs, are preserved. No training is invoked.
"""
from pathlib import Path
import base64
import hashlib
import json

import nbformat as nb
import pandas as pd
from IPython.display import Image, Markdown

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'artifacts/analysis/temporal_visual_comparison/com_clorofila'
MARKER = 'gans_com_clorofila_v1'
TITLES = ['Histórico fenológico e geração de R5', 'Reconstrução espectral de R5',
          'Concordância dos atributos', 'Desempenho preditivo', 'Ganho pareado: híbrido − real',
          'Ablação dos mapas auxiliares', 'Importância dos atributos']
NAMES = ['temporal','reconstrucao','atributos','cenarios','ganho','mapas_auxiliares','importancia_atributos']


def code(source, env):
    cell = nb.v4.new_code_cell(source)
    outputs = []
    def display(obj):
        if isinstance(obj, Image):
            data = {'image/png': base64.b64encode(obj.data).decode(), 'text/plain': '<Figura PNG>'}
        elif isinstance(obj, Markdown):
            data = {'text/markdown': obj.data, 'text/plain': obj.data}
        elif isinstance(obj, pd.DataFrame):
            data = {'text/html': obj._repr_html_(), 'text/plain': obj.to_string(index=False)}
        else:
            raise TypeError(type(obj))
        outputs.append(nb.v4.new_output('display_data', data=data, metadata={}))
    env['display'] = display
    exec(compile(source, '<consulta-figuras>', 'exec'), env)
    cell.outputs = outputs
    cell.execution_count = env.setdefault('_count', 0) + 1
    env['_count'] = cell.execution_count
    return cell


def section(seasons):
    env = {'__builtins__': __builtins__}
    cells = [nb.v4.new_markdown_cell('# GANs em R5 — biomassa, produtividade e clorofila\n\n'
             'Pacote atualizado das figuras 1–7, com os resultados finais do retreino de clorofila. '
             'As células apenas consultam e verificam arquivos; não iniciam treinamentos. '
             'Os protocolos e as correções de cada alvo são preservados.\n\n'
             '**2022/23:** 24 unidades para biomassa/produtividade e 23 para clorofila; '
             'dois recortes por unidade bloco+dose. **2023/24:** 24 parcelas por alvo. '
             'Quatro blocos externos e sementes 7/11/23. O teste externo usa R5 real em todos os cenários.\n\n'
             '**Correções exploratórias:** em 2023/24, biomassa/produtividade corrigem CIrededge real '
             'somente na parcela 131; clorofila, nas parcelas 130 e 131. Em 2022/23, a correção '
             'se restringe aos recortes 2, 12 e 13. Na figura 6 de 2022/23, os resultados de mapas '
             'para biomassa/produtividade estão indisponíveis e são identificados nos painéis.')]
    cells.append(code('''from pathlib import Path
import hashlib
import json
import pandas as pd
from IPython.display import display, Markdown, Image
FIG3_ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'pyproject.toml').is_file())
FIG3_BASE = FIG3_ROOT/'artifacts/analysis/temporal_visual_comparison/com_clorofila'
''', env))
    for season in seasons:
        cells.append(nb.v4.new_markdown_cell(f'## Safra {"2023/24" if season == "2324" else "2022/23"} — resultados finais'))
        cells.append(code(f'''FIG3_DIR = FIG3_BASE/'{season}'
FIG3_PROVENANCE = json.loads((FIG3_DIR/'proveniencia.json').read_text())
assert set(FIG3_PROVENANCE['targets']) == {{'Biomassa', 'Produtividade', 'CHL_total'}}
assert FIG3_PROVENANCE['gan_training'] is False
for filename, expected in FIG3_PROVENANCE['outputs'].items():
    assert hashlib.sha256((FIG3_DIR/filename).read_bytes()).hexdigest() == expected, filename
display(pd.read_csv(FIG3_DIR/'resumo_resultados.csv').rename(columns={{'target':'Alvo','scenario':'Cenário'}}))
display(Markdown((FIG3_DIR/'LEIA_ME.md').read_text()))
''', env))
        for i,(title,name) in enumerate(zip(TITLES,NAMES),1):
            cells.append(nb.v4.new_markdown_cell(f'### Figura {i} — {title}'))
            cells.append(code(f"display(Image(filename=str(FIG3_DIR/'PNG'/'figura{i}_{name}.png')))\n",env))
    for cell in cells:
        cell.metadata[MARKER] = True
    return cells


def main():
    for name,seasons in [('Notebook_GANs.ipynb',['2324']),('Notebook_GANs_2223.ipynb',['2223']),
                         ('Notebook_Clorofila_R5_Retreino.ipynb',['2324','2223'])]:
        path = ROOT/name
        notebook = nb.read(path,as_version=4)
        old = [c for c in notebook.cells if not c.metadata.get(MARKER)]
        separator = nb.v4.new_markdown_cell('---\n\n# Pacote anterior preservado\n\n'
                    'As células abaixo mantêm as consultas e figuras anteriores. O pacote atualizado com os três alvos está acima.')
        separator.metadata[MARKER] = True
        notebook.cells = section(seasons) + [separator] + old
        nb.validate(notebook)
        nb.write(notebook,path)
        print('Atualizado e células novas executadas:',path.name,flush=True)


if __name__ == '__main__': main()

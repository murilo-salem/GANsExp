"""Build the consolidated, executable notebook without starting GPU training."""
from pathlib import Path
import nbformat as nb

ROOT=Path(__file__).resolve().parents[1]


def main():
    cells=[]
    def md(text):cells.append(nb.v4.new_markdown_cell(text))
    def code(text):cells.append(nb.v4.new_code_cell(text))
    md('''# Pipeline final — GANs de milho, safras 2022/23 e 2023/24

Ponto de entrada dos experimentos R5 de **biomassa, produtividade e clorofila**,
seleção de variantes/perdas/multiscale, mapas auxiliares e ablações de arquiteturas.
Execute as células em ordem. Os resultados finais, tabelas e figuras em inglês são
exportados com proveniência e um ZIP em `artifacts/reproductions/<RUN_ID>/<MODO>/`.

**Modos:** `consult` verifica os resultados existentes e exporta o pacote;
`recalculate` também reconstrói os 216 regressores principais com os parâmetros
salvos e refaz as figuras/importâncias usando checkpoints existentes, sem novas GANs;
`retrain` refaz treinamento e seleção em um workspace isolado e retomável.
Recálculo não repete a busca de hiperparâmetros; essa busca pertence ao retreino.

**Estado histórico:** a ablação de mapas 2022/23 de biomassa/produtividade está
incompleta; a de quatro geradores está cancelada e não entra em retreinos por padrão.
A seção de arquiteturas registra esses estados e só exporta resultados científicos
com marcador de conclusão. Para incluir os quatro geradores em um novo retreino,
selecione `INCLUIR_QUATRO_GERADORES = True` junto de `MODO = "retrain"`.
''')
    md('''## 1. Configuração

`consult` é o padrão e não inicia treinamentos. Escolha outro `RUN_ID` ao mudar
configuração, código ou protocolo. Em `retrain`, os pesos são novos dentro do
workspace e uma repetição do mesmo identificador retoma etapas compatíveis.

`ENTRADAS = "frozen"` usa cópias dos recortes/cubos congelados que produziram os
resultados históricos. `"raw"`, somente em retreino, refaz ambos a partir de
ortomosaicos e geometrias locais; alterações de preparação podem mudar as métricas.
Nenhum modo baixa dados, instala dependências ou modifica as execuções históricas.
''')
    code('''from pathlib import Path
import sys
from IPython.display import display, Markdown, Image

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p/'pyproject.toml').is_file())
if str(ROOT/'src') not in sys.path:
    sys.path.insert(0, str(ROOT/'src'))
from milho_experiment.final_pipeline import FinalPipeline, Settings

MODO = "consult"                # consult | recalculate | retrain
RUN_ID = "pipeline_final_v1"
SAFRAS = ("2324", "2223")
ENTRADAS = "frozen"              # frozen | raw (somente retrain)
INCLUIR_GANS_MODERNAS = True     # Pix2Pix/AnyIR, 250 épocas, somente 2023/24
INCLUIR_QUATRO_GERADORES = False # experimento cancelado; habilitar para um NOVO retreino
N_JOBS = 4
DISPOSITIVO_FIGURAS = "cpu"

pipeline = FinalPipeline(Settings(
    mode=MODO, run_id=RUN_ID, seasons=SAFRAS, input_policy=ENTRADAS,
    include_modern=INCLUIR_GANS_MODERNAS,
    include_generators=INCLUIR_QUATRO_GERADORES,
    n_jobs=N_JOBS, device=DISPOSITIVO_FIGURAS,
), root=ROOT)
''')
    md('''## 2. Ambiente, entradas e plano de execução

Kernel do ambiente `.venv` do projeto (Python ≥ 3.12). Consulta e recálculo usam
PyTorch/NumPy/pandas/scikit-learn/matplotlib/nbformat. O retreino exige CUDA e,
para arquiteturas, os ambientes isolados existentes `.venv_gan_ablation` e
`.venv_generator_ablation`. Para reconstruí-los, consulte os scripts de setup
referenciados em `docs/MODERN_GAN_ABLATION.md` e `docs/GENERATOR_ABLATION_E2000.md`.

As tarefas demoradas registram progresso em `logs/` e estados em `stages/`.
Depois de uma interrupção, reabra o notebook com o mesmo identificador/configuração.
Checkpoints completos são reutilizados conforme a identidade; os controladores
mais antigos podem reiniciar apenas o modelo interrompido, sem retomada por época.
''')
    code('''display(pipeline.preflight())
display(pipeline.prepare())
print("Saída:", pipeline.out)
print("Workspace:", pipeline.work)
''')
    md('''## 3. Experimentos principais e verificação dos alvos

R5 real no teste dos três cenários; GANs excluem o bloco avaliado. Quatro blocos,
sementes 7/11/23 e validação interna estrita. 2022/23: dois recortes por unidade,
24 unidades para biomassa/produtividade e 23 para clorofila; 2023/24: 24 por alvo.
As predições são conferidas contra as medições de campo, métricas salvas e IC95%
do bootstrap pareado (10.000 reamostragens dentro dos blocos).

Correção exploratória do CIrededge real: em 2023/24, somente parcela 131 para
biomassa/produtividade, e parcelas 130/131 para clorofila; em 2022/23, recortes
2/12/13. Não se altera o protocolo para tornar os números mais próximos.
''')
    code('''MAIN_RESULTS = pipeline.execute("main")
display(MAIN_RESULTS)
''')
    md('''## 4. Ablações de variantes, perdas e multiscale

Pix2Pix básico versus robust; vanilla versus hinge/LSGAN; segunda escala
somente conforme o protocolo de seleção. A seleção usa a média dos escores
internos das três sementes e nunca o R² do bloco externo. São exportadas
as variantes individuais disponíveis e as etapas robust/loss/multiscale.
No retreino, a execução principal já produz esses braços e suas seleções.
''')
    code('''VARIANT_RESULTS = pipeline.execute("variants")
display(VARIANT_RESULTS)
''')
    md('''## 5. Mapas auxiliares: seleção de bandas, GLCMs e índices

Triagem dos mapas somente nos blocos de treinamento. Ablação sem/com mapas
com ExtraTrees fixo, separada da seleção de regressores da seção anterior.
SSIM avalia imagens e R² avalia predição agronômica. Painéis ausentes são
explicitamente identificados; o retreino executa também as etapas faltantes.
''')
    code('''MAP_RESULTS = pipeline.execute("maps")
display(MAP_RESULTS)
''')
    md('''## 6. Ablações de arquiteturas (experimentos independentes de 2023/24)

- GANs modernas: Pix2Pix U-Net e AnyIR-GAN, **250 épocas**, com a configuração
  histórica congelada. Mamba não integrou a comparação final desse protocolo.
- Quatro geradores: U-Net, ResNet-6, Restormer compacto e MambaIRv2 compacto,
  **2.000 épocas**, mesmo PatchGAN e perdas. A execução histórica foi cancelada;
  não é apresentada como concluída e o novo retreino é opcional na configuração.

Biomassa e produtividade são avaliadas nessas ablações; não há resultados de
clorofila para essas arquiteturas. As comparações não misturam épocas, modelos
ou alvos inexistentes. Treinos GPU podem levar horas ou dias.
''')
    code('''ARCHITECTURE_STATUS = pipeline.execute("architectures")
display(ARCHITECTURE_STATUS)
display(pipeline.tables["architecture_metrics"])
display(pipeline.tables["architecture_contrasts"])
''')
    md('''## 7. Figuras 1–7 em inglês e arquivos de apoio

1. Histórico fenológico e R5 gerado, com checkpoint selecionado por alvo.
2. Reconstrução espectral e erros por banda.
3. Concordância de índices e texturas reais/sintéticos.
4. R², RMSE e MAE nos três cenários.
5. Ganho pareado híbrido versus real e IC95%.
6. Ablação dos mapas e SSIM.
7. Importância por permutação do regressor híbrido, dez permutações por atributo.

Cada safra possui `PNG/`, `PDF/`, `SVG/`, CSVs e `proveniencia.json`.
Em consulta, os hashes são verificados antes da cópia; nos demais modos,
as figuras são regeneradas e os regressores da importância são reconstruídos.
''')
    code('''pipeline.execute("figures")
for season in SAFRAS:
    display(Markdown(f"### {'2023/24' if season == '2324' else '2022/23'}"))
    for image_path in sorted((pipeline.figures/season/"PNG").glob("*.png")):
        display(Image(filename=str(image_path)))
''')
    md('''## 8. Exportação final e auditoria

O relatório identifica resultados ausentes/cancelados. `manifest.json` registra
hashes e cobertura científica. O ZIP contém tabelas, relatórios, imagens e logs,
sem pesos/modelos nem cópias dos dados brutos. Um pacote de consulta pode estar
exportado com sucesso e continuar com cobertura científica incompleta.
''')
    code('''pipeline.execute("export")
display(Markdown((pipeline.out/"RELATORIO.md").read_text()))
print("Manifesto:", pipeline.out/"manifest.json")
print("ZIP:", pipeline.out.parent/f"{MODO}_exports.zip")
''')
    md('''## Reprodução no terminal e limites

```bash
.venv/bin/python scripts/run_pipeline_final.py --dry-run
.venv/bin/python scripts/run_pipeline_final.py --mode consult
.venv/bin/python scripts/run_pipeline_final.py --mode recalculate
.venv/bin/python scripts/run_pipeline_final.py --mode retrain --run-id novo_retreino
# Para incluir também o experimento cancelado de quatro geradores:
.venv/bin/python scripts/run_pipeline_final.py --mode retrain --run-id novo_retreino_completo --include-generators
```

Os resultados finais R5 têm o mesmo significado dos protocolos originais:
aumento de dados e teste com R5 real. As correções foram definidas após inspeção
de erros externos; os intervalos são exploratórios e não incorporam a incerteza
da busca de arquiteturas. A execução em GPU não garante igualdade bit a bit.

As trilhas históricas V13/previsão antecipada, buscas de canais e experimentos
hiperespectrais de 2025/26 permanecem fora deste pacote final R5; seus TOMLs e
notebooks históricos continuam preservados. Nitrogênio não integra os alvos
executados deste notebook.
''')
    book=nb.v4.new_notebook(cells=cells,metadata=dict(kernelspec=dict(display_name='Python (ABC .venv)',language='python',name='python3'),
                                                  language_info=dict(name='python',version='3.12')))
    nb.validate(book);nb.write(book,ROOT/'Notebook_Pipeline_Final.ipynb')
    print('Notebook criado:',ROOT/'Notebook_Pipeline_Final.ipynb')


if __name__=='__main__':main()

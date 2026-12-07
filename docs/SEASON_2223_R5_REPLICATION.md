# Replicação do pacote R5 de 23/24 na safra 2022/23

Entrada V8+V11+V18+R2 → R5, com as mesmas bandas Red/RedEdge/NIR,
Pix2Pix U-Net256, PatchGAN, Adam 2e-4, betas 0.5/0.999, batch 4, 2.000 épocas
e sementes 7/11/23. A ablação de U-Net/ResNet/Restormer/Mamba cancelada em
23/24 permanece desabilitada e não integra este pacote.

## Unidade independente e dados

São **24 unidades bloco+dose**, em quatro blocos de seis, representadas por
48 recortes. A GAN treina com os dois recortes; os atributos são extraídos
separadamente e depois promediados por unidade para a regressão. Não se
promediam imagens para criar uma textura artificial. Ambos os recortes ficam
sempre no mesmo fold. A tabela fornece a biomassa de R5 e a produtividade;
estágios anteriores não substituem o alvo R5.

Usam-se os recortes de `2223_stage4_phenology/results` e os cubos históricos
de `band5_2223`, que compartilham normalização por recorte. O preflight verifica
geometria, valores finitos e concordância RRENIR nos cubos de cinco bandas
para todas as imagens do histórico. A banda Green adicional vem do RGB
normalizado, como no protocolo de 23/24; não é reflectância calibrada do sensor
multiespectral. A regra específica de CIrededge da parcela 131 de 23/24 não
é aplicada a 22/23.

A auditoria própria de 22/23 identificou **13 pixels inválidos em R5 real**:
3 no recorte 2, 9 no recorte 12 e 1 no recorte 13. Seguindo o mesmo critério
matemático de 23/24, esses pixels são excluídos apenas da média de CIrededge
real desses recortes. Demais atributos, estágios, imagens e sintéticos são
preservados. Máscaras e valores antes/depois ficam no pacote. O baseline bruto
e seu protocolo foram preservados em `2223_r5_replication_raw_cire_diagnostic`.
Esta correção foi definida após inspeção do erro bruto e auditoria dos
denominadores; a replicação corrigida é reportada como exploratória.

## Análises

- Baseline real, treino sintético e treino híbrido; **teste externo com R5 real
  nos três cenários**. Não representam previsão operacional sem adquirir R5.
- Cross-fitting das imagens sintéticas e seleção estrita dos regressores dentro
  dos blocos de treino. Mantêm-se PLSR, Elastic Net e Extra Trees e sua grade
  original, sem dose como preditor.
- Seleção progressiva da Pix2Pix: baseline versus robust; vanilla/hinge/LSGAN;
  depois a versão multiescala das perdas que vencerem internamente. A seleção
  é refeita por alvo e bloco externo e não consulta o resultado desse bloco.
- Figura 6: seleção interna das bandas GLCM e de até quatro mapas auxiliares,
  seguida da comparação sem/com mapas com Extra Trees fixo. Pesos sem mapas
  são reutilizados somente do baseline compatível de 22/23.
- ΔR² híbrido−real e IC95% por 10.000 reamostragens pareadas de unidades dentro
  de bloco. São intervalos exploratórios condicionais às predições, sem
  retreinamento no bootstrap nem correção de comparações múltiplas.

## Figuras e resultados

O executor gera as figuras **1–7 em PNG, PDF e SVG**: histórico fenológico;
reconstrução espectral; concordância de atributos; real/sintético/híbrido;
ganho pareado; ablação dos mapas; importância por permutação fora do treino.
Figuras 1 e 2 mostram recortes representativos; as comparações agronômicas e
os atributos da figura 3 usam as 24 unidades agregadas. A figura de bandas
GLCM vencedoras também é exportada pela seleção de mapas.

- Execução e relatório: `artifacts/runs/2223_r5_replication/`.
- Figuras: `artifacts/analysis/temporal_visual_comparison/2223_r5_replication/`.
- Notebook independente: `Notebook_GANs_2223.ipynb` (somente consulta).
- `real_baseline_summary.csv` é disponibilizado antes dos treinos longos.
- `summary.csv` e `RELATORIO.md` finais são consolidados com R², RMSE, MAE
  e contrastes depois das predições completas.
- O estado final `complete` exige todas as 432 predições selecionadas e as
  21 figuras, com hashes registrados. Nenhum número ausente é preenchido.

## Execução e acompanhamento

```bash
.venv/bin/python scripts/run_2223_r5_replication.py prepare
.venv/bin/python scripts/run_2223_r5_replication.py real-baseline
.venv/bin/python scripts/run_2223_r5_replication.py all
```

O comando `all` retoma as unidades concluídas, treina e seleciona as variantes,
executa os mapas, gera as figuras e consolida o relatório automaticamente.
Dados e implementação são congelados por hashes; o executor rejeita mistura
de protocolos no mesmo diretório. Pesos e caches de 23/24 são preservados.
Interrupções durante um treino repetem apenas a GAN ainda não concluída;
este protocolo histórico salva pesos ao final de cada modelo.

```bash
install -Dm644 configs/systemd/abc-2223-r5-replication.service ~/.config/systemd/user/abc-2223-r5-replication.service
systemctl --user daemon-reload
systemctl --user enable --now abc-2223-r5-replication.service
journalctl --user -u abc-2223-r5-replication.service -f
```

A fila usa uma trava compartilhada com a fila de ablações. Antes dos treinos,
espera pelo menos 12 GiB livres e utilização inferior a 30%; serviços de
inferência residentes podem coexistir. Não interrompe processos externos.
cuDNN fica desativado nesta GPU devido às falhas nativas já observadas.

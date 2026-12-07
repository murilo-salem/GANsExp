# Ablação de quatro geradores — R5, safra 2023/24

Fila: **Pix2Pix U-Net → ResNet-6 → Restormer compacto → MambaIRv2 compacto**.
Cada braço recebe 2.000 épocas, sementes 7/11/23 e os mesmos 14 subconjuntos
dos quatro blocos: 42 modelos por arquitetura, 168 no total. Não há limite
global de horas nem redução automática de épocas ou exclusão de arquiteturas.

O protocolo mantém entrada V6+V8+V13+R2 RRENIR (12 canais), saída R5 RRENIR
(3 canais), batch 4, recortes 256×256, FP32, Adam 2e-4, betas 0.5/0.999,
PatchGAN único e vanilla adversarial + 100 L1. Transformações espaciais são
pareadas. Todos os modelos são retreinados; caches históricos são preservados.

ResNet usa seis blocos, largura 64 e BatchNorm. Restormer usa dimensão 24,
blocos 2/2/2/2, cabeças 1/2/4/8 e dois blocos de refinamento. Sua saída recebe
tanh, sem soma residual direta dos 12 canais de entrada. Mamba mantém a
configuração compacta existente. Restormer e Mamba são adaptações adversariais
experimentais, não receitas GAN publicadas pelos autores dos backbones.
Fontes e checksums do Restormer ficam em `RESTORMER_UPSTREAM.json` junto ao
código preservado e à licença, em `src/milho_experiment/_vendor/modern_gans/`.

A regressão preserva cross-fitting e seleção interna estrita, 24 parcelas,
quatro blocos externos, produtividade principal e biomassa secundária.
R5 real é usado no teste externo: o experimento mede aumento de dados.
A correção é restrita a CIrededge real da parcela 131. Não inclui AnyIR nem
controle sem discriminador. Contrastam-se cada gerador com U-Net e cada
cenário híbrido com real, usando bootstrap pareado exploratório, sem correção
de comparações múltiplas. O ranking externo é descritivo.

## Ambiente e validação

```bash
.venv/bin/python scripts/setup_generator_ablation.py
.venv_generator_ablation/bin/python -m pytest tests/test_generator_ablation.py tests/test_modern_gan_ablation.py tests/test_ablation_runtime.py tests/test_strict_gan_regression.py -q
.venv_generator_ablation/bin/python scripts/run_generator_ablation.py smoke --out artifacts/runs/2324_generator_ablation_smoke
```

O ambiente isolado preserva o PyTorch do projeto. Instala compilador e headers
CUDA 13.0 compatíveis e compila Mamba somente para sm_120 (RTX 5090).
Duas declarações rsqrt/rsqrtf recebem `__THROW` para compatibilidade com glibc;
o algoritmo de selective scan permanece intacto. Versões, SHA do pacote e
ajustes de build são registrados em `setup/mamba_build_manifest.json`.
Todos os braços usam `PYTORCH_ALLOC_CONF=expandable_segments:True` para reduzir
fragmentação de memória entre batches completos e o último batch menor.

O smoke treina cada arquitetura por uma época nos blocos 1/2/3, gera o bloco
4, verifica o cache e a separação das parcelas, calcula diagnósticos e ajusta
um regressor reduzido para exercitar a predição com atributos sintéticos.
Esses resultados são somente validação técnica, não resultados científicos.
O preflight definitivo verifica shapes, perdas, gradientes, atualização G/D,
memória e tempo com batch 4 e 256×256. Os quatro braços precisam passar.

## Serviço e retomada

```bash
install -Dm644 configs/systemd/abc-generator-ablation-e2000.service ~/.config/systemd/user/abc-generator-ablation-e2000.service
systemctl --user daemon-reload
systemctl --user enable --now abc-generator-ablation-e2000.service
journalctl --user -u abc-generator-ablation-e2000.service -f
```

A fila espera a GPU ficar disponível antes de iniciar e entre unidades de
treino. Processos gráficos de desktop e filhos do próprio controlador não
bloqueiam a fila. Ela não interrompe outros processos; trabalhos externos
iniciados durante um treino são observados na próxima unidade. Uma trava
impede dois controladores desta fila simultaneamente. O serviço de usuário
tem linger habilitado nesta máquina e funciona sem SSH aberto.

Checkpoints a cada 50 épocas e em SIGTERM guardam G/D, otimizadores e RNGs.
Interrupções retomam do último checkpoint consistente, após conferir a
identidade completa. Três falhas por hora suspendem o reinício automático;
consulte logs, corrija a causa e use `systemctl --user reset-failed` seguido
de `systemctl --user start abc-generator-ablation-e2000.service`.

Saídas em `artifacts/runs/2324_generator_ablation_e2000`: `status.json`,
`protocol.json`, `preflight.json`, checkpoints, auditorias de isolamento,
métricas por semente, atributos/texturas, métricas de imagem, custo de treino,
contrastes e relatório. A seção própria de `Notebook_GANs.ipynb` apenas consulta
esses arquivos. Resultados finais exigem `completion.json` e estado `complete`.

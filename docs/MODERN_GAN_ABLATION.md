# Ablação de GANs modernas, limitada a seis horas

**Atualização operacional:** o usuário removeu o limite de tempo. A execução
continua com a configuração congelada de 250 épocas e três sementes, no serviço
`abc-modern-gan-ablation-unlimited.service`, independente do SSH. O registro
`budget_override.json` substitui os prazos operacionais originais; as identidades
dos checkpoints e o protocolo numérico permanecem preservados. Para retomar:
`.venv_gan_ablation/bin/python scripts/run_modern_gan_ablation.py run --no-time-limit`.

Execução independente `2324_modern_gan_ablation_6h`, safra 2023/24, R5,
produtividade principal e biomassa secundária. Os três braços propostos são
Pix2Pix U-Net/PatchGAN, AnyIR temporal/PatchGAN e MambaIRv2 compacto/PatchGAN.
As duas últimas são adaptações experimentais adversariais, não modelos GAN
publicados pelos autores dos backbones. Não há braço sem discriminador.

## Protocolo

São as mesmas 24 parcelas, quatro blocos externos e três sementes (7/11/23).
Cada arquitetura usa os 14 subconjuntos de blocos de tamanho 1/2/3, treinados
independentemente em cada semente. A regressão usa cross-fitting e validação
interna estrita; dados de validação não podem participar dos treinos upstream.
Todos os cenários testam com R5 real. A correção é exclusivamente
`131_T.CIrededge`, preservando os cinco pixels identificados fora da média do
índice real, sem alterar imagens, outras parcelas ou sintéticos.

Treino FP32, batch 4, entrada temporal de 12 canais e saída RRENIR de três
canais, Adam 2e-4, betas 0.5/0.999, vanilla adversarial + 100 L1. As mesmas
transformações espaciais pareadas são usadas nos três braços. Os geradores
modernos não transferem médias RGB nem somas residuais de 12 canais para três.

AnyIR usa dim=28, blocos 3/5/5/7 e quatro blocos de refinamento. MambaIRv2 usa
embed_dim=48, quatro grupos com dois blocos, janela 16 e estado 8. As fontes
oficiais e commits estão em `src/milho_experiment/_vendor/modern_gans/UPSTREAM.json`.
O AnyIR foi obtido de https://github.com/Amazingren/AnyIR e o MambaIRv2 de
https://github.com/csguoh/MambaIR; o arquivo original de cada um é preservado.

## Orçamento e falhas

O executor congela épocas antes de observar métricas externas. Mede passos
G/D completos, com batch 4 e 256×256, aplica margem de 30% e escolhe o maior
valor comum de 2000/1500/1000/750/500/250 que comporte o desenho completo.
O Pix2Pix anterior só é reutilizado em 2000 épocas, após conferir imagens,
tabela e configuração. Com menos épocas, também o controle é retreinado.

Preflight de cada arquitetura tem timeout de três minutos; instalação opcional
de Mamba tem timeout de 20 minutos. Mamba indisponível ou incompatível com o
orçamento é excluído antes da avaliação externa, com motivo e logs registrados.
O mínimo é Pix2Pix versus AnyIR; se esse desenho não couber, o executor falha
explicitamente, sem diminuir o número de parcelas, folds ou sementes.

O treino tem até 4h30, reservando 70 minutos para avaliação e exportação; o
prazo global é de seis horas a partir da primeira execução. Checkpoints incluem
gerador, discriminador, otimizadores e estados RNG de CPU/CUDA, shuffle e
augmentação. Uma retomada usa o prazo original e não reinicia o orçamento.
Uma execução interrompida não apresenta ranking de folds incompletos.

## Reprodução e acompanhamento

```bash
.venv/bin/python scripts/setup_modern_gan_environment.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_gan_ablation/bin/python scripts/run_modern_gan_ablation.py run
```

O ambiente isolado reutiliza os pacotes-base do projeto por `.pth`; as
dependências novas não substituem o PyTorch existente. O teste de Mamba pode
falhar conforme a combinação compilador/headers/PyTorch; isso não bloqueia AnyIR.

`status.json` contém a fase e o último progresso, `preflight.json` registra as
arquiteturas elegíveis e épocas, e `protocol.json` fixa hashes, versões e prazo.
As seleções internas e auditorias ficam em `regression/`; checkpoints e
atributos, em `models/`. `summary.csv`, `contrasts.csv`, diagnósticos de imagem,
custos e figuras só são tratados como resultados finais com estado `complete`.
O `Notebook_GANs.ipynb` recebe uma seção de consulta de status e resultados,
sem iniciar treino ao executar suas células.

Os resultados anteriores de R² híbrido 0,563526 (Pix2Pix fixo) e 0,544236
(seleção por bloco) são referências distintas. Em treino reduzido, a comparação
principal é com o controle de épocas equivalentes. Os contrastes bootstrap
de 10.000 reamostragens são exploratórios e não corrigem comparações múltiplas.

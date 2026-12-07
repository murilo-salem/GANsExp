# Ablação da Pix2Pix temporal R5

O experimento usa a entrada RRENIR `V6 + V8 + V13 + R2`, alvo de imagem R5,
U-Net 256, batch 4, 2.000 épocas, Adam `2e-4`, sementes 7/11/23 e os mesmos
24 pares divididos em quatro blocos. O treino padrão permanece BCE vanilla,
PatchGAN único e `100 × L1`. A execução estrita existente serve de referência.

## Braços e ordem de execução

1. `robust`: vanilla + DiffAugment espacial + `10 × feature matching` + `100 × L1`.
2. `hinge` e `lsgan`: mantêm DiffAugment, feature matching e o PatchGAN único;
   apenas a perda adversarial muda. Vanilla é representada por `robust`.
3. `multiscale_{vanilla,hinge,lsgan}`: somente as perdas vencedoras na etapa 2
   recebem um segundo PatchGAN sobre o par reduzido à metade. As perdas dos
   discriminadores e os feature matchings são promediados entre escalas.

DiffAugment aplica deslocamento espacial de até 5% e uma pequena região
ocultada, com parâmetros idênticos para todos os canais de entrada e saída de
cada par real ou sintético. A operação é aplicada às entradas dos
discriminadores nos passos de D e G. A perda L1 compara R5 real e gerado sem
esse aumento. Não há alteração cromática das bandas espectrais.

Executar, em ordem, na raiz do projeto:

```bash
.venv/bin/python scripts/run_pix2pix_ablation.py robust
.venv/bin/python scripts/run_pix2pix_ablation.py loss
.venv/bin/python scripts/run_pix2pix_ablation.py multiscale
```

Para executar as três etapas automaticamente após o treino atual de GLCM:

```bash
.venv/bin/python -u scripts/run_pix2pix_ablation.py all \
  --wait-for-service abc-glcm-band-gan.service
```

Cada comando é retomável: modelos completos são reutilizados somente quando
seu manifesto e checkpoint têm a mesma configuração, semente e conjunto de
parcelas. As imagens sintéticas treinadas para biomassa são reutilizadas no
braço de produtividade, que ajusta seus próprios regressores. Uma interrupção
antes da gravação final de uma GAN requer repetir apenas aquele modelo.

## Escolha e interpretação

Para cada alvo agronômico e bloco externo, a escolha é feita pela média do
`inner_r2` estrito das três sementes para `augment_hybrid`. Na etapa 1 são
comparados Pix2Pix original e `robust`; se a original vencer, ela permanece
para esse bloco. Na etapa 2, o braço robusto compete com hinge e LSGAN. Na
etapa 3, a perda vencedora compete com sua versão multiescala. Empates ficam
com a variante anterior. Essa escolha consulta apenas os três blocos de
treinamento do fold externo. A predição do quarto bloco entra no resultado
apenas após a escolha.

`choices_*.csv` registra a variante escolhida por alvo e bloco;
`oof_selected_*.csv` guarda as predições externas por semente;
`summary_*.csv` contém R², RMSE, MAE e o contraste pareado de R² entre
`augment_hybrid` e `augment_real`. Cada cache de GAN também guarda métricas
de imagem (`image_*.csv`: L1 mascarado, SSIM, ângulo espectral e erro GLCM),
atributos tabulares reais/sintéticos (`attributes_*.csv`) e perdas por época
(`training_*.csv`). As 12 GANs que excluem o bloco externo são reunidas em
`image_metrics_external.csv`, `attribute_agreement_external.csv` e
`training_cost_external.csv`. O checkpoint registra duração e identidades de
treino.

O teste externo dos regressores usa R5 **real** em todos os cenários. Assim,
os R² medem o valor das imagens sintéticas como aumento de dados, e não a
qualidade de uma previsão operacional sem adquirir R5. SSIM, ângulo espectral
e concordância dos atributos avaliam separadamente a imagem gerada.

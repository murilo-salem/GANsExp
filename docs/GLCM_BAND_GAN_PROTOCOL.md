# Seleção de banda GLCM para a GAN temporal R5

O experimento usa 24 parcelas de 2023/24 em quatro blocos externos. Para cada
descritor Haralick, gera mapas locais 5×5 com oito níveis nas bandas NIR,
RedEdge, Red e Green dos estádios V6, V8, V13 e R2. O verde provém do produto
RGB do cubo de cinco bandas; as outras regiões vêm do sensor RRENIR. A saída
da GAN continua R5 com Red/RedEdge/NIR.

Em cada fold externo, os três blocos de treino alimentam GroupKFold(3). O ganho
de R² de um ExtraTrees fixo (100 árvores, folha mínima 2) escolhe uma banda
para cada um dos 18 descritores. Depois, os 18 vencedores competem com NDVI,
NDRE, CIrededge, SAVI e EVI2 em seleção progressiva de até quatro auxiliares.
Nenhum alvo ou imagem R5 do bloco externo participa da seleção. A escolha é
específica para Biomassa e Produtividade. Os mapas selecionados são
normalizados por percentis 2–98 da própria imagem antes de entrar na GAN.

O executor compara `sem_mapas` e `com_mapas` com a mesma Pix2Pix U-Net256,
PatchGAN, perdas adversarial e L1×100, Adam 2e-4, batch 4, 2.000 épocas e
sementes 7/11/23. As imagens sintéticas usadas no treinamento agronômico são
geradas por cross-fitting entre blocos; o teste usa R5 real. O regressor da
comparação é ExtraTrees fixo (300 árvores, folha mínima 4). SSIM local (janela
11×11), erro espectral e predições são guardados por parcela. O executor é
retomável por unidade alvo/bloco/braço/semente e valida identidades de treino
dos checkpoints antes de reutilizá-los.

```bash
python scripts/select_glcm_band_maps.py prepare
python scripts/select_glcm_band_maps.py rank
python scripts/run_glcm_band_gan.py
python scripts/figura6_ablação_mapas_auxiliares.py \
  --input artifacts/runs/2324_glcm_band_gan/results/figure6_data.csv
```

Os arquivos `band_scores.csv`, `attribute_ranking.csv` e
`glcm_banda_vencedora.png` saem em
`artifacts/runs/2324_glcm_band_selection/results/`. O treino longo salva
checkpoints e progresso em `artifacts/runs/2324_glcm_band_gan/results/`.

Neste equipamento, cuDNN causou falhas nativas durante o treino; o executor
desativa cuDNN na GPU. Um teste de 100 épocas com kernels CUDA sem cuDNN
concluiu. Não interpretar seleção interna como ganho externo. O resultado
agronômico final só existe após todas as predições externas terminarem.

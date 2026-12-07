# Atributos dos regressores — Pix2Pix padrão, safra 22/23

Modelos concluídos de 2.000 épocas e três sementes. Seleção reconstruída dos caches e hiperparâmetros registrados, sem novo treino de GAN. As 72 reconstruções precisam reproduzir as predições externas.
Frequência de seleção: presença entre os atributos retidos em 12 modelos por alvo/cenário. Importância: aumento de MSE externo por permutação, normalizado pela variância global do alvo. Os atributos correlacionados compartilham informação; esta análise é descritiva e não mede causalidade.
GLCMs são calculadas sobre NIR; o prefixo glcmw7 identifica descritores de janela local 7×7.

## Treinamento Real

| Alvo | Atributo | Selecionado | Queda média de R² |
|---|---|---:|---:|
| Biomassa | spec_p10 | 12/12 | 0.0675 |
| Biomassa | NDRE | 12/12 | 0.0560 |
| Biomassa | NDVI | 12/12 | 0.0559 |
| Biomassa | CIrededge | 12/12 | 0.0550 |
| Biomassa | SAVI | 12/12 | 0.0517 |
| Biomassa | spec_mean | 3/12 | 0.0165 |
| Biomassa | n_veg_pixels | 3/12 | 0.0056 |
| Biomassa | glcm_sum_average | 3/12 | -0.0069 |
| Produtividade | spec_mean | 8/12 | 0.7551 |
| Produtividade | spec_p10 | 12/12 | 0.4398 |
| Produtividade | glcm_sum_average | 5/12 | 0.3502 |
| Produtividade | NDVI | 12/12 | 0.2513 |
| Produtividade | NDRE | 12/12 | 0.1070 |
| Produtividade | SAVI | 9/12 | 0.1036 |
| Produtividade | CIrededge | 12/12 | 0.0941 |
| Produtividade | glcm_cluster_shade | 3/12 | 0.0491 |

## Treinamento Sintético

| Alvo | Atributo | Selecionado | Queda média de R² |
|---|---|---:|---:|
| Biomassa | NDRE | 12/12 | 0.2440 |
| Biomassa | CIrededge | 12/12 | 0.1620 |
| Biomassa | SAVI | 8/12 | 0.0572 |
| Biomassa | spec_p10 | 6/12 | 0.0420 |
| Biomassa | NDVI | 6/12 | 0.0365 |
| Produtividade | glcm_sum_variance | 4/12 | 0.4733 |
| Produtividade | glcm_sum_average | 4/12 | 0.3545 |
| Produtividade | NDRE | 12/12 | 0.3121 |
| Produtividade | CIrededge | 12/12 | 0.3102 |
| Produtividade | NDVI | 9/12 | 0.1295 |
| Produtividade | spec_p10 | 8/12 | 0.1183 |
| Produtividade | SAVI | 10/12 | 0.0381 |
| Produtividade | spec_mean | 1/12 | 0.0092 |

## Treinamento Real + sintético

| Alvo | Atributo | Selecionado | Queda média de R² |
|---|---|---:|---:|
| Biomassa | NDRE | 12/12 | 1.0735 |
| Biomassa | CIrededge | 10/12 | 0.3917 |
| Biomassa | NDVI | 11/12 | 0.1057 |
| Biomassa | SAVI | 10/12 | 0.0731 |
| Biomassa | spec_mean | 5/12 | 0.0250 |
| Biomassa | spec_p10 | 3/12 | 0.0017 |
| Biomassa | glcm_sum_variance | 1/12 | 0.0009 |
| Biomassa | n_veg_pixels | 1/12 | -0.0005 |
| Produtividade | NDRE | 12/12 | 0.2463 |
| Produtividade | CIrededge | 12/12 | 0.2003 |
| Produtividade | NDVI | 9/12 | 0.0785 |
| Produtividade | SAVI | 9/12 | 0.0689 |
| Produtividade | spec_mean | 6/12 | 0.0288 |
| Produtividade | glcm_cluster_shade | 2/12 | 0.0108 |
| Produtividade | spec_p10 | 1/12 | 0.0009 |
| Produtividade | glcm_sum_entropy | 1/12 | 0.0004 |

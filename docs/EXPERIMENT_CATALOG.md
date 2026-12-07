# Catálogo de experimentos

| ID | Safra | Objetivo | Estado | Fonte de verdade |
|---|---|---|---|---|
| `2223_r5_replication` | 22/23 | Replicação R5 do pacote 23/24: real/sintético/híbrido, variantes Pix2Pix, mapas e figuras 1–7; 48 recortes agregados em 24 unidades bloco+dose | execução iniciada; resultados finais somente com `completion.json` | `artifacts/runs/2223_r5_replication/` |
| `2324_modern_gan_ablation_6h` | 23/24 | GANs pareadas com geradores modernos; produtividade principal, biomassa secundária; máscara exclusiva de fid=131/R5 real | executor com limite de 6h; épocas e disponibilidade em `preflight.json`; resultados finais somente com `completion.json` | `artifacts/runs/2324_modern_gan_ablation_6h/` |
| `2324_parcel131_only` | 23/24 | Correção exclusiva de CIrededge real de fid=131/R5; regressão estrita, seleção entre seis variantes treinadas, ablação de mapas e figuras | reanálise exploratória; produtividade híbrida R²=0,544, baseline=0,443; IC95% do ganho inclui zero | `artifacts/runs/2324_parcel131_only/` |
| `multisafra` | 22/23 + 23/24 | Biomassa/Produtividade RS | oficial | `artifacts/archive/legacy/pipeline/multisafra/` |
| `gan_2324_cv` | 23/24 | Projeção V→R por GAN | proof-of-mechanism | `artifacts/archive/legacy/pipeline/stage8_2324_gancv_produtividade/` |
| `gan_fusion_2324` | 23/24 | Produtividade com GAN por fold | diagnóstico robusto | `artifacts/archive/legacy/pipeline/stage8_2324_ganfusion_cv/` |
| `gan_2526` | 25/26 | V10/V13→R1 e CHL | proof-of-mechanism | `artifacts/archive/legacy/pipeline/stage8_2526/` |
| `rgb_texture_tensors` | 22/23 + 25/26 | Tensor RGB + índices + GLCM por estágio | reprodutível | `artifacts/runs/rgb_texture_tensors/` |
| `rfinal_2324` | 22/23→23/24 | Transferência R2→R5 para biomassa | resultado negativo | `artifacts/runs/2324_rfinal_forecast/` |
| `residual_gan_2324` | 22/23→23/24 | GAN residual R2→R5 orientada à biomassa | resultado negativo; reavaliação OOF pendente | `artifacts/runs/2324_residual_gan/` |
| `gan_architecture_search` | 22/23→23/24 | Busca registrada de arquiteturas R2→R5 | preparado; sem treinos | `artifacts/runs/gan_architecture_search/` |
| `gan_attr_search_biomassa` | 23/24 | Número/composição de canais condicionais da GAN por R² biomassa | busca concluída; melhor = 2 canais (chl+NDVI), R²=0.716 | `artifacts/runs/2324_attr_search_biomassa/` |
| `gan_attr_search_produtividade` | 23/24 | Número/composição de canais condicionais da GAN por R² produtividade | busca concluída; melhor = 5 canais, R²=0.735 | `artifacts/runs/2324_attr_search_produtividade/` |
| `2324_temporal_gan_value` | 23/24 | GAN temporal V6+V8→V13 e V6+V8+V13+R2→R5; aumento, fusão e cenário combinado | implementado; execução confirmatória pendente | `artifacts/runs/2324_temporal_gan_value/` |
| `2324_temporal_gan_value_all_features` | 23/24 | Produtividade por histórico real + R5 sintético; busca em todos os 38 índices/GLCM RRENIR | implementado; novo treino pendente; não herda o R² da busca anterior | `artifacts/runs/2324_temporal_gan_value_all_features/` |
| `2324_temporal_gan_loss_ablation` | 23/24 | Ablação aninhada de L1, índices/textura, adversarial, feature matching e gradientes para R5 | implementado; execução pendente | `artifacts/runs/2324_temporal_gan_loss_ablation/` |

Para um novo experimento, criar um TOML em `configs/`, executar via `scripts/abc_run.py` e registrar
o novo `run-id` nesta tabela com a unidade de validação e cenário de preditores.

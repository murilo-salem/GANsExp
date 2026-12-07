# Reanálise R5 — máscara exclusiva da parcela 131

Este é o pacote consolidado da correção solicitada. Mantém as 24 parcelas e exclui cinco pixels somente da média de CIrededge real da parcela 131, em R5. A parcela 130, todas as imagens sintéticas, os demais atributos e as imagens de entrada permanecem intactos.

| Alvo | Cenário | R² | RMSE | MAE |
|---|---|---:|---:|---:|
| Biomassa | Real | 0.438882 | 3733.20 | 3017.61 |
| Biomassa | Sintético | 0.380047 | 3924.04 | 3275.99 |
| Biomassa | Real + sintético | 0.559052 | 3309.38 | 2598.72 |
| Produtividade | Real | 0.443247 | 1492.21 | 1214.63 |
| Produtividade | Sintético | 0.465475 | 1462.12 | 1202.06 |
| Produtividade | Real + sintético | 0.544236 | 1350.11 | 1080.81 |

Ganho pareado de Real + Sintético versus Real:

- Biomassa: ΔR² = +0.120170; IC95% [+0.019543; +0.292438].
- Produtividade: ΔR² = +0.100990; IC95% [-0.000936; +0.202552].

O intervalo de produtividade inclui zero: não demonstra ganho conclusivo neste protocolo. Os intervalos usam 10.000 reamostragens pareadas dentro de bloco, sem retreinamento. A reanálise é exploratória porque a correção foi definida após examinar erros externos. Não equivale a uma previsão operacional sem adquirir R5: o teste dos regressores usa R5 real em todos os cenários.

## O que foi refeito

- 504 caches de atributos verificados; 252 contêm a coordenada real de fid=131 corrigida. Cada valor fora dessa coordenada coincide exatamente com a origem.
- 432 seleções de regressor (duas tarefas, seis variantes, três cenários, quatro blocos e três sementes), com a grade original e isolamento estrito dos folds internos.
- Seleção de variantes por etapas usando apenas escores internos médios das três sementes. Os 24 testes externos de cada alvo entram somente após a escolha.
- Ablação sem/com mapas auxiliares: 48 unidades, 288 predições, mesmo ExtraTrees fixo e mesmos checkpoints/seleções de mapas. SSIM confere com a origem; os mapas dependem somente de V6/V8/V13/R2, que não mudaram.
- Sete figuras com PNG, PDF vetorial e SVG, dados de suporte e importância por permutação recalculada. As 24 reconstruções dos regressores da figura 7 coincidem com as novas predições.

Na figura 3, CIrededge conserva valores extremos de imagens sintéticas, sem removê-los ou corrigi-los fora do escopo autorizado. Os eixos symlog permitem visualizar todos os pontos; correlação e MAE continuam calculados na escala original. A máscara exclusiva da parcela 131 não resolve esses outros extremos.

## Limite da busca de variantes

O conjunto treinado reutilizado é baseline, robust, hinge, LSGAN, multiscale_vanilla e multiscale_lsgan. Não foi treinada uma nova arquitetura nesta consolidação. O executor original admite a ausência de uma variante multiescala, mantendo a vencedora de escala única nesse caso. Após a correção, biomassa/bloco 1 escolhe hinge; não há checkpoint multiscale_hinge para comparar. Isso está registrado em `selection_availability.csv`. Os resultados de seleção valem para as variantes disponíveis; não constituem uma busca exaustiva de arquiteturas.

## Dependências e versões

Os pesos GAN foram reutilizados: nem entradas RRENIR, nem alvos de imagem, nem canais auxiliares mudaram. As únicas máscaras novas estão no arquivo `excluded_pixels_R5_real_fid131.npy`. Não se reutilizou o resultado anterior de correção geral (R² de produtividade híbrida 0,582): aquele protocolo também corrigia outras parcelas e sintéticos.

Esta pasta e `artifacts/analysis/temporal_visual_comparison/parcela131_corrigida/` são as fontes desta reanálise. Experimentos anteriores, relatórios antigos, o notebook original e os PDFs fornecidos permanecem históricos e não foram sobrescritos. Os resultados pooled, outras safras, buscas temporais antigas e manuscritos recebidos não devem ser apresentados como recalculados por esta execução. A nova política é explícita no módulo `parcel131_correction.py`; o extrator padrão de outros experimentos permanece preservado.

## Reprodução

Na raiz do repositório: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/consolidar_correcao_parcela131.py all`.

As etapas prepare/regress/assemble/glcm/figures/finalize também podem ser executadas separadamente. O notebook `Notebook_Correcao_Parcela131.ipynb` abre as tabelas e as sete figuras deste pacote. `verification.json`, `cache_inventory.csv`, `input_verification.json`, `mask.json` e `artifact_manifest.csv` documentam o escopo e a proveniência.

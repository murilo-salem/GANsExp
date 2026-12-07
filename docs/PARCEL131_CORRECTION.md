# Correção exclusiva da parcela 131 em R5

Esta política é explícita e optativa: o extrator genérico de outros experimentos
não foi alterado. Ela exclui cinco pixels apenas da média de `CIrededge` real
da parcela `fid=131`, safra 2023/24, estágio R5, bloco 4, Dose_N=50.

A máscara considera inválido o denominador RedEdge não positivo/não finito,
ou NIR/índice não finito, entre os pixels já selecionados pelo filtro NDVI.
As imagens são preservadas. Não há máscara nova para a parcela 130, para
outros estágios, para outros atributos ou para qualquer imagem sintética.

## Resultados da execução

| Alvo | Real | Real + sintético | ΔR² | IC95% do ganho |
|---|---:|---:|---:|---|
| Biomassa | 0,439 | 0,559 | +0,120 | [0,020; 0,292] |
| Produtividade | 0,443 | 0,544 | +0,101 | [−0,001; 0,203] |

São resultados exploratórios com 24 parcelas, quatro blocos externos e três
sementes. A seleção dos regressores e das variantes usa os folds internos
estritos. Os intervalos condicionam às predições e reamostram parcelas dentro
de bloco; não incorporam retreinamento nem seleção de arquiteturas.
O intervalo de produtividade inclui zero.

## Dependências regeneradas

1. Caches das seis variantes previamente treinadas, para ambos os alvos.
2. Seleção dos regressores, predições externas e métricas de cada variante.
3. Seleção por etapas das variantes existentes e contrastes pareados.
4. Ablação sem/com mapas auxiliares, reutilizando pesos e ranking dos mapas.
5. Figuras 1–7, tabelas, dados por semente e importância por permutação.
6. Relatório, inventário com hashes, verificações e notebook separado.

Os inputs das GANs, suas imagens-alvo e seus canais auxiliares permanecem
iguais. A seleção de mapas usa somente os estágios anteriores a R5. Por isso,
não se retreinam as GANs nem se recalcula o ranking dos mapas nesta política.

Há checkpoints de baseline, robust, hinge, LSGAN, multiscale_vanilla e
multiscale_lsgan. Biomassa/bloco 1 passa a escolher hinge; multiscale_hinge não
foi treinada. O executor original mantém a variante de escala única quando
sua contraparte multiescala não está disponível. Essa disponibilidade é
registrada: não se atribui resultado a um modelo ausente, nem se apresenta a
seleção como busca exaustiva de arquiteturas.

## Fontes atuais e históricas

- Resultados: `artifacts/runs/2324_parcel131_only/`.
- Figuras: `artifacts/analysis/temporal_visual_comparison/parcela131_corrigida/`.
- Notebook: `Notebook_Correcao_Parcela131.ipynb`.
- Implementação: `src/milho_experiment/parcel131_correction.py`.
- Executor: `scripts/consolidar_correcao_parcela131.py`.

A reavaliação anterior, `2324_productivity_valid_cire`, aplicava uma regra geral
também a outras parcelas e sintéticos. Seu R² híbrido de 0,582 não pertence a
este protocolo. Os experimentos, figuras, notebook e PDFs originais permanecem
históricos e preservados. Outras safras e experimentos antigos não são
substituídos por estes resultados.

## Reprodução

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/consolidar_correcao_parcela131.py all
```

O executor é retomável e admite as etapas `prepare`, `regress`, `assemble`,
`glcm`, `figures` e `finalize`. Somente depois das verificações finais é gravado
o marcador de conclusão do pacote.

# Teste da regressão com isolamento interno da GAN

Experimento completo: Biomassa em R5, modo rs_puro, 24 parcelas em quatro blocos externos, sementes 7, 11 e 23, 2.000 épocas por GAN. Canais RRENIR fixados antes do teste; essa configuração coincide com todos os folds históricos de Biomassa em R5. Não foi repetida a seleção de canais e não foram testados os demais alvos/horizontes.

## Métricas externas

| Método | Cenário | R² | RMSE | MAE |
|---|---|---:|---:|---:|
| Antigo · 2.000 épocas | Real + sintético | 0.603519 | 3138.086 | 2394.965 |
| Antigo · 2.000 épocas | Real | 0.454995 | 3679.203 | 2986.536 |
| Antigo · 2.000 épocas | Sintético | 0.517304 | 3462.505 | 2698.469 |
| Corrigido · 2.000 épocas | Real + sintético | 0.603962 | 3136.331 | 2466.909 |
| Corrigido · 2.000 épocas | Real | 0.454995 | 3679.203 | 2986.536 |
| Corrigido · 2.000 épocas | Sintético | 0.390581 | 3890.556 | 3239.180 |
| Histórico · 200 épocas | Real + sintético | 0.560371 | 3304.429 | 2589.493 |
| Histórico · 200 épocas | Real | 0.454995 | 3679.203 | 2986.536 |
| Histórico · 200 épocas | Sintético | 0.346082 | 4030.093 | 3348.195 |

O braço antigo e o corrigido a 2.000 épocas usam exatamente os mesmos pesos, atributos externos, sementes e grades de regressão. A correção altera apenas os atributos fornecidos à seleção interna: as GANs são ajustadas sem o bloco interno de validação, inclusive as GANs que produzem os exemplos sintéticos de treino. As versões real e sintética da mesma parcela permanecem no mesmo grupo.

## Contrastes pareados

| Contraste | Cenário/método | ΔR² | IC95% |
|---|---|---:|---|
| hybrid_minus_real | legacy | +0.148524 | [+0.049459; +0.342007] |
| hybrid_minus_real | strict | +0.148967 | [+0.051489; +0.337050] |
| hybrid_minus_real | historical_200_epochs | +0.105376 | [+0.024784; +0.249186] |
| strict_minus_legacy_matched_epochs | augment_real | +0.000000 | [+0.000000; +0.000000] |
| strict_minus_legacy_matched_epochs | augment_synthetic | -0.126723 | [-0.574159; +0.079272] |
| strict_minus_legacy_matched_epochs | augment_hybrid | +0.000443 | [-0.032859; +0.045603] |

## Verificação do vazamento

A auditoria verificou 216 combinações de braço/cenário/fold/semente. No método antigo, até 6 parcelas da validação interna participaram dos treinos de GAN que influenciaram o treino do regressor. No corrigido: 0. O baseline somente real produziu predições idênticas nos dois braços a 2.000 épocas. O mecanismo de vazamento identificado foi removido neste experimento controlado.

Os 42 checkpoints foram inspecionados em CPU: épocas, semente, canais e identidades de treino devem coincidir com o manifesto de cada conjunto de atributos. Os hashes dos pesos estão em checkpoint_audit.csv. Durante a execução ocorreram falhas nativas no driver CUDA; a supervisão retomou o trabalho e os treinos na GPU passaram a ser serializados. Somente checkpoints completos entram nos resultados.

Os R² internos selecionados estão em internal_metrics.csv; são escores de seleção, não estimativas imparciais de generalização. A comparação final usa exclusivamente as predições dos blocos externos. O intervalo pareado usa 10.000 reamostragens de parcelas dentro de cada bloco, sem retreino; é condicional às predições e aos blocos observados. Não há correção por multiplicidade.

A diferença entre o histórico de 200 épocas e os novos braços mistura efeitos do retreinamento e do número de épocas. O contraste corrigido menos antigo, ambos com 2.000 épocas, isola a correção da regressão. Não se pode generalizar a aprovação desta auditoria às outras pipelines ou a etapas não auditadas.

Resultados detalhados: `/home/murilo/Documentos/ABC/artifacts/runs/2324_strict_gan_regression_e2000/results`.

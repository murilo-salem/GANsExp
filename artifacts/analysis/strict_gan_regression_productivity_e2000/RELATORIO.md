# Teste da regressão com isolamento interno da GAN

Experimento completo: Produtividade em R5, modo rs_puro, 24 parcelas em quatro blocos externos, sementes 7, 11 e 23, 2.000 épocas por GAN. Canais RRENIR fixados antes do teste; o histórico usou canais diferentes em alguns folds: {'1': 'EVI2', '2': '', '3': 'glcm_homogeneity', '4': ''}. Não foi repetida a seleção de canais e não foram testados os demais alvos/horizontes.

## Métricas externas

| Método | Cenário | R² | RMSE | MAE |
|---|---|---:|---:|---:|
| Antigo · 2.000 épocas | Real + sintético | 0.621395 | 1230.531 | 948.666 |
| Antigo · 2.000 épocas | Real | 0.443247 | 1492.212 | 1214.629 |
| Antigo · 2.000 épocas | Sintético | 0.443076 | 1492.440 | 1175.566 |
| Corrigido · 2.000 épocas | Real + sintético | -2.484061 | 3732.863 | 1685.629 |
| Corrigido · 2.000 épocas | Real | 0.443247 | 1492.212 | 1214.629 |
| Corrigido · 2.000 épocas | Sintético | -6.082255 | 5322.124 | 2215.314 |
| Histórico · 200 épocas | Real + sintético | 0.461789 | 1467.153 | 1212.510 |
| Histórico · 200 épocas | Real | 0.443247 | 1492.212 | 1214.629 |
| Histórico · 200 épocas | Sintético | 0.409326 | 1536.997 | 1323.925 |

O braço antigo e o corrigido a 2.000 épocas usam exatamente os mesmos pesos, atributos externos, sementes e grades de regressão. A correção altera apenas os atributos fornecidos à seleção interna: as GANs são ajustadas sem o bloco interno de validação, inclusive as GANs que produzem os exemplos sintéticos de treino. As versões real e sintética da mesma parcela permanecem no mesmo grupo.

## Contrastes pareados

| Contraste | Cenário/método | ΔR² | IC95% |
|---|---|---:|---|
| hybrid_minus_real | legacy | +0.178148 | [+0.077739; +0.353285] |
| hybrid_minus_real | strict | -2.927307 | [-11.009738; +0.180739] |
| hybrid_minus_real | historical_200_epochs | +0.018542 | [-0.107715; +0.141504] |
| strict_minus_legacy_matched_epochs | augment_real | +0.000000 | [+0.000000; +0.000000] |
| strict_minus_legacy_matched_epochs | augment_synthetic | -6.525331 | [-23.912144; +0.101502] |
| strict_minus_legacy_matched_epochs | augment_hybrid | -3.105456 | [-11.350390; +0.017304] |

## Leitura do resultado

O cenário corrigido Real+Sintético apresentou R² externo -2.484061 e ΔR² contra Real de -2.927307, com IC95% [-11.009738; +0.180739]. Não atende ao critério registrado de melhoria. A correção do isolamento interno não garante melhora preditiva.

## Verificação do vazamento

A auditoria verificou 216 combinações de braço/cenário/fold/semente. No método antigo, até 6 parcelas da validação interna participaram dos treinos de GAN que influenciaram o treino do regressor. No corrigido: 0. O baseline somente real produziu predições idênticas nos dois braços a 2.000 épocas. O mecanismo de vazamento identificado foi removido neste experimento controlado.

Os 42 checkpoints foram inspecionados em CPU: épocas, semente, canais e identidades de treino devem coincidir com o manifesto de cada conjunto de atributos. Os hashes dos pesos estão em checkpoint_audit.csv. Somente checkpoints completos entram nos resultados. Modelos GAN podem ser reaproveitados entre alvos agronômicos quando imagens e configuração são idênticas; os rótulos agronômicos não entram no treino da GAN.

Os R² internos selecionados estão em internal_metrics.csv; são escores de seleção, não estimativas imparciais de generalização. A comparação final usa exclusivamente as predições dos blocos externos. O intervalo pareado usa 10.000 reamostragens de parcelas dentro de cada bloco, sem retreino; é condicional às predições e aos blocos observados. Não há correção por multiplicidade.

A diferença entre o histórico de 200 épocas e os novos braços mistura efeitos do retreinamento e do número de épocas, além da configuração dos canais da GAN. Portanto, não isola o efeito das épocas ou da correção. O contraste corrigido menos antigo, ambos com 2.000 épocas, isola a correção da regressão. Não se pode generalizar a aprovação desta auditoria às outras pipelines ou a etapas não auditadas.

Resultados detalhados: `/home/murilo/Documentos/ABC/artifacts/runs/2324_strict_gan_regression_productivity_e2000/results`.

Diagnóstico das predições extremas: [DIAGNOSTICO.md](DIAGNOSTICO.md).

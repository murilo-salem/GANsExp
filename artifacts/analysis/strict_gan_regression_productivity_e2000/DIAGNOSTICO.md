# Diagnóstico de Produtividade em R5

O teste manteve a grade de regressão e as parcelas da comparação. O desempenho
externo negativo do braço corrigido foi investigado sem alterar as predições.

## Verificações

- As 432 linhas de predição usam exatamente a produtividade da parcela indicada,
  conferida com `build_records`; não foram usados os rótulos de biomassa.
- Os hashes dos 42 checkpoints coincidem com os da origem, todos de 2.000 épocas.
- Os hashes das 120 imagens e da tabela de campo permaneceram iguais aos da execução.
- A auditoria verificou 216 combinações. O braço corrigido tem zero parcelas de
  validação interna nos treinos upstream da GAN; o antigo tem seis nos cenários
  que usam sintéticos. O baseline Real é idêntico entre os dois braços novos.
- As três maiores predições extremas foram reproduzidas reajustando os modelos
  com os hiperparâmetros salvos e os mesmos dados de treino. Os resultados
  coincidiram com os persistidos, com tolerância relativa de 1e-9 e absoluta de 1e-6.

## Extrapolação no fold externo 4

O atributo **CIrededge da parcela 131 é 72,892845**. Nos três ajustes com as maiores
predições extremas, o máximo desse atributo no treino é inferior a 1,0. O valor
de teste fica entre aproximadamente 403 e 501 desvios-padrão acima da média de
ajuste do StandardScaler. Os ElasticNet selecionados usam esse atributo e
extrapolam muito além da faixa observada no treino.

| Cenário corrigido | Semente | Observado na parcela 131 | Predito |
|---|---:|---:|---:|
| Real + Sintético | 7 | 5.558,62 | 66.778,63 |
| Real + Sintético | 23 | 5.558,62 | −106.210,03 |
| Sintético | 11 | 5.558,62 | 82.831,29 |

Em Real+Sintético, a contribuição isolada de CIrededge para a predição do
ElasticNet é +63.171,97 na semente 7 e −108.608,44 na semente 23. Isso identifica
o mecanismo numérico das predições extremas; não determina, por si só, a origem
física ou radiométrica do valor extremo do índice.

Após a média das três sementes, a predição da parcela 131 é −11.692,76 no híbrido
corrigido, contra 5.558,62 observado. Essa parcela responde por **88,99% do erro
quadrático total** desse cenário. No cenário Sintético corrigido, a predição média
é 30.577,91 e sua participação no erro quadrático total é **92,08%**.

Portanto, o mecanismo de vazamento identificado foi removido neste experimento,
mas a seleção de regressores lineares revelou forte instabilidade de extrapolação.
O resultado corrigido não sustenta ganho preditivo em Produtividade nesta configuração.
Os escores internos médios do híbrido ficaram próximos (0,5304 antigo; 0,5290 corrigido),
mostrando que um escore interno favorável não garante generalização nesse caso.

Os resultados completos preservam todas as parcelas e todas as sementes. Uma
mudança nos índices, nas regras de domínio dos atributos ou na família de
regressores requer um novo experimento, com essas decisões fixadas antes de
consultar os testes externos. O teste atual não estabelece o desempenho de uma
pipeline diferente, nem reavalia o cenário de previsão antecipada por fusão de histórico.

## Arquivos

- `diagnostico_extrapolacao.csv`: valores dos atributos, faixa de treino,
  padronização, coeficientes e contribuições das principais variáveis.
- `influencia_parcela131.csv`: predição média e participação no erro quadrático.
- `metrics_per_seed.csv`: métricas externas das sementes separadas, com 24 parcelas
  em cada cálculo. Sementes não são parcelas independentes.
- `reuse_provenance.json`: origem e justificativa do reaproveitamento das GANs.

O histórico de 200 épocas usou canais auxiliares em dois folds. A comparação
que isola a correção é entre os braços Antigo e Corrigido, ambos com RRENIR fixo
e 2.000 épocas. Os intervalos pareados são condicionais às predições ajustadas,
com reamostragem dentro dos quatro blocos; não houve correção por multiplicidade.

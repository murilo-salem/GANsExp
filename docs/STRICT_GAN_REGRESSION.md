# Teste controlado de regressão com GAN isolada por fold interno

O módulo `milho_experiment.pipeline.stage_08_scenarios.strict_gan_regression`
compara dois métodos de seleção do regressor em Biomassa ou Produtividade,
R5, `rs_puro`, conforme o parâmetro `--target` (padrão: Biomassa).
São 24 parcelas, quatro blocos externos, três blocos internos e sementes
7, 11 e 23. A GAN usa **2.000 épocas**, batch 4, U-Net 256/PatchGAN e as
mesmas perdas e extratores da implementação histórica.

Os canais são fixados em Red/RedEdge/NIR antes da execução. Essa decisão
coincide com os canais efetivamente selecionados em todos os folds históricos
de Biomassa em R5. O teste não repete a busca de canais e não avalia V13 ou
`rs_dose`. A extensão para Produtividade é descrita abaixo.

## Comparação

- **Histórico, 200 épocas:** métricas existentes, preservadas.
- **Antigo, 2.000 épocas:** atributos sintéticos calculados uma vez no treino
  externo, depois particionados pela CV interna da regressão.
- **Corrigido, 2.000 épocas:** os atributos são recalculados para cada fold
  interno. Nenhuma GAN que influencia o treino do regressor pode usar o
  bloco reservado à validação desse regressor.

Os dois braços novos compartilham os pesos da GAN que produz os atributos
externos, sementes, matrizes de ajuste final, grades, seleção de modelos e
teste externo real. A diferença entre eles isola o tratamento da validação
interna. Comparações com o histórico também incluem o efeito das épocas e
do retreinamento, e não devem ser atribuídas apenas à correção.

## Divisões corrigidas

Em um fold externo, suponha treino nos blocos A/B/C e teste em D. Na CV interna,
validando em A:

1. O regressor treina com B/C.
2. A GAN que produz sintéticos para B treina somente em C.
3. A GAN que produz sintéticos para C treina somente em B.
4. A GAN que produz sintéticos para avaliar A treina somente em B/C.
5. Imputação, escala e seleção tabular são ajustadas apenas em B/C, dentro
   de cada candidato a regressor.
6. Após escolher o regressor, o ajuste final usa A/B/C e o teste usa D.

No método antigo, o sintético de B poderia ter sido gerado por uma GAN treinada
em A/C, introduzindo informação de A no treino interno do regressor.

A semântica da pontuação interna histórica é preservada: Real é validado em
exemplos reais, Sintético em exemplos sintéticos, e Real+Sintético nas duas
versões. As versões da mesma parcela ficam no mesmo grupo. O teste externo
usa apenas a imagem-alvo real nos três cenários.

## Auditoria e resultados

Cada cache registra os identificadores exatos das parcelas de treino, blocos,
semente, canais e épocas. As entradas de imagem e a tabela de campo têm SHA256
registrado. As matrizes e modelos de diferentes sementes ou subconjuntos não
compartilham a mesma chave de cache. Locks impedem que dois processos produzam
simultaneamente o mesmo cache. Os modelos são independentes por subconjunto,
permitindo reaproveitá-los somente quando as identidades são iguais.

`split_audit_*.json` registra as divisões da regressão e as fontes da GAN.
`leakage_audit.csv` verifica as sobreposições de identidades entre os blocos
de validação e os treinos upstream. O baseline Real deve produzir predições
idênticas nos dois braços novos. A auditoria cobre o mecanismo identificado;
não é uma certificação universal de todas as etapas do projeto.

`internal_metrics.csv` contém R² internos dos modelos selecionados. São
escores de seleção, sujeitos ao otimismo da busca; a estimativa principal de
generalização vem das predições dos quatro blocos externos. O IC95% pareado
reamostra parcelas dentro de cada bloco, sem retreinar a cadeia.

## Execução

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m milho_experiment.pipeline.stage_08_scenarios.strict_gan_regression \
  --epochs 2000 --seeds 7 11 23
```

Alternativamente:

```bash
.venv/bin/python scripts/abc_run.py \
  --config configs/stages/08_scenarios/2324_strict_gan_regression_e2000.toml
```

Os resultados ficam em
`artifacts/runs/2324_strict_gan_regression_e2000/results`.
Interrupções preservam os treinos completos e as predições já pareadas;
o mesmo comando retoma os folds restantes. Uma GAN interrompida antes do
checkpoint final é treinada novamente.

Após a conclusão, `write_report(out, reference, destination)` exporta a
comparação, a auditoria, os gráficos e o relatório para um diretório de análise.
Esse módulo é um experimento separado: o comando histórico `stage12` conserva
seu comportamento anterior para permitir a comparação.

## Produtividade com os modelos de imagem já treinados

```bash
.venv/bin/python scripts/abc_run.py \
  --config configs/stages/08_scenarios/2324_strict_gan_regression_productivity_e2000.toml
```

Essa configuração fixa os mesmos canais RRENIR e reaproveita os 42 modelos
de imagem de 2.000 épocas. O alvo de treinamento da GAN é a imagem R5, e
ela não usa o rótulo agronômico de biomassa ou produtividade. Os atributos
das imagens também independem desse rótulo. Portanto, os pesos e atributos
podem ser reutilizados; os regressores são ajustados novamente com os rótulos
de Produtividade em cada divisão. As identidades das parcelas e os hashes
das entradas devem coincidir antes da reutilização.

Os resultados ficam em
`artifacts/runs/2324_strict_gan_regression_productivity_e2000/results`, e o
relatório em `artifacts/analysis/strict_gan_regression_productivity_e2000`.
Os arquivos de atributos e manifestos são copiados para o novo experimento;
os pesos imutáveis podem compartilhar o mesmo arquivo físico. A origem é
registrada em `reuse_provenance.json`, e os hashes dos pesos são auditados.

O histórico de Produtividade/R5 usou `EVI2` no fold externo 1 e
`glcm_homogeneity` no fold 3, além das bandas originais. Os demais folds
usaram apenas as bandas originais. Assim, a comparação com o histórico
mistura efeitos dos canais, das épocas e do retreinamento. Já os dois
braços novos usam a mesma configuração RRENIR e isolam a correção da
regressão. A seleção dos canais históricos não é reutilizada como se
fosse uma seleção interna independente.

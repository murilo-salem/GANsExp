# Pipeline completa — seleção de GLCMs por banda e GAN temporal para milho

Este documento descreve **a implementação efetivamente usada no experimento de
2023/24 que seleciona GLCMs por banda e os oferece à Pix2Pix temporal**. Ele
acompanha o fluxo desde os ortomosaicos até as predições externas de biomassa
e produtividade. Não representa automaticamente as outras safras ou todas as
variantes históricas do repositório. O código é a fonte definitiva para detalhes
que possam mudar depois desta redação.

## 1. Pergunta experimental e unidades de análise

A pergunta é se mapas texturais e índices, escolhidos usando apenas as parcelas
de treinamento, melhoram a representação sintética de R5 e a predição
agronômica em comparação com a mesma GAN sem canais auxiliares. São dois alvos
agronômicos contínuos e analisados separadamente:

* **Biomassa:** medição real de campo associada ao estádio R5, em kg ha⁻¹.
* **Produtividade:** produtividade final de grãos medida em campo, em kg ha⁻¹.

A GAN, por sua vez, tem como alvo **a imagem real de R5**, composta por Red,
RedEdge e NIR. A biomassa e a produtividade não entram na perda da GAN; elas
entram na seleção prévia de canais e no ajuste do regressor posterior. A
**parcela** é a unidade independente. Há 24 parcelas em quatro blocos, com
seis parcelas por bloco. Cada parcela possui imagens em V6, V8, V13, R2 e R5.

O experimento externo tem quatro folds: um bloco é reservado para teste, e os
outros três formam o conjunto de treinamento. Em cada fold, a seleção dos
atributos é refeita do zero usando somente esses três blocos. Assim, o mapa
vencedor pode mudar entre folds e entre os dois alvos. Não existe um único
conjunto de mapas aplicado retrospectivamente a todas as parcelas externas.

## 2. Imagens de origem e construção dos pares

Os ortomosaicos multiespectrais de 2023/24 e o shapefile dos limites das
parcelas originam os recortes temporais de três bandas. Para cada combinação
parcela–estádio, o recorte RRENIR contém **Red, RedEdge e NIR**, nessa ordem,
em uma matriz de 256 × 256 × 3. A preparação de estágio 4 divide os valores
do recorte pelo percentil 99,5 do próprio recorte, limita-os a [0, 1],
redimensiona cada banda por interpolação bilinear e zera os pixels externos
ao polígono da parcela com uma máscara rasterizada por vizinho mais próximo.
O tamanho configurado é 256 pixels e a margem padrão do recorte é zero.
Esses valores são uma **normalização relativa por recorte**; não devem ser
descritos como reflectância absoluta calibrada.

Um segundo produto, o cubo de cinco bandas, une o ortomosaico RGB e o RRENIR
da mesma parcela e estádio. Sua ordem é **Blue, Green, Red, RedEdge, NIR**.
Blue e Green vêm do RGB; Red, RedEdge e NIR vêm do multiespectral. As bandas
do RGB e do RRENIR são normalizadas por recorte e reamostradas para 256 × 256
antes do empilhamento. **Green provém de DN do sensor RGB e não tem a mesma
calibração radiométrica das bandas RRENIR.** Neste experimento, Blue não é
candidata a GLCM; Green é utilizada apenas para criar mapas texturais, nunca
como banda bruta da entrada básica da GAN.

O preparador dos mapas exige que o cubo de cinco bandas e o recorte temporal
tenham a mesma forma espacial. Ele calcula a diferença absoluta média entre
Red/RedEdge/NIR dos dois produtos e interrompe a preparação se essa média
passar de 0,05. Isso verifica uma divergência grosseira de geometria ou
escala, **não é uma prova de registro subpixel perfeito** entre RGB e RRENIR.

Os pares temporais são montados pelo identificador da mesma parcela (`fid`).
O manifesto deve ter exatamente uma imagem por parcela e estádio; bloco e
dose de N precisam ser consistentes entre os cinco estádios. A tabela de
campo é associada pelo trio `(Estagio=R5, Bloco, Dose_N)`. Parcelas sem uma
das imagens necessárias, sem linha de campo para R5 ou com biomassa ou
produtividade não finita não entram. O resultado esperado e verificado é
24 parcelas, seis em cada bloco. A entrada da GAN usa V6, V8, V13 e R2,
nessa ordem; a imagem real R5 é o alvo de treinamento da geração.

## 3. Mapas GLCM e índices candidatos

Para **cada** parcela e **cada** estádio de entrada, são produzidos mapas
locais nas regiões **NIR, RedEdge, Red e Green**. São 18 descritores de
Haralick por região: `asm`, `contrast`, `correlation`, `variance`, `idm`,
`sum_average`, `sum_variance`, `sum_entropy`, `entropy`, `diff_entropy`,
`imc1`, `imc2`, `mcc`, `dissimilarity`, `inertia`, `cluster_shade`,
`cluster_prominence` e `homogeneity`. `Inertia` tem a mesma fórmula de
`contrast` nesta implementação; `idm` e `homogeneity` usam denominadores
distintos. Todos os 18 nomes participam da análise e as equivalências devem
ser lembradas ao interpretar frequências de escolha.

O cálculo de cada mapa usa uma **GLCM simétrica local**, uma janela de 5 × 5
pixels, oito níveis de cinza e dois deslocamentos: um pixel horizontal e um
pixel vertical. A banda é quantizada pelos percentis 2 e 98 dos pixels da
máscara de vegetação. A máscara é definida por `NDVI > 0,3`, calculado com
Red e NIR do cubo de cinco bandas; se houver menos de 200 pixels nela, usa-se
a imagem inteira. Contagens de pares válidos são acumuladas dentro da
janela, a matriz é somada à sua transposta e normalizada para soma unitária.
As fórmulas de Haralick são aplicadas em cada posição. Pixels externos à
máscara e resultados não finitos recebem zero. O mapa conserva a grade
256 × 256. A implementação vetorizada usa PyTorch; foi conferida
numericamente, em um pixel, contra o extrator Haralick já existente.

Além dos 72 mapas possíveis por estádio (18 descritores × quatro regiões),
há cinco índices candidatos, calculados dos recortes temporais RRENIR:
`NDVI`, `NDRE`, `CIrededge`, `SAVI` e `EVI2`. Os índices não dependem de
Green. As matrizes numéricas são guardadas por parcela e estádio em arquivos
`.npz`, separados por banda e por índices. Para os quatro estádios de entrada
e 24 parcelas, a preparação produz 480 arquivos: quatro arquivos GLCM mais
um de índices para cada par parcela–estádio.

## 4. Primeira seleção: melhor região de cada GLCM

Esta etapa é executada **separadamente para Biomassa e Produtividade e dentro
de cada fold externo**. Apenas as 18 parcelas dos três blocos de treino são
usadas. Para construir variáveis tabulares de triagem, cada estádio fornece:

* As médias de Red, RedEdge e NIR nos pixels da máscara de vegetação.
  Quatro estádios × três bandas dão as **12 variáveis básicas**.
* Para cada mapa GLCM ou índice candidato, a média do mapa nos pixels da
  máscara em cada um dos quatro estádios. Assim, um candidato acrescenta
  **quatro variáveis**, uma por estádio.

O modelo de triagem é `ExtraTreesRegressor` com 100 árvores,
`min_samples_leaf=2`, semente 7 e `n_jobs=1`. Ele prevê o alvo agronômico
contínuo, portanto **não é um classificador**. A validação interna é
`GroupKFold(3)` por bloco: em cada divisão, dois blocos ajustam o regressor
e o terceiro fornece predições. O R² é calculado sobre as 18 predições
internas reunidas. Não se escolhem hiperparâmetros desse ExtraTrees.

Primeiro calcula-se o R² das 12 variáveis básicas. Para cada um dos 18
descritores, calcula-se o R² da base acrescida das quatro médias daquele
descritor em cada região candidata. O **ganho de R² em relação à base**
define a banda vencedora do descritor. Mesmo quando as quatro regiões dão
ganho negativo, escolhe-se a melhor delas para que o descritor possa
participar da disputa seguinte. O desempate segue a ordem fixa NIR,
RedEdge, Red e Green. Os 18 × quatro × quatro folds × dois alvos resultam
em 576 pontuações guardadas em `band_scores.csv`.

Essa pontuação mede **utilidade preditiva das médias dos mapas antes da
GAN**. Ela não mede qualidade da imagem sintetizada nem o ganho causado
por inserir o mapa na Pix2Pix.

## 5. Segunda seleção: competição com os índices

Os **18 pares descritor–banda vencedora** são reunidos com os cinco índices.
Há, portanto, **23 candidatos** por alvo e fold. A seleção é progressiva:
parte das 12 variáveis básicas e testa, um de cada vez, todos os candidatos
ainda não selecionados. Para cada tentativa, acrescenta as quatro médias
temporais do candidato e recalcula o R² interno pelo mesmo ExtraTrees e
`GroupKFold(3)`. Entra o candidato de maior R² somente se sua pontuação
superar estritamente a pontuação corrente. O procedimento para após a
primeira rodada sem melhora ou depois de **quatro auxiliares**. Empates
entre candidatos nessa etapa são resolvidos pela ordem lexicográfica do
nome. Um fold pode terminar com menos de quatro canais ou com nenhum.

O arquivo `attribute_ranking.csv` registra cada tentativa, passo, R² e
decisão de inclusão. A composição final muda entre folds; por exemplo,
na biomassa o bloco 1 escolheu três mapas de Red, enquanto o bloco 2
escolheu CIrededge, Green:variance, NIR:idm e NIR:dissimilarity.
A figura `glcm_banda_vencedora` mostra, para cada descritor e alvo, em
quantos dos quatro folds cada região venceu. **R² da triagem é escore de
seleção, não estimativa externa de desempenho.** A busca por muitos
candidatos sobre apenas 18 parcelas pode ser instável; a avaliação externa
é necessária para julgar o efeito da escolha.

## 6. Construção da entrada e treinamento da GAN

Há dois braços em cada combinação alvo–fold–semente:

1. **`sem_mapas`:** apenas Red, RedEdge e NIR dos quatro estádios de
   entrada; são **12 canais** no total.
2. **`com_mapas`:** os mesmos 12 canais básicos mais um canal por auxiliar
   selecionado em **cada** um dos quatro estádios. Com `k` auxiliares,
   a entrada tem `4 × (3 + k)` canais, de 12 a 28.

Cada bloco temporal tem, nessa ordem, `[Red, RedEdge, NIR, auxiliares na
ordem selecionada]`; os blocos são concatenados como
`[V6, V8, V13, R2]`. O nome `com_mapas` inclui **índices e/ou GLCMs**:
se o ranking escolhe apenas índices, esse braço não contém um GLCM. A
comparação dos dois braços mede o efeito do **conjunto de auxiliares
selecionados**, e não isola causalmente o efeito dos GLCMs.

O mapa auxiliar é carregado do cache do estádio correspondente e
normalizado por seus percentis 2 e 98, com valores limitados a [0, 1]. A
normalização é feita na própria imagem, sem usar estatísticas do bloco de
teste para ajustar parâmetros do modelo. A imagem-alvo R5 mantém três
canais. No treinamento, entrada e alvo são aumentados de 256 × 256 para
286 × 286 por interpolação bilinear; recebem o **mesmo recorte aleatório**
256 × 256 e a mesma inversão horizontal aleatória. Em seguida, os valores
passam de [0, 1] para [−1, 1]. Na inferência, a imagem 256 × 256 é enviada
sem esses aumentos e a saída é reconvertida para [0, 1] e limitada a essa
faixa.

A Pix2Pix usa gerador **U-Net 256** e discriminador **PatchGAN básico**,
ambos com normalização por batch. O discriminador vê a concatenação da
entrada temporal com o R5 real ou sintético. O objetivo adversarial é
`GANLoss("vanilla")`; sua perda é a média, com pesos 0,5/0,5, dos erros
para pares reais e falsos. A perda do gerador é
`L_G = L_adversarial + 100 × MAE(imagem_sintética, R5_real)`.
Gerador e discriminador usam Adam com taxa `2 × 10⁻⁴` e
`betas=(0,5; 0,999)`. Cada GAN recebe batch 4, **2.000 épocas** e uma das
sementes **7, 11 ou 23**. O checkpoint do gerador é salvo somente ao fim
das 2.000 épocas; não há escolha de época por validação nem retomada de uma
época intermediária. Um treino interrompido antes do checkpoint final
recomeça aquela GAN. Os checkpoints persistem a semente, o número de
épocas, o número de canais e as identidades de treino.

## 7. Como as parcelas são isoladas na geração

Dentro de um fold externo, suponha que o bloco **D** seja teste e A/B/C
sejam treino. Para obter imagens sintéticas das parcelas de A, treina-se
uma GAN somente em B/C; para B, somente em A/C; para C, somente em A/B.
Esse **cross-fitting entre blocos** fornece uma imagem sintética de treino
para cada parcela sem que a GAN tenha sido ajustada com essa própria
parcela. Uma quarta GAN, treinada em A/B/C, gera R5 sintético para o bloco
externo D. O mesmo processo se repete para cada braço, fold e semente.

O executor confere, antes de reutilizar um checkpoint, se `train_fids`,
épocas e semente coincidem. Cada unidade
`alvo/bloco/braço/semente` tem diretório próprio, arquivo de identidade,
quatro checkpoints, progresso e `predictions.csv`. A unidade é pulada ao
retomar somente se suas predições já existirem. São **48 unidades** no
experimento completo: dois alvos × quatro blocos × dois braços × três
sementes. Sem compartilhamento entre unidades, são previstos **192 treinos
de GAN** de 2.000 épocas cada.

## 8. Regressão agronômica e teste externo

Depois de gerar os R5 sintéticos de treino, o extrator `parcel_features`
calcula os mesmos atributos tabulares sobre cada R5 real e sintético:
índices, estatísticas espectrais e textura do NIR. Para o regressor final,
o conjunto de treino concatena **18 exemplos reais e 18 exemplos
sintéticos**; as duas versões da mesma parcela recebem a mesma resposta
agronômica real. Não há rótulos sintéticos de biomassa ou produtividade.

O regressor final é outro `ExtraTreesRegressor`, agora **fixado em 300
árvores**, `min_samples_leaf=4`, `n_jobs=1` e semente `semente_GAN +
bloco_externo`. Não se realiza uma nova busca de regressores nesta
pipeline. Ele prevê as seis parcelas externas a partir dos atributos do
**R5 real**, tanto no braço com auxiliares quanto no braço sem auxiliares.
Consequentemente, o teste principal é de **composição do treinamento e
qualidade dos exemplos sintéticos**; não é previsão operacional que dispense
a imagem real R5 no momento do teste.

Para cada parcela externa são guardados alvo real, predição, SSIM entre R5
real e sintético, erro espectral e composição dos auxiliares. As três
predições de sementes de uma parcela são primeiro **calculadas pela média**; R², RMSE e
MAE são calculados sobre as 24 predições médias, separadamente por alvo e
braço. O R² externo é `1 − Σ(y−ŷ)²/Σ(y−média(y))²`. RMSE e MAE conservam
as unidades agronômicas do alvo.

O SSIM implementado é local por banda, com janela uniforme 11 × 11,
`data_range=1`, `C1=0,01²` e `C2=0,03²`; a média usa pixels não nulos do
R5 real. Não se trata automaticamente do mesmo SSIM de uma biblioteca que
usa janela gaussiana. O erro espectral é a média absoluta, na escala
normalizada [0, 1], dos três canais nos mesmos pixels. SSIM e erro
espectral avaliam semelhança da imagem, não substituem o R² agronômico.

## 9. Artefatos, estado e reprodução

Entradas principais:

| Item | Local |
|---|---|
| Recortes RRENIR e manifesto | `artifacts/archive/legacy/pipeline/stage4_2324/` |
| Cubos de cinco bandas e manifesto | `artifacts/runs/2324_5band_features/results/` |
| Biomassa e produtividade de campo | `data/raw/safra_2023_2024/field/parametros_2324_normalizado.xlsx` |

Código principal:

* `src/milho_experiment/glcm_band_maps.py`: mapas locais dos 18 GLCMs.
* `scripts/select_glcm_band_maps.py`: preparação, escolha da banda e ranking.
* `scripts/run_glcm_band_gan.py`: treinamento, regressão e avaliação externa.
* `src/milho_experiment/pipeline/stage_08_scenarios/stage12_temporal_gan_value.py`:
  arquitetura Pix2Pix, aumentos, perdas e geração reutilizados pelo executor.

Saídas da seleção: `artifacts/runs/2324_glcm_band_selection/results/`, com
`maps/`, `prepare.json`, `band_scores.csv`, `attribute_ranking.csv` e
`glcm_banda_vencedora.{png,svg,pdf}`. Saídas do treino:
`artifacts/runs/2324_glcm_band_gan/results/`, com subdiretórios por
alvo/bloco/braço/semente. **Somente quando as 48 unidades terminarem** o
executor escreverá `oof_predictions.csv`, `summary.csv` e
`figure6_data.csv`. Este último alimenta o script
`scripts/figura6_ablação_mapas_auxiliares.py` para criar a figura final.

Comandos a partir da raiz do repositório:

```bash
.venv/bin/python scripts/select_glcm_band_maps.py prepare
.venv/bin/python scripts/select_glcm_band_maps.py rank
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
  .venv/bin/python scripts/run_glcm_band_gan.py
.venv/bin/python scripts/figura6_ablação_mapas_auxiliares.py \
  --input artifacts/runs/2324_glcm_band_gan/results/figure6_data.csv
```

Neste equipamento, o treino longo roda como serviço de usuário
`abc-glcm-band-gan.service`. A execução estava **ativa** quando este
documento foi escrito; 27 das 48 unidades tinham `predictions.csv`.
Para consultar o estado atual, use:

```bash
systemctl --user status abc-glcm-band-gan.service --no-pager
find artifacts/runs/2324_glcm_band_gan/results -name predictions.csv | wc -l
find artifacts/runs/2324_glcm_band_gan/results -name progress.json \
  -printf '%T@ %p\n' | sort -nr | head -1
```

Os arquivos `progress.json` identificam o checkpoint em treinamento e a
época alcançada. Os treinos com cuDNN ligado apresentaram falhas nativas
de CUDA neste equipamento. O executor desativa cuDNN; um teste de 100
épocas com esse ajuste concluiu. A alteração afeta a execução computacional,
não a definição dos dados, dos braços ou das métricas.

## 10. Limites de interpretação

1. **Ranking e teste externo respondem perguntas diferentes.** O ranking
   usa médias temporais e R² interno do ExtraTrees para escolher entradas;
   ele não mede diretamente a contribuição de um mapa à Pix2Pix. Somente a
   comparação externa pode verificar o efeito observado após a geração.
2. **`com_mapas` não significa necessariamente “com GLCM”.** Índices podem
   ocupar todas as vagas em determinado fold. Mesmo quando há GLCMs, a
   diferença entre braços não decompõe o efeito individual de cada mapa.
3. **Há poucos blocos e múltiplas comparações.** A escolha entre 72 variantes
   GLCM e cinco índices em 18 parcelas pode mudar com pequenas variações
   dos dados. Escores internos selecionados não são estimativas imparciais
   de generalização.
4. **O teste do regressor usa R5 real.** Um bom R² aqui não demonstra que o
   sistema prevê biomassa ou produtividade em R5 sem adquirir a imagem R5.
5. **Green tem origem radiométrica diferente.** Seu desempenho como fonte de
   textura não equivale a demonstrar superioridade espectral da banda verde
   sobre NIR, RedEdge ou Red calibradas.
6. **Semelhança visual não garante valor agronômico.** SSIM e erro espectral
   devem ser lidos ao lado das predições externas, nunca como prova isolada
   de ganho de biomassa ou produtividade.

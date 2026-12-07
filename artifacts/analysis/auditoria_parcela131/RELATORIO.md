# Auditoria da parcela 131 — 2026-11-13

## Conclusão

A anomalia é rastreável a zeros da banda RedEdge no GeoTIFF R5 fornecido e à
ausência de validação radiométrica no cálculo dos atributos. Não há evidência
de que a produtividade 5.558,620689655173 esteja trocada: o valor coincide entre
a linha fid=131, Dose_N=50, Bloco=4 da aba R5 de `Tabela_milho_2023_2024.xlsx`,
a tabela normalizada e os rótulos usados na avaliação.

Não é possível determinar, com os arquivos disponíveis, por que o processamento
anterior à entrega desse GeoTIFF produziu os zeros. Não foi demonstrado defeito
do sensor, erro de aquisição ou erro agronômico da parcela.

## Rastreio da origem

- Fonte: `data/raw/safra_2023_2024/orthomosaics/RRENIR_R5_2023_2024.tif`.
- O recorte original da parcela tem 225×249 pixels, uint16. Existem 135 pixels
  com RedEdge zero; em 52 deles NIR é positivo.
- Após normalização e interpolação bilinear para 256×256, cinco pixels com
  RedEdge zero passam pela máscara NDVI > 0,3. Todos estão dentro do polígono.
- Cada um dos cinco pixels provém de uma vizinhança bilinear 2×2 em que todos
  os valores RedEdge originais já são zero. Coordenadas de saída (linha,coluna)
  e canto superior esquerdo da vizinhança original, indexação a partir de zero:
  (56,30)→(49,29); (57,29)→(50,28); (57,30)→(50,29);
  (58,29)→(50,28); (58,30)→(50,29).
- Nenhuma tag GDAL_NODATA, GDAL_METADATA ou ImageDescription foi encontrada
  nesse TIFF. Portanto, não se pode classificar os zeros como NoData documentado.
- Os 120 recortes arquivados foram regenerados a partir dos cinco TIFFs e dos
  bboxes, sem máscara geométrica, com diferença absoluta máxima 1,85e-6.
  Isso sustenta o rastreio da origem dentro da tolerância numérica observada;
  não é igualdade bit a bit para todos os recortes.
- O manifesto arquivado não possui a coluna `mask`. O código atual de stage4
  já aplica uma máscara geométrica, mas os recortes arquivados não correspondem
  a esse fluxo atualizado. Aplicar somente essa máscara não remove os cinco
  pixels da parcela 131. Na parcela 130, o pixel extremo fica fora do polígono.

## Onde o código falha

1. `indices.py::rrenir_indices`: CIrededge = NIR / (RedEdge + 1e-8) - 1.
   O epsilon evita divisão por zero computacional, mas transforma um denominador
   inválido em um índice finito enorme; não constitui uma regra de validade.
2. `stage6_features_ortho.py::parcel_features`: a máscara usa apenas NDVI > 0,3,
   que depende de Red e NIR. Não exige RedEdge válido. Calcula a média de
   CIrededge nessa máscara. `nanmean` não elimina esses valores finitos.
3. `stage12_temporal_gan_value.py::_feature_vector` e `feature_bundle` propagam
   esse atributo para o regressor. A padronização não impede extrapolação.
   O diagnóstico anterior reproduziu previsões extremas de ElasticNet e suas
   contribuições de CIrededge em `strict_gan_regression_productivity_e2000`.

Logo, a fonte dos zeros precede o treinamento. O defeito demonstrado na pipeline
é aceitar pixels com denominador inválido como observações válidas do índice.

## Quantificação e abrangência

| Medida | Parcela 131, R5 |
|---|---:|
| Pixels selecionados pela máscara de vegetação | 59.736 |
| Pixels selecionados com RedEdge zero | 5 |
| Participação desses cinco na soma de CIrededge | 99,3347% |
| CIrededge médio atual | 72,892845 |
| CIrededge mediano | 0,426162 |
| CIrededge máximo | 2.132.305,75 |
| Média excluindo somente os cinco zeros do denominador | 0,485000 |

A última linha é uma análise de sensibilidade do atributo, não um novo resultado
preditivo. Não houve correção de imagens, alteração de caches ou retreinamento.

Nos 120 recortes, somente R5 das parcelas 130 e 131 apresenta RedEdge exatamente
zero dentro da máscara selecionada. Na 130, um pixel leva a média de 0,612346
(sem esse pixel) a 5,703612 (com ele). Os outros quatro estágios da parcela 131
não apresentam esse mecanismo. A auditoria não estabelece que todos os demais
pixels sejam radiometricamente válidos; zeros exatos são apenas o mecanismo
investigado aqui.

## Correção indicada para um experimento posterior

Definir uma regra de validade por índice, preservar e propagar as máscaras de
validade das bandas e da parcela, e impedir que denominadores inválidos entrem
nas estatísticas. A validade deve ser considerada antes da interpolação, que
pode misturar pixels inválidos e válidos. Um limiar para valores positivos muito
pequenos requer critério radiométrico, não ajuste pelo R² do teste.

Regenerar atributos e caches dependentes, reexecutar a seleção interna e a
avaliação externa para todos os cenários com as mesmas regras. Verificar quais
entradas da GAN dependem da mudança antes de decidir sobre retreiná-la. Não
substituir o índice por 0,485 manualmente, nem excluir a parcela para apresentar
um ganho definitivo.

## Reprodução

Executar `.venv/bin/python scripts/auditar_parcela131.py` na raiz do projeto.
O script lê os dados e grava somente os arquivos desta pasta:

- `auditoria_120_recortes.csv`: contagens, índices e comparação com a origem.
- `pixels_problematicos_R5.csv`: valores e coordenadas dos pixels extremos.
- `pixels_zero_na_origem_R5.csv`: zeros parciais no recorte do TIFF original.
- `metadados_geotiff.json`: tags relevantes presentes nos cinco TIFFs.

As conferências da planilha original e das cinco vizinhanças foram realizadas
separadamente durante esta investigação; seus resultados estão registrados acima.

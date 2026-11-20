# Combinação de previsões macroeconômicas

Código, dados e resultados da aplicação do método de Chen e Liu a 122 séries mensais do *vintage* de janeiro de 2016 da FRED-MD, na versão utilizada por Medeiros et al. (2021).

## Arquivos

- `dados_Medeiros.csv`: base principal, com 122 séries mensais de fevereiro de 1960 a dezembro de 2015, utilizada como fornecida.
- `prepare_data.py`: rotina de uma aplicação anterior com cinco séries do Ipeadata; não gera a base principal deste TCC.
- `forecast_combination.py`: implementa AR(12), CSR com pesos iguais e combinação ótima de Chen–Liu para previsão direta.
- `execute_series.py`: executa a aplicação principal nos horizontes `h = 1, 3, 6 e 12` por meio do cenário `resultados_medeiros`.
- `plots.py`: gera tabelas de RMSE e gráficos de realizado versus previsto.
- `test_pipeline.py`: testa transformações, alinhamento temporal e restrições dos pesos.

## Reprodução da aplicação principal

```bash
python -m unittest discover -p "test_*.py" -v
python execute_series.py --scenario resultados_medeiros
python plots.py --scenario resultados_medeiros
python heatmap.py --scenario resultados_medeiros
```

Esse cenário usa as 122 séries fornecidas, de fevereiro de 1960 a dezembro
de 2015, sem aplicar novas transformações. Utiliza janela móvel fixa de 504
observações e grava saídas em `results/resultados_medeiros/` e
`reports/resultados_medeiros/`.

## Especificação econométrica

- 12 defasagens no modelo abrangente.
- Subconjuntos CSR com `k = 2`, totalizando `C(12,2) = 66` modelos.
- Janela de estimação móvel de tamanho fixo igual a 504 observações.
- Previsão direta em cada horizonte: `y_(t+h)` é regredido em constante, `y_t, ..., y_(t-11)`.
- Comparação entre AR(12), CSR com pesos iguais e Chen–Liu na mesma data-alvo e com a mesma informação disponível.
- Critérios descritivos: RMSE por série, razões de RMSE, frequências de vitória e sínteses agregadas.
- Inferência: teste de Giacomini–White par a par, conforme a documentação do orientador, com perda absoluta e Chen–Liu como primeiro modelo. São reportados o p-valor bilateral e o p-valor unilateral para a hipótese de Chen–Liu apresentar menor perda.
- Para `h>1`, os pesos e o teste utilizam covariância HAC-Bartlett com `h-1` defasagens, devido à sobreposição dos erros de previsão. Essa implementação é uma extensão empírica; a garantia teórica de otimalidade de Chen e Liu refere-se a `h=1`.

## Amostra da aplicação principal

| h | Primeira data-alvo | Última data-alvo | P | T efetivo |
|---:|:---|:---|---:|---:|
| 1 | fev/2002 | dez/2015 | 167 | 492 |
| 3 | abr/2002 | dez/2015 | 165 | 490 |
| 6 | jul/2002 | dez/2015 | 162 | 487 |
| 12 | jan/2003 | dez/2015 | 156 | 481 |

## Procedência dos dados

O arquivo principal não é produzido por `prepare_data.py`. Ele corresponde ao *vintage* de janeiro de 2016 da FRED-MD utilizado por Medeiros et al. (2021) e contém as transformações já aplicadas. Antes da publicação do repositório, ainda devem ser registradas a origem exata do arquivo recebido e as condições de redistribuição.

## Organização das saídas

As pastas `results/resultados_medeiros/` e `reports/resultados_medeiros/` são separadas por horizonte (`h01`, `h03`, `h06`, `h12`). A primeira contém métricas, previsões e pesos por janela; a segunda contém tabelas, gráficos e heatmaps. Diferença média de perda absoluta negativa favorece Chen–Liu.

Os cenários antigos permanecem no pacote apenas como histórico e não integram os resultados reportados no TCC.

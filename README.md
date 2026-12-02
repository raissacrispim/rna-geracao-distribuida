# Previsão da evolução da geração distribuída no Brasil com redes neurais

Projeto da disciplina **ELE0604 – Redes Neurais Artificiais** (UFRN, 2026.1), orientado pelo Prof. Allan de Medeiros Martins.

Uma rede neural do tipo **MLP** prevê a **potência acumulada de geração distribuída (GD) no ano seguinte** a partir de oito variáveis anuais do setor: potência nova, novos empreendimentos, potência e empreendimentos acumulados, potência média por empreendimento e taxas de crescimento.

## Etapas

1. **Análise exploratória:** estatísticas descritivas, distribuições, evolução temporal, dispersão e matriz de correlação de Pearson.
2. **Pré-processamento:** remoção de amostras incompletas e normalização Min-Max das entradas e da saída.
3. **Modelo:** MLP com arquitetura `[8, 16, 12, 8, 1]`, ativação ReLU, otimizador Adam, taxa de aprendizado 0,001, lotes de 8 amostras e 300 épocas.
4. **Avaliação:** validação cruzada K-Fold (K = 5) e modelo final com divisão 80/20, com MSE, RMSE, MAE e R² na escala original, análise dos resíduos (distribuição e autocorrelação) e importância das entradas pelos pesos da primeira camada.
5. **Cenários:** previsão para três cenários hipotéticos (conservador, moderado e otimista).

## Resultados

| Métrica | Valor |
|---|---|
| R² médio na validação cruzada (5 folds) | 0,9900 ± 0,0143 |
| R² no conjunto de teste (escala original) | 0,9851 |

## Limitações

- A potência acumulada do ano corrente tem correlação quase perfeita com a saída (r = 0,9995), o que facilita a previsão e eleva o R².
- A validação cruzada embaralha os anos; para séries temporais, uma divisão cronológica (por exemplo, `TimeSeriesSplit`) é mais rigorosa.
- O modelo usa apenas variáveis internas do setor, sem fatores externos como preço dos módulos, tarifas e política de incentivos.
- A rede prevê valores negativos para alguns anos de baixa potência, com erros relativos elevados nesses casos; o R² alto é dominado pelos anos recentes, de maior potência.
- Os cenários hipotéticos de 2026–2028 usam entradas muito acima da faixa dos dados de treino (por exemplo, número de novos empreendimentos), e as previsões resultantes não são confiáveis por exigirem extrapolação.

## Como executar

```bash
pip install -r requirements.txt
python rna_geracao_distribuida.py
```

## Dados

Série anual (1900–2026, 120 registros) de potência instalada e número de empreendimentos de geração no Brasil, elaborada pelo grupo a partir dos dados abertos da ANEEL (Agência Nacional de Energia Elétrica). O arquivo fica em `dados/Rascunho.xlsx`: a aba `Base_Original` contém os registros de empreendimentos do Sistema de Informações de Geração da ANEEL (SIGA), e a aba `Entradas_Saida_RNA`, a série anual usada pela rede.

As figuras são salvas em `figuras/`.

## Equipe

Pedro Lucas dos Santos Campos, Raíssa Priscila Crispim da Silva, Robert Marques Gonçalves, Samuel Lucas de Souza, Carlos Eduardo Oliveira Dutra e Levi da Silva Lopes.

# Classificação de Diabetes — Pima Indians Dataset

Projeto de aprendizado de máquina para predição de diabetes utilizando o dataset Pima Indians, desenvolvido como parte da disciplina de Machine Learning.

---

## Problema abordado

Predição binária de diagnóstico de diabetes (positivo/negativo) a partir de variáveis clínicas como glicose, IMC, idade e insulina. O dataset apresenta desbalanceamento de classes (~65% negativos), o que torna o **recall** a métrica principal de avaliação — em contexto clínico, falsos negativos têm custo maior do que falsos positivos.

---

## Objetivo

Comparar o desempenho de diferentes algoritmos de classificação e estratégias de ajuste (threshold, SMOTE, otimização de hiperparâmetros), identificando o modelo com melhor capacidade de detectar casos positivos de diabetes.

---

## Dataset

| Item | Detalhe |
|---|---|
| Nome | Pima Indians Diabetes Database |
| Origem | UCI Machine Learning Repository |
| Fonte | [Kaggle — uciml/pima-indians-diabetes-database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) |
| Instâncias | 768 |
| Features | 8 variáveis clínicas + 1 target (`Outcome`) |
| Classes | 0 = sem diabetes (500), 1 = com diabetes (268) |

O dataset é público e pequeno — incluído na pasta `data/`.

---

## Modelos e técnicas utilizados

- Regressão Logística (com ajuste de threshold: 0.3, 0.4, 0.5)
- Random Forest (base, GridSearchCV, + SMOTE)
- XGBoost (com ajuste de threshold)
- MLP — Multilayer Perceptron via scikit-learn (com ajuste de threshold)
- SMOTE — oversampling da classe minoritária
- Validação cruzada estratificada (5-fold)
- Testes estatísticos: teste t pareado e teste de McNemar

---

## Resultados principais
 
| Modelo | Configuração | Acurácia | Precisão | Recall |
|---|---|---|---|---|
| RF + SMOTE | threshold 0.30 | 66.9% | 52.1% | **90.9%** |
| RF + SMOTE | threshold padrão | 76.0% | 62.9% | 80.0% |
| RF otimizado | threshold 0.30 | 70.1% | 55.6% | 81.8% |
| MLP | threshold 0.30 | 72.1% | 57.7% | 81.8% |
| Logística | threshold 0.30 | 68.8% | 54.5% | 76.4% |
| MLP | threshold padrão | 77.3% | 67.9% | 69.1% |
| Logística | threshold 0.40 | 71.4% | 58.5% | 69.1% |
| XGBoost | threshold padrão | 72.7% | 61.0% | 65.5% |
| XGBoost | threshold 0.45 | 70.8% | 57.8% | 67.3% |
| Logística | threshold padrão | 74.7% | 63.8% | 67.3% |
| Random Forest | base | 74.7% | 64.8% | 63.6% |
| RF otimizado | threshold padrão | 73.4% | 62.5% | 63.6% |
 
A análise estatística (McNemar) confirmou diferença significativa entre Regressão Logística e Random Forest + SMOTE (p < 0.05).
 
## Bibliotecas e ferramentas

```
pandas
numpy
scikit-learn
xgboost
imbalanced-learn
scipy
statsmodels
matplotlib
```

Versões completas em `requirements.txt`.

---

## Como executar

### 1. Clonar o repositório

```bash
git clone https://github.com/seu-usuario/projeto-ml-diabetes.git
cd projeto-ml-diabetes
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

### 3. Executar

**Via Jupyter/Colab:**
Abrir `notebooks/diabetes_classificacao.ipynb` e executar todas as células em ordem.

O dataset já está incluído em `data/diabetes.csv`. Caso prefira baixar via Kaggle:

```python
import kagglehub
path = kagglehub.dataset_download("uciml/pima-indians-diabetes-database")
```

---

## Estrutura do repositório

```
projeto-ml/
│
├── data/
│   └── diabetes.csv
│
├── notebooks/
│   └── diabetes_classificacao.ipynb
│
├── results/
│   ├── confusion_matrices/
│   └── metrics_summary.csv
│
├── requirements.txt
└── README.md
```

---

## Reprodutibilidade

Todos os modelos utilizam `random_state=42`. A divisão treino/teste é fixada com `random_state=42` no `train_test_split`. A validação cruzada utiliza `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.

```python
import random, numpy as np
random.seed(42)
np.random.seed(42)
```

---

## Referências

- Smith, J.W. et al. (1988). *Using the ADAP learning algorithm to forecast the onset of diabetes mellitus*. Proceedings of the Annual Symposium on Computer Application in Medical Care.
- UCI ML Repository: https://archive.ics.uci.edu/ml/datasets/diabetes
- Scikit-learn documentation: https://scikit-learn.org
- XGBoost documentation: https://xgboost.readthedocs.io
- Chawla, N.V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. JAIR.
# Diabetes-ML-Project
# Diabetes-ML-Project
# Diabetes-ML-Project

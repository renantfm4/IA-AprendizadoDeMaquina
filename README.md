# Aprendizado de Máquina

Quatro projetos práticos desenvolvidos na disciplina **FGA0221 – Inteligência Artificial** (Engenharia de Software, Universidade de Brasília) para o quarto portfólio da matéria (tópico 9.4 – Aprendizado de Máquina). Cada projeto aborda um paradigma distinto da área, implementa em Python 3 os algoritmos correspondentes sobre bases públicas ou ambientes simulados, realiza experimentos comparativos e gera tabelas, figuras e arquivos de resultados.

**Autor:** Renan Araújo de Souza  
**Professor:** Fabiano Araujo Soares

## Projetos

| # | Projeto | Código | O que faz |
|---|---------|--------|-----------|
| 1 | Aprendizado Supervisionado | `aprendizado_supervisionado.py` | Classifica tumores de mama (maligno ou benigno) na base *Breast Cancer Wisconsin Diagnostic* comparando KNN, Naive Bayes, Regressão Logística, Árvore de Decisão, Random Forest, SVM (RBF) e Gradient Boosting, com validação cruzada 5×4 e busca em grade (`GridSearchCV`). |
| 2 | Aprendizado Não Supervisionado | `aprendizado_nao_supervisionado.py` | Segmenta clientes de shopping center (*Mall Customer Segmentation Data*) sem rótulos prévios comparando K-Means, Agrupamento Hierárquico (Ward), Mistura de Gaussianas (GMM) e DBSCAN, com seleção de *k* (Cotovelo e Silhueta) e projeção PCA 2D. |
| 3 | Aprendizado por Reforço | `aprendizado_por_reforco.py` | Treina agentes autônomos por Diferença Temporal (`SARSA` *On-Policy* e `Q-Learning` *Off-Policy*) no ambiente estocástico *FrozenLake* 6×6 escorregadio, comparando curvas de convergência, sensibilidade a $\alpha$ e $\gamma$, função valor $V(s)$ e política ótima. |
| 4 | Deep Learning | `deep_learning.py` | Classifica dígitos manuscritos (0 a 9) na base pública MNIST 28×28 comparando um Perceptron Multicamadas raso (*baseline*) com uma Rede Neural Convolucional (CNN) inspirada na LeNet-5 em PyTorch, avaliando curvas por época, matriz de confusão e erros difíceis. |

## Estrutura do repositório

```
.
├── README.md
├── aprendizado_supervisionado.py
├── aprendizado_nao_supervisionado.py
├── aprendizado_por_reforco.py
├── deep_learning.py
└── resultados/
    ├── 1-fig1_comparacao.png
    ├── 1-fig2_parametros.png
    ├── 1-fig3_melhor_modelo.png
    ├── 2-fig1_k_otimo.png
    ├── 2-fig2_comparacao_modelos.png
    ├── 2-fig3_perfil_segmentos.png
    ├── 3-fig1_aprendizado.png
    ├── 3-fig2_parametros.png
    ├── 3-fig3_politica_otima.png
    ├── 4-fig1_amostras_mnist.png
    ├── 4-fig2_curvas_treino.png
    ├── 4-fig3_avaliacao_teste.png
    ├── resultados-supervisionado.json / .txt
    ├── resultados-nao-supervisionado.json / .txt
    ├── resultados-reforco.json / .txt
    └── resultados-deep-learning.json / .txt
```

A pasta `resultados/` já contém as saídas geradas pela última execução de cada projeto. Os nomes das figuras começam com o número do projeto (`1-` a `4-`).

## Requisitos

- Python 3.8 ou superior
- [numpy](https://numpy.org/), [matplotlib](https://matplotlib.org/) e [scikit-learn](https://scikit-learn.org/)
- [PyTorch](https://pytorch.org/) (`torch`) para a CNN LeNet-5 do Projeto 4 *(opcional: caso não esteja instalado, o script executa automaticamente um fallback de rede neural profunda MLP via `scikit-learn`)*

Todo o resto (`json`, `os`, `time`, `urllib`, `warnings`) faz parte da biblioteca padrão do Python.

## Instalação

```powershell
# (opcional) criar e ativar um ambiente virtual
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
# source .venv/bin/activate       # Linux / macOS

pip install numpy matplotlib scikit-learn torch
```

## Como executar

Cada projeto é um script independente. Rode-o a partir da pasta raiz do repositório:

```powershell
python aprendizado_supervisionado.py
python aprendizado_nao_supervisionado.py
python aprendizado_por_reforco.py
python deep_learning.py
```

Cada execução imprime um resumo no terminal e grava, na pasta `resultados/` (criada automaticamente), as figuras `.png` do projeto e os arquivos `resultados-*.json` e `resultados-*.txt` com todas as métricas obtidas. Os Projetos 1 e 4 levam cerca de 1 a 3 minutos cada (o Projeto 4 baixa automaticamente o arquivo `mnist.npz` de ~11 MB na primeira execução e o mantém em cache local).

| Projeto | Arquivos gerados em `resultados/` |
|---------|-----------------------------------|
| 1 | `1-fig*.png`, `resultados-supervisionado.json/.txt` |
| 2 | `2-fig*.png`, `resultados-nao-supervisionado.json/.txt` |
| 3 | `3-fig*.png`, `resultados-reforco.json/.txt` |
| 4 | `4-fig*.png`, `resultados-deep-learning.json/.txt` |

## Reprodutibilidade

Todos os códigos utilizam sementes aleatórias fixas (`SEMENTE = 42`), permitindo reproduzir integralmente as divisões de dados, as métricas e as figuras apresentadas. Os tempos de execução podem variar conforme o hardware e a versão do Python utilizados.

## Relatório

Os problemas, a descrição detalhada dos algoritmos, as tabelas, os gráficos e as considerações finais de cada projeto estão reunidos no relatório da disciplina.
# -*- coding: utf-8 -*-
"""PROJETO 2 - APRENDIZADO NÃO SUPERVISIONADO (Aprendizado de Máquina)

=====================================================
Problema: segmentação de clientes de um shopping center (base pública
"Mall Customer Segmentation Data", repositório Kaggle/OpenML). A base contém
200 registros com atributos demográficos e comportamentais (Gênero, Idade,
Renda Anual em milhares de dólares e Pontuação de Gastos de 1 a 100), sem
rótulos prévios. O objetivo é descobrir grupos naturais de consumo para
direcionar campanhas de marketing.

Foram comparados 4 algoritmos de agrupamento (clustering):
- K-Means (particional baseado em centroides)
- Agrupamento Hierárquico Aglomerativo (ligação Ward)
- DBSCAN (baseado em densidade)
- Mistura de Gaussianas - GMM (probabilístico)

Experimentos:
1. Determinação do número ideal de grupos k (Método do Cotovelo e Silhueta)
2. Comparação dos 4 algoritmos (Silhueta, Calinski-Harabasz, Davies-Bouldin)
3. Projeção espacial (PCA 2D) e visualização das fronteiras dos clusters
4. Perfilamento e interpretação de negócio dos segmentos descobertos

Como executar:
    python aprendizado_nao_supervisionado.py      (leva cerca de 10 a 20 segundos)

Saídas (pasta ./resultados):
- 2-fig1_k_otimo.png
- 2-fig2_comparacao_modelos.png
- 2-fig3_perfil_segmentos.png
- resultados-nao-supervisionado.json
- resultados-nao-supervisionado.txt

Dependências: numpy, matplotlib, scikit-learn (o restante é biblioteca padrão).
"""

import json
import os
import time
import urllib.request
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
from sklearn.cluster import (  # pylint: disable=wrong-import-position
    DBSCAN, AgglomerativeClustering, KMeans)
from sklearn.datasets import make_blobs  # pylint: disable=wrong-import-position
from sklearn.decomposition import PCA  # pylint: disable=wrong-import-position
from sklearn.metrics import (  # pylint: disable=wrong-import-position
    calinski_harabasz_score, davies_bouldin_score, silhouette_samples,
    silhouette_score)
from sklearn.mixture import GaussianMixture  # pylint: disable=wrong-import-position
from sklearn.preprocessing import StandardScaler  # pylint: disable=wrong-import-position

warnings.filterwarnings("ignore")

SAIDA = "resultados"
os.makedirs(SAIDA, exist_ok=True)
SEMENTE = 42


# =====================================================================
# PARTE 1 - CARREGAMENTO E PRÉ-PROCESSAMENTO DOS DADOS
# =====================================================================
def carregar_dados():
    """Carrega a base pública Mall Customers (200 clientes). Caso o ambiente
    esteja sem acesso à internet, gera uma base equivalente com os mesmos
    5 arquétipos clássicos de consumo."""
    url = (
        "https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ"
        "/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20"
        "Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv"
    )
    nomes_attr = ["Idade", "Renda Anual (k$)", "Pontuação de Gastos (1-100)"]
    origem = "Repositório Público (Mall_Customers.csv)"

    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            linhas = resp.read().decode("utf-8").splitlines()[1:]
        dados = []
        for linha in linhas:
            partes = linha.strip().split(",")
            # Colunas: CustomerID, Genre, Age, Annual Income (k$), Spending Score
            dados.append([float(partes[2]), float(partes[3]), float(partes[4])])
        x = np.array(dados, dtype=float)
    except Exception:
        origem = "Base Sintética Equivalente (5 perfis de consumo)"
        centros = [
            [45, 26, 20],  # Renda baixa, gasto baixo
            [25, 26, 79],  # Renda baixa, gasto alto
            [43, 55, 50],  # Renda média, gasto médio
            [33, 86, 82],  # Renda alta, gasto alto (VIP)
            [41, 88, 17],  # Renda alta, gasto baixo (poupadores)
        ]
        x, _ = make_blobs(
            n_samples=200, centers=centros,
            cluster_std=[6.5, 5.5, 7.0, 5.0, 6.0], random_state=SEMENTE
        )
        x[:, 0] = np.clip(np.round(x[:, 0]), 18, 70)
        x[:, 1] = np.clip(np.round(x[:, 1]), 15, 137)
        x[:, 2] = np.clip(np.round(x[:, 2]), 1, 99)

    escalonador = StandardScaler()
    x_esc = escalonador.fit_transform(x)
    return x, x_esc, escalonador, nomes_attr, origem


def avaliar_agrupamento(x_esc, rotulos, tempo_ms):
    """Calcula métricas internas de validação (não exigem rótulos reais):
    - Silhueta [-1, 1]: quanto maior, mais coesos e separados são os grupos.
    - Calinski-Harabasz: razão entre dispersão inter-grupos e intra-grupo (maior é melhor).
    - Davies-Bouldin: similaridade média entre cada grupo e seu vizinho (menor é melhor).
    """
    mascara_validos = rotulos != -1  # ignora ruído do DBSCAN se houver
    grupos_unicos = np.unique(rotulos[mascara_validos])
    n_grupos = len(grupos_unicos)
    n_ruido = int((rotulos == -1).sum())

    if n_grupos < 2:
        return dict(grupos=n_grupos, ruido=n_ruido, silhueta=-1.0,
                    calinski=0.0, davies=99.0, tempo_ms=tempo_ms)

    sil = float(silhouette_score(x_esc[mascara_validos], rotulos[mascara_validos]))
    cal = float(calinski_harabasz_score(x_esc[mascara_validos], rotulos[mascara_validos]))
    dav = float(davies_bouldin_score(x_esc[mascara_validos], rotulos[mascara_validos]))
    return dict(grupos=n_grupos, ruido=n_ruido, silhueta=sil,
                calinski=cal, davies=dav, tempo_ms=tempo_ms)


# =====================================================================
# PARTE 2 - EXPERIMENTOS, GRÁFICOS E ARQUIVOS DE SAÍDA
# =====================================================================
def main():
    """Executa os experimentos de clusterização, gera figuras e salva resultados."""
    todos = {}
    linhas = []

    def log(msg=""):
        print(msg)
        linhas.append(msg)

    x, x_esc, _, nomes_attr, origem = carregar_dados()
    log(f"=== Base: {len(x)} clientes, {x.shape[1]} atributos ({origem}) ===")
    for i, nome in enumerate(nomes_attr):
        log(f"  {nome:28s}: média={x[:, i].mean():.1f} | "
            f"desvio={x[:, i].std():.1f} | min={x[:, i].min():.0f} | max={x[:, i].max():.0f}")

    todos["base"] = dict(
        origem=origem,
        amostras=int(len(x)),
        atributos=nomes_attr,
        estatisticas={
            nomes_attr[i]: dict(
                media=float(x[:, i].mean()),
                desvio=float(x[:, i].std()),
                min=float(x[:, i].min()),
                max=float(x[:, i].max()),
            )
            for i in range(len(nomes_attr))
        },
    )

    # ---------- Experimento 1: escolha do número de grupos k ----------
    log("\n=== Experimento 1: seleção de k (K-Means, k=2..10) ===")
    ks = list(range(2, 11))
    inercias, silhuetas = [], []
    todos["selecao_k"] = {}

    for k in ks:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEMENTE).fit(x_esc)
        inercia = float(km.inertia_)
        sil = float(silhouette_score(x_esc, km.labels_))
        inercias.append(inercia)
        silhuetas.append(sil)
        todos["selecao_k"][str(k)] = dict(inercia=inercia, silhueta=sil)
        log(f"k={k:<2d} | Inércia (WCSS)={inercia:7.2f} | Silhueta={sil:.4f}")

    k_otimo = ks[int(np.argmax(silhuetas))]
    log(f"Melhor k pelo índice de Silhueta: k={k_otimo} (Silhueta={max(silhuetas):.4f})")
    todos["k_otimo"] = int(k_otimo)

    # Figura 1: Cotovelo e Silhueta
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].plot(ks, inercias, marker="o", color="#4C78A8", lw=2)
    axs[0].axvline(k_otimo, color="#D62728", linestyle="--", lw=1.2,
                   label=f"k escolhido = {k_otimo}")
    axs[0].set_xlabel("Número de clusters (k)")
    axs[0].set_ylabel("Inércia (Soma dos Quadrados Intra-cluster)")
    axs[0].set_title("Método do Cotovelo (Elbow)", fontsize=10)
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)

    axs[1].plot(ks, silhuetas, marker="s", color="#54A24B", lw=2)
    axs[1].axvline(k_otimo, color="#D62728", linestyle="--", lw=1.2,
                   label=f"Máximo em k = {k_otimo}")
    axs[1].set_xlabel("Número de clusters (k)")
    axs[1].set_ylabel("Coeficiente de Silhueta médio")
    axs[1].set_title("Análise de Silhueta por k", fontsize=10)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/2-fig1_k_otimo.png", dpi=170)
    plt.close()

    # ---------- Experimento 2: comparação entre algoritmos ----------
    log(f"\n=== Experimento 2: comparação entre 4 paradigmas (k={k_otimo}) ===")
    algoritmos = {
        "K-Means": lambda: KMeans(n_clusters=k_otimo, n_init=20, random_state=SEMENTE).fit_predict(x_esc),
        "Hierárquico (Ward)": lambda: AgglomerativeClustering(n_clusters=k_otimo, linkage="ward").fit_predict(x_esc),
        "GMM (Gaussiano)": lambda: GaussianMixture(n_components=k_otimo, n_init=10, random_state=SEMENTE).fit_predict(x_esc),
        "DBSCAN (eps=0.55)": lambda: DBSCAN(eps=0.55, min_samples=5).fit_predict(x_esc),
    }

    todos["comparacao"] = {}
    rotulos_modelos = {}
    for nome, fn in algoritmos.items():
        t0 = time.perf_counter()
        rot = fn()
        tempo_ms = (time.perf_counter() - t0) * 1000
        met = avaliar_agrupamento(x_esc, rot, tempo_ms)
        todos["comparacao"][nome] = met
        rotulos_modelos[nome] = rot
        log(f"{nome:20s} grupos={met['grupos']} (ruído={met['ruido']:2d}) | "
            f"Silhueta={met['silhueta']:.4f} | CH={met['calinski']:6.1f} | "
            f"DB={met['davies']:.4f} | {met['tempo_ms']:.2f} ms")

    # Projeção PCA para visualização 2D
    pca = PCA(n_components=2, random_state=SEMENTE)
    x_pca = pca.fit_transform(x_esc)
    var_exp = pca.explained_variance_ratio_ * 100
    todos["pca_variancia_pct"] = [float(var_exp[0]), float(var_exp[1])]
    log(f"\nVariância explicada pelo PCA (2 componentes): "
        f"PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}% (Total={var_exp.sum():.1f}%)")

    # Figura 2: Comparação espacial (PCA) dos 4 algoritmos
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
    cores = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2", "#72B7B2"]
    for ax, (nome, rot) in zip(axs, rotulos_modelos.items()):
        for c in np.unique(rot):
            mask = rot == c
            if c == -1:
                ax.scatter(x_pca[mask, 0], x_pca[mask, 1], c="#999999",
                           marker="x", s=25, label="Ruído")
            else:
                ax.scatter(x_pca[mask, 0], x_pca[mask, 1],
                           c=cores[c % len(cores)], s=28, alpha=0.85, label=f"G{c}")
        sil = todos["comparacao"][nome]["silhueta"]
        ax.set_title(f"{nome}\nSilhueta = {sil:.3f}", fontsize=9)
        ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}%)", fontsize=8)
        if ax == axs[0]:
            ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}%)", fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/2-fig2_comparacao_modelos.png", dpi=170)
    plt.close()

    # ---------- Experimento 3: perfilamento do melhor modelo ----------
    melhor_nome = max(todos["comparacao"], key=lambda n: todos["comparacao"][n]["silhueta"])
    rot_melhor = rotulos_modelos[melhor_nome]
    log(f"\n=== Experimento 3: perfilamento dos grupos ({melhor_nome}) ===")

    todos["perfis"] = {}
    for c in sorted(np.unique(rot_melhor)):
        mask = rot_melhor == c
        sub = x[mask]
        medias = sub.mean(axis=0)
        todos["perfis"][f"Grupo_{c}"] = dict(
            tamanho=int(mask.sum()),
            percentual=float(100 * mask.mean()),
            idade_media=float(medias[0]),
            renda_media=float(medias[1]),
            gasto_medio=float(medias[2]),
        )
        log(f"Grupo {c} (n={mask.sum():2d}, {100*mask.mean():4.1f}%): "
            f"Idade={medias[0]:4.1f} anos | Renda={medias[1]:5.1f} k$ | "
            f"Gasto={medias[2]:4.1f}/100")

    # Figura 3: Dispersão Renda x Gasto, Silhueta por amostra e Perfil Médio
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))

    # Subplot 1: Renda Anual x Pontuação de Gastos (espaço original)
    for c in sorted(np.unique(rot_melhor)):
        mask = rot_melhor == c
        axs[0].scatter(x[mask, 1], x[mask, 2], c=cores[c % len(cores)],
                       s=35, alpha=0.85, label=f"Grupo {c} (n={mask.sum()})")
    axs[0].set_xlabel("Renda Anual (k$)")
    axs[0].set_ylabel("Pontuação de Gastos (1-100)")
    axs[0].set_title(f"Segmentação ({melhor_nome})", fontsize=9)
    axs[0].legend(fontsize=7, loc="best")
    axs[0].grid(alpha=0.3)

    # Subplot 2: Diagrama de Silhueta por amostra
    amostras_sil = silhouette_samples(x_esc, rot_melhor)
    y_inf = 10
    for c in sorted(np.unique(rot_melhor)):
        vals = np.sort(amostras_sil[rot_melhor == c])
        y_sup = y_inf + len(vals)
        axs[1].fill_betweenx(np.arange(y_inf, y_sup), 0, vals,
                             facecolor=cores[c % len(cores)], alpha=0.85)
        axs[1].text(-0.08, y_inf + 0.5 * len(vals), f"G{c}", fontsize=8)
        y_inf = y_sup + 8
    sil_media = todos["comparacao"][melhor_nome]["silhueta"]
    axs[1].axvline(sil_media, color="#D62728", linestyle="--", lw=1.2,
                   label=f"Média = {sil_media:.3f}")
    axs[1].set_xlabel("Coeficiente de Silhueta")
    axs[1].set_yticks([])
    axs[1].set_title("Coesão interna por grupo", fontsize=9)
    axs[1].legend(fontsize=7, loc="lower right")
    axs[1].grid(alpha=0.3, axis="x")

    # Subplot 3: Barras comparando médias dos atributos por grupo
    grupos_ord = sorted(np.unique(rot_melhor))
    pos = np.arange(len(grupos_ord))
    larg = 0.25
    for idx_attr, (nome_a, cor_a) in enumerate(
        zip(["Idade", "Renda (k$)", "Gasto (1-100)"], ["#4C78A8", "#54A24B", "#F58518"])
    ):
        vals = [x[rot_melhor == c, idx_attr].mean() for c in grupos_ord]
        axs[2].bar(pos + (idx_attr - 1) * larg, vals, larg, color=cor_a, label=nome_a)
    axs[2].set_xticks(pos)
    axs[2].set_xticklabels([f"G{c}" for c in grupos_ord], fontsize=8)
    axs[2].set_ylabel("Valor médio")
    axs[2].set_title("Perfil médio por segmento", fontsize=9)
    axs[2].legend(fontsize=7)
    axs[2].grid(alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/2-fig3_perfil_segmentos.png", dpi=170)
    plt.close()

    # ---------- Arquivos de saída ----------
    with open(f"{SAIDA}/resultados-nao-supervisionado.json", "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)
    with open(f"{SAIDA}/resultados-nao-supervisionado.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO DE RESULTADOS - PROJETO 2: APRENDIZADO NÃO SUPERVISIONADO\n")
        f.write("=" * 70 + "\n\n" + "\n".join(linhas) + "\n")

    print(f"\nArquivos salvos com sucesso na pasta ./{SAIDA}:\n"
          "  - 2-fig1_k_otimo.png\n"
          "  - 2-fig2_comparacao_modelos.png\n"
          "  - 2-fig3_perfil_segmentos.png\n"
          "  - resultados-nao-supervisionado.json\n"
          "  - resultados-nao-supervisionado.txt\n")


if __name__ == "__main__":
    main()
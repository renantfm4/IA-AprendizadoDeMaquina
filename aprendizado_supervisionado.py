# -*- coding: utf-8 -*-
"""PROJETO 1 - APRENDIZADO SUPERVISIONADO (Aprendizado de Máquina)

=====================================================
Problema: diagnóstico de câncer de mama. Dadas 30 medidas numéricas extraídas
de imagens de núcleos celulares (base pública "Breast Cancer Wisconsin
Diagnostic", do repositório UCI), classificar o tumor como MALIGNO ou
BENIGNO. É um problema de classificação binária supervisionada: o algoritmo
aprende a partir de exemplos já rotulados por especialistas.

Foram comparados modelos clássicos (sem redes neurais):
- k-vizinhos mais próximos (KNN)
- Naive Bayes Gaussiano
- Regressão Logística
- Árvore de Decisão
- Floresta Aleatória (Random Forest)
- Máquina de Vetores de Suporte (SVM com kernel RBF)
- Gradient Boosting

Experimentos:
1. Comparação dos 7 modelos (validação cruzada + conjunto de teste)
2. Ajuste de hiperparâmetros (busca em grade com validação cruzada)
3. Efeito dos parâmetros (k do KNN, profundidade da árvore, C do SVM,
   nº de árvores) e da padronização dos atributos
4. Análise do melhor modelo (matriz de confusão, curva ROC, importância)

Como executar:
    python aprendizado_supervisionado.py      (leva cerca de 1 a 3 minutos)

Saídas (pasta ./resultados):
- 1-fig1_comparacao.png
- 1-fig2_parametros.png
- 1-fig3_melhor_modelo.png
- resultados-supervisionado.json
- resultados-supervisionado.txt

Dependências: numpy, matplotlib, scikit-learn (o restante é biblioteca padrão).
"""

import json
import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")  # backend sem janela (salva direto em arquivo)
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
from sklearn.datasets import load_breast_cancer  # pylint: disable=wrong-import-position
from sklearn.ensemble import (  # pylint: disable=wrong-import-position
    GradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression  # pylint: disable=wrong-import-position
from sklearn.metrics import (  # pylint: disable=wrong-import-position
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (  # pylint: disable=wrong-import-position
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_score,
    train_test_split)
from sklearn.naive_bayes import GaussianNB  # pylint: disable=wrong-import-position
from sklearn.neighbors import KNeighborsClassifier  # pylint: disable=wrong-import-position
from sklearn.pipeline import make_pipeline  # pylint: disable=wrong-import-position
from sklearn.preprocessing import StandardScaler  # pylint: disable=wrong-import-position
from sklearn.svm import SVC  # pylint: disable=wrong-import-position
from sklearn.tree import DecisionTreeClassifier  # pylint: disable=wrong-import-position

warnings.filterwarnings("ignore")  # oculta avisos de versão do scikit-learn

SAIDA = "resultados"
os.makedirs(SAIDA, exist_ok=True)
SEMENTE = 42

# Validação cruzada: 5 dobras repetidas 4 vezes = 20 avaliações por modelo
CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=4, random_state=SEMENTE)


# =====================================================================
# PARTE 1 - DADOS E MODELOS
# =====================================================================
def carregar_dados():
    """Carrega a base e separa 80% para treino e 20% para teste (estratificado,
    mantendo a proporção de malignos e benignos nos dois conjuntos). O conjunto
    de teste só é usado no final, para a avaliação dos modelos já escolhidos."""
    base = load_breast_cancer()
    # No sklearn, a classe 0 é "maligno" e 1 é "benigno"; invertemos para que
    # a classe positiva (1) seja o tumor MALIGNO, o caso que mais importa achar.
    x, y = base.data, 1 - base.target
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=SEMENTE)
    return x_tr, x_te, y_tr, y_te, list(base.feature_names)


def criar_modelos():
    """Dicionário com os 7 classificadores. Os que dependem de distâncias ou
    de gradiente (KNN, regressão logística, SVM) recebem padronização dos
    atributos (média 0, desvio 1) dentro de um pipeline, para que o escalonamento
    seja aprendido só nos dados de treino de cada dobra (sem vazamento)."""
    return {
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "Naive Bayes": GaussianNB(),
        "Regressão Logística": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)),
        "Árvore de Decisão": DecisionTreeClassifier(random_state=SEMENTE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=SEMENTE),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(probability=True, random_state=SEMENTE)),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEMENTE),
    }


def avaliar_teste(modelo, x_tr, y_tr, x_te, y_te):
    """Treina no conjunto de treino e mede as métricas no conjunto de teste.
    Retorna (métricas, probabilidades de maligno, predições, tempo de treino)."""
    t0 = time.perf_counter()
    modelo.fit(x_tr, y_tr)
    tempo = time.perf_counter() - t0
    pred = modelo.predict(x_te)
    prob = modelo.predict_proba(x_te)[:, 1]
    met = dict(acuracia=float(accuracy_score(y_te, pred)),
               precisao=float(precision_score(y_te, pred)),
               recall=float(recall_score(y_te, pred)),
               f1=float(f1_score(y_te, pred)),
               auc=float(roc_auc_score(y_te, prob)),
               tempo_ms=float(tempo * 1000))
    return met, prob, pred


def cv_acuracia(modelo, x, y):
    """Acurácia média e desvio em validação cruzada 5x4 (20 avaliações)."""
    pontos = cross_val_score(modelo, x, y, cv=CV, scoring="accuracy")
    return float(pontos.mean() * 100), float(pontos.std() * 100)


# =====================================================================
# PARTE 2 - EXPERIMENTOS, GRÁFICOS E ARQUIVOS DE SAÍDA
# =====================================================================
def main():
    """Executa os experimentos, gera as figuras e salva os resultados."""
    todos = {}
    linhas = []

    def log(msg=""):
        print(msg)
        linhas.append(msg)

    x_tr, x_te, y_tr, y_te, nomes_attr = carregar_dados()
    log(f"=== Base: {len(x_tr) + len(x_te)} amostras, {x_tr.shape[1]} atributos ===")
    log(f"Treino: {len(x_tr)} ({y_tr.sum()} malignos) | "
        f"Teste: {len(x_te)} ({y_te.sum()} malignos)")
    todos["base"] = dict(amostras=len(x_tr) + len(x_te), atributos=x_tr.shape[1],
                         treino=len(x_tr), teste=len(x_te),
                         malignos_treino=int(y_tr.sum()),
                         malignos_teste=int(y_te.sum()))
    # Referência: classificador que sempre responde a classe mais frequente
    prop_benigno = 100 * (1 - y_tr.mean())
    log(f"Referência (sempre 'benigno'): {prop_benigno:.2f}% de acurácia")
    todos["base"]["referencia_pct"] = float(prop_benigno)

    # ---------- Experimento 1: comparação dos modelos ----------
    log("\n=== Experimento 1: comparação dos modelos ===")
    modelos = criar_modelos()
    todos["comparacao"] = {}
    probs, preds = {}, {}
    for nome, modelo in modelos.items():
        cv_m, cv_d = cv_acuracia(modelo, x_tr, y_tr)
        met, prob, pred = avaliar_teste(modelo, x_tr, y_tr, x_te, y_te)
        met.update(cv_media=cv_m, cv_desvio=cv_d)
        todos["comparacao"][nome] = met
        probs[nome], preds[nome] = prob, pred
        log(f"{nome:20s} CV={cv_m:5.2f}±{cv_d:.2f}% | teste: acc={100*met['acuracia']:.2f}% "
            f"prec={100*met['precisao']:.2f}% rec={100*met['recall']:.2f}% "
            f"F1={100*met['f1']:.2f}% AUC={met['auc']:.4f} | {met['tempo_ms']:.1f} ms")

    # Figura 1: acurácia (CV e teste) e tempo de treino
    nomes = list(modelos)
    pos = np.arange(len(nomes))
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].bar(pos - 0.2, [todos["comparacao"][n]["cv_media"] for n in nomes], 0.4,
               yerr=[todos["comparacao"][n]["cv_desvio"] for n in nomes], capsize=3,
               color="#4C78A8", label="Validação cruzada (5x4)")
    axs[0].bar(pos + 0.2, [100 * todos["comparacao"][n]["acuracia"] for n in nomes],
               0.4, color="#F58518", label="Conjunto de teste")
    axs[0].set_xticks(pos)
    axs[0].set_xticklabels(nomes, rotation=30, ha="right", fontsize=8)
    axs[0].set_ylim(85, 100.5)
    axs[0].set_ylabel("Acurácia (%)")
    axs[0].set_title("Acurácia por modelo", fontsize=10)
    axs[0].legend(fontsize=7, loc="lower right")
    axs[0].grid(alpha=0.3, axis="y")
    axs[1].bar(pos, [todos["comparacao"][n]["tempo_ms"] for n in nomes], color="#54A24B")
    axs[1].set_yscale("log")
    axs[1].set_xticks(pos)
    axs[1].set_xticklabels(nomes, rotation=30, ha="right", fontsize=8)
    axs[1].set_ylabel("Tempo de treino (ms, escala log)")
    axs[1].set_title("Custo de treinamento", fontsize=10)
    axs[1].grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(f"{SAIDA}/1-fig1_comparacao.png", dpi=170)
    plt.close()

    # ---------- Experimento 2: ajuste de hiperparâmetros ----------
    log("\n=== Experimento 2: ajuste de hiperparâmetros (GridSearchCV, 5 dobras) ===")
    grades = {
        "SVM (RBF)": (
            make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEMENTE)),
            {"svc__C": [0.1, 1, 10, 100],
             "svc__gamma": ["scale", 0.001, 0.01, 0.1]}),
        "Random Forest": (
            RandomForestClassifier(random_state=SEMENTE),
            {"n_estimators": [100, 300],
             "max_depth": [None, 5, 10],
             "max_features": ["sqrt", "log2", 0.5]}),
        "Regressão Logística": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}),
    }
    todos["ajuste"] = {}
    ajustados = {}
    for nome, (modelo, grade) in grades.items():
        busca = GridSearchCV(modelo, grade, cv=StratifiedKFold(
            5, shuffle=True, random_state=SEMENTE), scoring="accuracy")
        busca.fit(x_tr, y_tr)
        melhor = busca.best_estimator_
        # Validação cruzada repetida do modelo ajustado (para comparar com o padrão)
        cv_m, cv_d = cv_acuracia(melhor, x_tr, y_tr)
        met, prob, pred = avaliar_teste(melhor, x_tr, y_tr, x_te, y_te)
        met.update(cv_media=cv_m, cv_desvio=cv_d,
                   parametros={k: (v if isinstance(v, (str, int, float, type(None)))
                                   else str(v))
                               for k, v in busca.best_params_.items()},
                   combinacoes=len(busca.cv_results_["params"]))
        todos["ajuste"][nome] = met
        ajustados[nome] = (melhor, prob, pred)
        log(f"{nome:20s} melhores={met['parametros']} ({met['combinacoes']} combinações) | "
            f"CV={cv_m:.2f}±{cv_d:.2f}% | teste: acc={100*met['acuracia']:.2f}% "
            f"rec={100*met['recall']:.2f}% AUC={met['auc']:.4f}")

    # ---------- Experimento 3: efeito dos parâmetros ----------
    log("\n=== Experimento 3: efeito dos parâmetros (validação cruzada 5x4) ===")
    todos["parametros"] = {}
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))

    # 3a. k do KNN
    ks = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51]
    res = [cv_acuracia(make_pipeline(StandardScaler(), KNeighborsClassifier(k)),
                       x_tr, y_tr) for k in ks]
    todos["parametros"]["KNN: k"] = {str(k): dict(media=m, desvio=d)
                                     for k, (m, d) in zip(ks, res)}
    log("-- KNN: número de vizinhos k --")
    for k, (m, d) in zip(ks, res):
        log(f"k={k:<3d} CV={m:.2f}±{d:.2f}%")
    axs[0].errorbar(ks, [r[0] for r in res], yerr=[r[1] for r in res],
                    marker="o", color="#4C78A8", capsize=3)
    axs[0].set_xlabel("k (vizinhos)")
    axs[0].set_ylabel("Acurácia CV (%)")
    axs[0].set_title("KNN: efeito de k", fontsize=10)

    # 3b. profundidade da árvore: treino x validação (sobreajuste)
    profs = [1, 2, 3, 4, 5, 6, 8, 10, 15]
    tr_acc, cv_acc = [], []
    log("-- Árvore de Decisão: profundidade máxima --")
    for p in profs:
        arv = DecisionTreeClassifier(max_depth=p, random_state=SEMENTE)
        m, d = cv_acuracia(arv, x_tr, y_tr)
        tr = 100 * arv.fit(x_tr, y_tr).score(x_tr, y_tr)
        tr_acc.append(tr)
        cv_acc.append(m)
        log(f"profundidade={p:<3d} treino={tr:.2f}% CV={m:.2f}±{d:.2f}%")
    todos["parametros"]["Árvore: profundidade"] = {
        str(p): dict(treino=t, cv=c) for p, t, c in zip(profs, tr_acc, cv_acc)}
    axs[1].plot(profs, tr_acc, marker="o", color="#D62728", label="Treino")
    axs[1].plot(profs, cv_acc, marker="o", color="#4C78A8", label="Validação cruzada")
    axs[1].set_xlabel("Profundidade máxima")
    axs[1].set_title("Árvore: sobreajuste", fontsize=10)
    axs[1].legend(fontsize=7)

    # 3c. C do SVM
    cs = [0.01, 0.1, 1, 10, 100, 1000]
    res = [cv_acuracia(make_pipeline(StandardScaler(), SVC(C=c)), x_tr, y_tr)
           for c in cs]
    todos["parametros"]["SVM: C"] = {str(c): dict(media=m, desvio=d)
                                     for c, (m, d) in zip(cs, res)}
    log("-- SVM (RBF): parâmetro de regularização C --")
    for c, (m, d) in zip(cs, res):
        log(f"C={c:<7} CV={m:.2f}±{d:.2f}%")
    axs[2].errorbar(cs, [r[0] for r in res], yerr=[r[1] for r in res],
                    marker="o", color="#B279A2", capsize=3)
    axs[2].set_xscale("log")
    axs[2].set_xlabel("C (escala log)")
    axs[2].set_title("SVM: efeito de C", fontsize=10)

    # 3d. nº de árvores da Random Forest
    arvores = [1, 5, 10, 25, 50, 100, 200, 400]
    res = [cv_acuracia(RandomForestClassifier(n_estimators=n, random_state=SEMENTE),
                       x_tr, y_tr) for n in arvores]
    todos["parametros"]["Random Forest: árvores"] = {
        str(n): dict(media=m, desvio=d) for n, (m, d) in zip(arvores, res)}
    log("-- Random Forest: número de árvores --")
    for n, (m, d) in zip(arvores, res):
        log(f"árvores={n:<4d} CV={m:.2f}±{d:.2f}%")
    axs[3].errorbar(arvores, [r[0] for r in res], yerr=[r[1] for r in res],
                    marker="o", color="#54A24B", capsize=3)
    axs[3].set_xscale("log")
    axs[3].set_xlabel("Nº de árvores (escala log)")
    axs[3].set_title("Random Forest: nº de árvores", fontsize=10)
    for ax in axs:
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{SAIDA}/1-fig2_parametros.png", dpi=170)
    plt.close()

    # 3e. efeito da padronização dos atributos
    log("-- Efeito da padronização dos atributos --")
    todos["padronizacao"] = {}
    pares = {
        "KNN (k=5)": (KNeighborsClassifier(5),
                      make_pipeline(StandardScaler(), KNeighborsClassifier(5))),
        "SVM (RBF)": (SVC(), make_pipeline(StandardScaler(), SVC())),
        "Regressão Logística": (
            LogisticRegression(max_iter=5000),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=SEMENTE),
            make_pipeline(StandardScaler(), RandomForestClassifier(
                n_estimators=200, random_state=SEMENTE))),
    }
    for nome, (sem, com) in pares.items():
        m0, d0 = cv_acuracia(sem, x_tr, y_tr)
        m1, d1 = cv_acuracia(com, x_tr, y_tr)
        todos["padronizacao"][nome] = dict(sem=m0, sem_desvio=d0, com=m1, com_desvio=d1)
        log(f"{nome:20s} sem={m0:.2f}±{d0:.2f}% | com={m1:.2f}±{d1:.2f}% "
            f"| ganho={m1-m0:+.2f} p.p.")

    # ---------- Experimento 4: análise do melhor modelo ----------
    # O melhor modelo é escolhido pela validação cruzada (nunca pelo teste)
    candidatos = {**{n: (modelos[n], todos["comparacao"][n]["cv_media"],
                         probs[n], preds[n]) for n in modelos},
                  **{f"{n} (ajustado)": (ajustados[n][0], todos["ajuste"][n]["cv_media"],
                                         ajustados[n][1], ajustados[n][2])
                     for n in ajustados}}
    nome_melhor = max(candidatos, key=lambda n: candidatos[n][1])
    modelo_melhor, cv_melhor, _, pred_melhor = candidatos[nome_melhor]
    log(f"\n=== Experimento 4: melhor modelo pela validação cruzada: "
        f"{nome_melhor} (CV={cv_melhor:.2f}%) ===")
    tn = int(((pred_melhor == 0) & (y_te == 0)).sum())
    fp = int(((pred_melhor == 1) & (y_te == 0)).sum())
    fn = int(((pred_melhor == 0) & (y_te == 1)).sum())
    tp = int(((pred_melhor == 1) & (y_te == 1)).sum())
    log(f"Matriz de confusão no teste: VN={tn} FP={fp} FN={fn} VP={tp}")
    todos["melhor"] = dict(nome=nome_melhor, cv=cv_melhor, vn=tn, fp=fp, fn=fn, vp=tp)

    # Figura 3: matriz de confusão, curvas ROC e importância dos atributos
    rf = RandomForestClassifier(n_estimators=300, random_state=SEMENTE).fit(x_tr, y_tr)
    imp = rf.feature_importances_
    top = np.argsort(imp)[::-1][:8]
    todos["importancia"] = {nomes_attr[i]: float(imp[i]) for i in top}
    log("Atributos mais importantes (Random Forest): " +
        ", ".join(f"{nomes_attr[i]} ({100*imp[i]:.1f}%)" for i in top))

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred_melhor, display_labels=["benigno", "maligno"], ax=axs[0],
        cmap="Blues", colorbar=False)
    axs[0].set_xlabel("Classe prevista")
    axs[0].set_ylabel("Classe real")
    axs[0].set_title(f"Matriz de confusão (teste)\n{nome_melhor}", fontsize=9)
    for nome in ("KNN (k=5)", "Árvore de Decisão", "Random Forest", "SVM (RBF)",
                 "Regressão Logística"):
        fpr, tpr, _ = roc_curve(y_te, probs[nome])
        axs[1].plot(fpr, tpr, label=f"{nome} ({todos['comparacao'][nome]['auc']:.3f})")
    axs[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[1].set_xlabel("Taxa de falsos positivos")
    axs[1].set_ylabel("Taxa de verdadeiros positivos")
    axs[1].set_title("Curvas ROC (AUC entre parênteses)", fontsize=9)
    axs[1].legend(fontsize=7, loc="lower right")
    axs[1].grid(alpha=0.3)
    axs[2].barh([nomes_attr[i] for i in top][::-1], 100 * imp[top][::-1], color="#4C78A8")
    axs[2].set_xlabel("Importância (%)")
    axs[2].set_title("Atributos mais importantes (Random Forest)", fontsize=9)
    axs[2].tick_params(axis="y", labelsize=7)
    plt.tight_layout()
    plt.savefig(f"{SAIDA}/1-fig3_melhor_modelo.png", dpi=170)
    plt.close()

    # ---------- Arquivos de saída ----------
    with open(f"{SAIDA}/resultados-supervisionado.json", "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)
    with open(f"{SAIDA}/resultados-supervisionado.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO DE RESULTADOS - PROJETO 1: APRENDIZADO SUPERVISIONADO\n")
        f.write("=" * 70 + "\n\n" + "\n".join(linhas) + "\n")
    print(f"\nArquivos salvos com sucesso na pasta ./{SAIDA}:\n"
          "  - 1-fig1_comparacao.png\n"
          "  - 1-fig2_parametros.png\n"
          "  - 1-fig3_melhor_modelo.png\n"
          "  - resultados-supervisionado.json\n"
          "  - resultados-supervisionado.txt\n")


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
"""PROJETO 4 - DEEP LEARNING (Aprendizado de Máquina)

=====================================================
Problema: reconhecimento óptico de dígitos manuscritos (0 a 9) utilizando a
base pública clássica MNIST (Modified National Institute of Standards and
Technology). Cada amostra é uma imagem em tons de cinza de 28x28 pixels
(784 atributos), totalizando 10 classes balanceadas.

Arquiteturas avaliadas:
- Baseline Rasa: Perceptron Multicamadas simples (1 camada oculta, 64 neurônios)
- Arquitetura Deep Learning Principal: Rede Neural Convolucional (CNN) inspirada
  na LeNet-5 (2 blocos Conv2D + ReLU + MaxPool2D seguidos de camadas densas
  com Dropout), treinada com otimizador Adam.
  (Nota: caso o PyTorch não esteja instalado no ambiente, o script executa
  automaticamente uma Rede Neural Profunda MLP de 3 camadas ocultas via
  scikit-learn mantendo o mesmo protocolo experimental).

Experimentos:
1. Visualização de amostras da base MNIST e distribuição das 10 classes
2. Curvas de aprendizado por época (perda e acurácia em treino e validação)
3. Comparação entre modelo raso e arquitetura profunda no conjunto de teste
4. Matriz de confusão (10x10), métricas por dígito e análise de erros difíceis

Como executar:
    python deep_learning.py      (leva cerca de 30 a 90 segundos)

Saídas (pasta ./resultados):
- 4-fig1_amostras_mnist.png
- 4-fig2_curvas_treino.png
- 4-fig3_avaliacao_teste.png
- resultados-deep-learning.json
- resultados-deep-learning.txt

Dependências: numpy, matplotlib, scikit-learn (opcional: torch para CNN LeNet-5).
"""

import json
import os
import time
import urllib.error
import urllib.request
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position
from sklearn.datasets import load_digits  # pylint: disable=wrong-import-position
from sklearn.metrics import (  # pylint: disable=wrong-import-position
    ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)
from sklearn.model_selection import train_test_split  # pylint: disable=wrong-import-position
from sklearn.neural_network import MLPClassifier  # pylint: disable=wrong-import-position

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TEM_TORCH = True
except ImportError:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    TEM_TORCH = False

SAIDA = "resultados"
os.makedirs(SAIDA, exist_ok=True)
SEMENTE = 42
np.random.seed(SEMENTE)
if TEM_TORCH:
    torch.manual_seed(SEMENTE)


# =====================================================================
# PARTE 1 - CARREGAMENTO DA BASE PÚBLICA MNIST
# =====================================================================
def carregar_mnist(max_amostras=15000):
    """Baixa o arquivo compacto oficial mnist.npz (~11 MB, com cache local) e
    normaliza pixels em [0, 1]. Usa subconjunto estratificado de 15.000 imagens
    para treino rápido em CPU sem perda de representatividade."""
    cache_local = os.path.join(SAIDA, "mnist.npz")
    url_mnist = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

    try:
        if not os.path.exists(cache_local):
            print("Baixando base MNIST (11 MB)...")
            urllib.request.urlretrieve(url_mnist, cache_local)
        with np.load(cache_local) as dados:
            x_total = np.concatenate([dados["x_train"], dados["x_test"]], axis=0)
            y_total = np.concatenate([dados["y_train"], dados["y_test"]], axis=0)
        x_total = x_total.reshape(-1, 784).astype(np.float32) / 255.0
        y_total = y_total.astype(np.int64)
        lado = 28
        nome_base = "MNIST 28x28 (Repositório Público)"

        x_sub, _, y_sub, _ = train_test_split(
            x_total, y_total, train_size=max_amostras, stratify=y_total, random_state=SEMENTE
        )
    except (urllib.error.URLError, OSError, ValueError):
        digits = load_digits()
        x_sub = digits.data.astype(np.float32) / 16.0
        y_sub = digits.target.astype(np.int64)
        lado = 8
        nome_base = "Digits 8x8 (Fallback offline)"

    # 70% treino, 15% validação, 15% teste
    x_tr, x_temp, y_tr, y_temp = train_test_split(
        x_sub, y_sub, test_size=0.30, stratify=y_sub, random_state=SEMENTE
    )
    x_val, x_te, y_val, y_te = train_test_split(
        x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEMENTE
    )
    return x_tr, x_val, x_te, y_tr, y_val, y_te, lado, nome_base


# =====================================================================
# PARTE 2 - ARQUITETURA CNN (ESTILO LENET-5 EM PYTORCH)
# =====================================================================
if TEM_TORCH:
    class LeNet5Moderna(nn.Module):
        """CNN inspirada na LeNet-5 com ativações ReLU e Dropout para regularização."""

        def __init__(self, lado_img=28):
            super().__init__()
            self.extrator = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 28x28 -> 14x14
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),  # 14x14 -> 7x7
            )
            dim_achatada = 32 * (lado_img // 4) * (lado_img // 4)
            self.classificador = nn.Sequential(
                nn.Flatten(),
                nn.Linear(dim_achatada, 128),
                nn.ReLU(),
                nn.Dropout(0.30),
                nn.Linear(128, 10),
            )

        def forward(self, x):
            """Propagação direta pela rede convolucional e classificador denso."""
            return self.classificador(self.extrator(x))
else:
    LeNet5Moderna = None


def treinar_cnn_pytorch(x_tr, y_tr, x_val, y_val, x_te, lado, epocas=10, batch_size=128):
    """Treina a CNN LeNet-5 por épocas e registra histórico de perda e acurácia."""
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = LeNet5Moderna(lado_img=lado).to(dispositivo)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3)

    t_x_tr = torch.tensor(x_tr.reshape(-1, 1, lado, lado))
    t_y_tr = torch.tensor(y_tr, dtype=torch.long)
    t_x_val = torch.tensor(x_val.reshape(-1, 1, lado, lado)).to(dispositivo)
    t_y_val = torch.tensor(y_val, dtype=torch.long).to(dispositivo)
    t_x_te = torch.tensor(x_te.reshape(-1, 1, lado, lado)).to(dispositivo)

    loader = DataLoader(TensorDataset(t_x_tr, t_y_tr), batch_size=batch_size, shuffle=True)
    hist = {"perda_tr": [], "perda_val": [], "acc_tr": [], "acc_val": []}

    t0 = time.perf_counter()
    for _ in range(epocas):
        modelo.train()
        perda_acum, acertos, total = 0.0, 0, 0
        for bx, by in loader:
            bx, by = bx.to(dispositivo), by.to(dispositivo)
            otimizador.zero_grad()
            saida = modelo(bx)
            perda = criterio(saida, by)
            perda.backward()
            otimizador.step()

            perda_acum += perda.item() * len(by)
            acertos += (saida.argmax(1) == by).sum().item()
            total += len(by)

        modelo.eval()
        with torch.no_grad():
            saida_val = modelo(t_x_val)
            perda_v = criterio(saida_val, t_y_val).item()
            acc_v = (saida_val.argmax(1) == t_y_val).float().mean().item()

        hist["perda_tr"].append(perda_acum / total)
        hist["acc_tr"].append(100.0 * acertos / total)
        hist["perda_val"].append(perda_v)
        hist["acc_val"].append(100.0 * acc_v)

    tempo_s = time.perf_counter() - t0
    modelo.eval()
    with torch.no_grad():
        logits_te = modelo(t_x_te)
        probs_te = torch.softmax(logits_te, dim=1).cpu().numpy()
        preds_te = probs_te.argmax(axis=1)

    n_params = sum(p.numel() for p in modelo.parameters())
    info = dict(
        arquitetura=f"CNN LeNet-5 Moderna (PyTorch - {dispositivo})",
        parametros_treinaveis=int(n_params),
        epocas=epocas,
        tempo_treino_s=float(tempo_s),
    )
    return preds_te, probs_te, hist, info


def treinar_mlp_profunda_sklearn(x_tr, y_tr, x_val, y_val, x_te, epocas=12):
    """Fallback de Deep Learning (Rede Neural Profunda 256-128-64) caso PyTorch
    não esteja instalado no sistema."""
    modelo = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        batch_size=128,
        max_iter=1,
        warm_start=True,
        random_state=SEMENTE,
    )
    hist = {"perda_tr": [], "perda_val": [], "acc_tr": [], "acc_val": []}
    t0 = time.perf_counter()
    for _ in range(epocas):
        modelo.fit(x_tr, y_tr)
        hist["perda_tr"].append(float(modelo.loss_))
        hist["acc_tr"].append(float(100 * modelo.score(x_tr, y_tr)))
        probs_v = np.clip(modelo.predict_proba(x_val), 1e-7, 1.0)
        perda_v = -np.mean(np.log(probs_v[np.arange(len(y_val)), y_val]))
        hist["perda_val"].append(float(perda_v))
        hist["acc_val"].append(float(100 * modelo.score(x_val, y_val)))

    tempo_s = time.perf_counter() - t0
    probs_te = modelo.predict_proba(x_te)
    preds_te = probs_te.argmax(axis=1)
    n_params = sum(w.size for w in modelo.coefs_) + sum(b.size for b in modelo.intercepts_)
    info = dict(
        arquitetura="Deep MLP (3 camadas ocultas: 256-128-64, ReLU, Adam)",
        parametros_treinaveis=int(n_params),
        epocas=epocas,
        tempo_treino_s=float(tempo_s),
    )
    return preds_te, probs_te, hist, info


# =====================================================================
# PARTE 3 - EXPERIMENTOS, GRÁFICOS E ARQUIVOS DE SAÍDA
# =====================================================================
def main():
    """Executa os experimentos de Deep Learning, gera figuras e salva resultados."""
    todos = {}
    linhas = []

    def log(msg=""):
        print(msg)
        linhas.append(msg)

    x_tr, x_val, x_te, y_tr, y_val, y_te, lado, nome_base = carregar_mnist()
    log(f"=== Base: {nome_base} ({lado}x{lado} = {lado*lado} pixels, 10 classes) ===")
    log(f"Treino: {len(x_tr)} | Validação: {len(x_val)} | Teste: {len(x_te)}")

    todos["base"] = dict(
        nome=nome_base,
        resolucao=f"{lado}x{lado}",
        treino=int(len(x_tr)),
        validacao=int(len(x_val)),
        teste=int(len(x_te)),
    )

    # Figura 1: Amostras da base MNIST (1 exemplo de cada dígito 0..9)
    fig, axs = plt.subplots(2, 5, figsize=(10, 4.2))
    for digito in range(10):
        idx = int(np.where(y_tr == digito)[0][0])
        ax = axs[digito // 5, digito % 5]
        ax.imshow(x_tr[idx].reshape(lado, lado), cmap="gray_r")
        ax.set_title(f"Classe: {digito}", fontsize=9)
        ax.axis("off")
    plt.suptitle(f"Exemplos reais da base {nome_base}", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{SAIDA}/4-fig1_amostras_mnist.png", dpi=170)
    plt.close()

    # ---------- Experimento 1: Baseline Rasa vs Arquitetura Deep Learning ----------
    log("\n=== Experimento 1: Baseline Rasa (MLP 1 camada) ===")
    t0 = time.perf_counter()
    rasa = MLPClassifier(hidden_layer_sizes=(64,), max_iter=15, random_state=SEMENTE)
    rasa.fit(x_tr, y_tr)
    tempo_rasa = time.perf_counter() - t0
    pred_rasa = rasa.predict(x_te)
    acc_rasa = float(100 * accuracy_score(y_te, pred_rasa))
    f1_rasa = float(100 * f1_score(y_te, pred_rasa, average="macro"))
    log(f"MLP Rasa (64 neurônios) | Teste: Acurácia={acc_rasa:.2f}% | "
        f"F1-Macro={f1_rasa:.2f}% | Tempo={tempo_rasa:.2f}s")

    log("\n=== Experimento 2: Treinamento da Arquitetura Deep Learning ===")
    if TEM_TORCH:
        preds_te, probs_te, hist, info_dl = treinar_cnn_pytorch(
            x_tr, y_tr, x_val, y_val, x_te, lado, epocas=10
        )
    else:
        preds_te, probs_te, hist, info_dl = treinar_mlp_profunda_sklearn(
            x_tr, y_tr, x_val, y_val, x_te, epocas=12
        )

    acc_dl = float(100 * accuracy_score(y_te, preds_te))
    f1_dl = float(100 * f1_score(y_te, preds_te, average="macro"))

    for ep in range(len(hist["perda_tr"])):
        log(f"Época {ep+1:02d}/{info_dl['epocas']:02d} | "
            f"Perda treino={hist['perda_tr'][ep]:.4f} val={hist['perda_val'][ep]:.4f} | "
            f"Acc treino={hist['acc_tr'][ep]:.2f}% val={hist['acc_val'][ep]:.2f}%")

    ganho = acc_dl - acc_rasa
    log(f"\nResultado Final ({info_dl['arquitetura']}):")
    log(f"  Parâmetros treináveis: {info_dl['parametros_treinaveis']:,}")
    log(f"  Acurácia no Teste: {acc_dl:.2f}% (ganho de {ganho:+.2f} p.p. sobre a rede rasa)")
    log(f"  F1-Score Macro:    {f1_dl:.2f}%")
    log(f"  Tempo de treino:   {info_dl['tempo_treino_s']:.2f} s")

    todos["comparacao"] = {
        "MLP Rasa (1 camada, 64)": dict(
            acuracia_teste_pct=acc_rasa, f1_macro_pct=f1_rasa, tempo_s=float(tempo_rasa)
        ),
        info_dl["arquitetura"]: dict(
            **info_dl, acuracia_teste_pct=acc_dl, f1_macro_pct=f1_dl
        ),
    }
    todos["historico_epocas"] = hist

    # Figura 2: Curvas de Perda (Loss) e Acurácia por época
    epocas_eixo = np.arange(1, len(hist["perda_tr"]) + 1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].plot(epocas_eixo, hist["perda_tr"], marker="o", color="#4C78A8", label="Treino")
    axs[0].plot(epocas_eixo, hist["perda_val"], marker="s", color="#F58518", label="Validação")
    axs[0].set_xlabel("Época")
    axs[0].set_ylabel("Entropia Cruzada (Loss)")
    axs[0].set_title("Evolução da função de perda", fontsize=10)
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)

    axs[1].plot(epocas_eixo, hist["acc_tr"], marker="o", color="#4C78A8", label="Treino")
    axs[1].plot(epocas_eixo, hist["acc_val"], marker="s", color="#54A24B", label="Validação")
    axs[1].set_xlabel("Época")
    axs[1].set_ylabel("Acurácia (%)")
    axs[1].set_title("Evolução da acurácia por época", fontsize=10)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/4-fig2_curvas_treino.png", dpi=170)
    plt.close()

    # ---------- Experimento 3: Avaliação por classe e análise de erros ----------
    log("\n=== Experimento 3: métricas por dígito no conjunto de teste ===")
    relatorio_dict = classification_report(y_te, preds_te, output_dict=True)
    todos["metricas_por_classe"] = {}
    for d in range(10):
        m = relatorio_dict[str(d)]
        todos["metricas_por_classe"][str(d)] = dict(
            precisao=float(100 * m["precision"]),
            recall=float(100 * m["recall"]),
            f1=float(100 * m["f1-score"]),
            suporte=int(m["support"]),
        )
        log(f"Dígito {d}: Precisão={100*m['precision']:5.2f}% | "
            f"Recall={100*m['recall']:5.2f}% | F1={100*m['f1-score']:5.2f}%")

    # Figura 3: Matriz de confusão 10x10 e exemplos mal classificados
    fig = plt.figure(figsize=(12.5, 4.4))
    gs = fig.add_gridspec(2, 6, width_ratios=[2.4, 2.4, 1, 1, 1, 1])

    ax_cm = fig.add_subplot(gs[:, :2])
    ConfusionMatrixDisplay.from_predictions(
        y_te, preds_te, ax=ax_cm, cmap="Blues", colorbar=False
    )
    ax_cm.set_xlabel("Classe prevista")
    ax_cm.set_ylabel("Classe real")
    ax_cm.set_title(f"Matriz de Confusão (Teste: {acc_dl:.2f}%)", fontsize=9.5)

    # 8 exemplos de erros cometidos pelo modelo para análise qualitativa
    erros_idx = np.where(preds_te != y_te)[0]
    log(f"\nTotal de erros no conjunto de teste: {len(erros_idx)} de {len(y_te)} amostras.")
    for i in range(8):
        ax_err = fig.add_subplot(gs[i // 4, 2 + (i % 4)])
        if i < len(erros_idx):
            idx = erros_idx[i]
            conf = 100 * probs_te[idx, preds_te[idx]]
            ax_err.imshow(x_te[idx].reshape(lado, lado), cmap="gray_r")
            ax_err.set_title(f"Real:{y_te[idx]} Prev:{preds_te[idx]}\n({conf:.0f}%)",
                             fontsize=7.5, color="#D62728")
        ax_err.axis("off")

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/4-fig3_avaliacao_teste.png", dpi=170)
    plt.close()

    # ---------- Arquivos de saída ----------
    with open(f"{SAIDA}/resultados-deep-learning.json", "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)
    with open(f"{SAIDA}/resultados-deep-learning.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO DE RESULTADOS - PROJETO 4: DEEP LEARNING\n")
        f.write("=" * 70 + "\n\n" + "\n".join(linhas) + "\n")

    print(f"\nArquivos salvos com sucesso na pasta ./{SAIDA}:\n"
          "  - 4-fig1_amostras_mnist.png\n"
          "  - 4-fig2_curvas_treino.png\n"
          "  - 4-fig3_avaliacao_teste.png\n"
          "  - resultados-deep-learning.json\n"
          "  - resultados-deep-learning.txt\n")


if __name__ == "__main__":
    main()
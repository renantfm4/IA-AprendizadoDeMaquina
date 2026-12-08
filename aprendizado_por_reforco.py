# -*- coding: utf-8 -*-
"""PROJETO 3 - APRENDIZADO POR REFORÇO (Aprendizado de Máquina)

=====================================================
Problema: navegação autônoma em ambiente estocástico com obstáculos
("FrozenLake 6x6" - travessia em lago congelado com buracos no gelo e piso
escorregadio). O agente parte do canto superior esquerdo (estado 0) e deve
alcançar o objetivo no canto inferior direito (estado 35) evitando cair nos
buracos. Como o piso é escorregadio, cada ação escolhida tem 80% de chance de
mover na direção desejada e 20% de deslizar perpendicularmente (incerteza de
transição).

Foram comparados 3 agentes/estratégias:
- Agente Aleatório (linha de base sem aprendizado)
- SARSA (Diferença Temporal On-Policy)
- Q-Learning (Diferença Temporal Off-Policy)

Experimentos:
1. Curva de aprendizado ao longo de 3.000 episódios (recompensa e passos)
2. Avaliação determinística da política aprendida (500 episódios de teste)
3. Efeito dos hiperparâmetros: taxa de aprendizado (alpha) e fator de desconto (gamma)
4. Visualização da tabela Q (valores de estado V(s)) e política ótima (setas)

Como executar:
    python aprendizado_por_reforco.py      (leva cerca de 5 a 15 segundos)

Saídas (pasta ./resultados):
- 3-fig1_aprendizado.png
- 3-fig2_parametros.png
- 3-fig3_politica_otima.png
- resultados-reforco.json
- resultados-reforco.txt

Dependências: numpy, matplotlib (o restante é biblioteca padrão).
"""

import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import numpy as np  # pylint: disable=wrong-import-position

SAIDA = "resultados"
os.makedirs(SAIDA, exist_ok=True)
SEMENTE = 42


# =====================================================================
# PARTE 1 - AMBIENTE MDP (FROZEN LAKE 6x6 ESTOCÁSTICO) E AGENTES
# =====================================================================
class AmbienteLagoCongelado:
    """Ambiente Markov Decision Process (MDP) 6x6:
    S = Início (0,0) | F = Gelo seguro | H = Buraco (-1.0) | G = Objetivo (+1.0)
    Custo por passo = -0.01 (incentiva caminhos mais curtos).
    Ações: 0=Esquerda, 1=Baixo, 2=Direita, 3=Cima.
    """

    MAPA = [
        "SFFFFF",
        "FFHFFF",
        "FFFHFF",
        "FHFFFF",
        "FFHFHF",
        "FFFFFG",
    ]
    DELTAS = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
    NOMES_ACOES = ["←", "↓", "→", "↑"]

    def __init__(self, escorregadio=True, semente=SEMENTE):
        self.linhas = len(self.MAPA)
        self.colunas = len(self.MAPA[0])
        self.n_estados = self.linhas * self.colunas
        self.n_acoes = 4
        self.escorregadio = escorregadio
        self.rng = np.random.default_rng(semente)
        self.estado = 0

    def reset(self):
        self.estado = 0
        return self.estado

    def _coordenadas(self, s):
        return divmod(s, self.colunas)

    def _indice(self, l, c):
        return l * self.colunas + c

    def step(self, acao):
        if self.escorregadio:
            # 80% ação pretendida, 10% esquerda relativa, 10% direita relativa
            acoes_possiveis = [(acao - 1) % 4, acao, (acao + 1) % 4]
            acao_real = self.rng.choice(acoes_possiveis, p=[0.1, 0.8, 0.1])
        else:
            acao_real = acao

        l, c = self._coordenadas(self.estado)
        dl, dc = self.DELTAS[int(acao_real)]
        nl = int(np.clip(l + dl, 0, self.linhas - 1))
        nc = int(np.clip(c + dc, 0, self.colunas - 1))
        self.estado = self._indice(nl, nc)

        celula = self.MAPA[nl][nc]
        if celula == "H":
            return self.estado, -1.0, True
        if celula == "G":
            return self.estado, 1.0, True
        return self.estado, -0.01, False


def escolher_acao_epsilon_greedy(q_tabela, estado, epsilon, rng):
    """Política epsilon-greedy: explora aleatoriamente com probabilidade epsilon
    ou escolhe a melhor ação conhecida (desempatando aleatoriamente)."""
    if rng.random() < epsilon:
        return int(rng.integers(0, q_tabela.shape[1]))
    valores = q_tabela[estado]
    melhores = np.flatnonzero(valores == valores.max())
    return int(rng.choice(melhores))


def treinar_agente(metodo="q_learning", episodios=3000, alpha=0.15, gamma=0.98,
                   eps_inicio=1.0, eps_fim=0.02, max_passos=100, semente=SEMENTE):
    """Treina um agente via Q-Learning ou SARSA e retorna (Q, historico)."""
    env = AmbienteLagoCongelado(escorregadio=True, semente=semente)
    rng = np.random.default_rng(semente)
    q = np.zeros((env.n_estados, env.n_acoes), dtype=float)

    recompensas = []
    sucessos = []
    passos_lista = []

    for ep in range(episodios):
        # Decaimento linear de epsilon até 80% do treino
        frac = min(1.0, ep / (0.8 * episodios))
        epsilon = eps_inicio + frac * (eps_fim - eps_inicio)

        s = env.reset()
        a = escolher_acao_epsilon_greedy(q, s, epsilon, rng)
        rec_total = 0.0
        sucesso = 0

        for passo in range(1, max_passos + 1):
            s_prox, r, fim = env.step(a)
            rec_total += r

            if metodo == "aleatorio":
                a_prox = int(rng.integers(0, env.n_acoes))
            elif metodo == "q_learning":
                alvo = r if fim else r + gamma * np.max(q[s_prox])
                q[s, a] += alpha * (alvo - q[s, a])
                a_prox = escolher_acao_epsilon_greedy(q, s_prox, epsilon, rng)
            elif metodo == "sarsa":
                a_prox = escolher_acao_epsilon_greedy(q, s_prox, epsilon, rng)
                alvo = r if fim else r + gamma * q[s_prox, a_prox]
                q[s, a] += alpha * (alvo - q[s, a])
            else:
                raise ValueError(f"Método desconhecido: {metodo}")

            s, a = s_prox, a_prox
            if fim:
                if r > 0:
                    sucesso = 1
                break

        recompensas.append(rec_total)
        sucessos.append(sucesso)
        passos_lista.append(passo)

    hist = dict(
        recompensas=np.array(recompensas),
        sucessos=np.array(sucessos),
        passos=np.array(passos_lista),
    )
    return q, hist


def avaliar_politica(q_tabela, episodios=500, max_passos=100, semente=123):
    """Avalia a política gulosa (epsilon=0) aprendida em episódios de teste."""
    env = AmbienteLagoCongelado(escorregadio=True, semente=semente)
    sucessos, recompensas, passos_sucesso = 0, [], []

    for _ in range(episodios):
        s = env.reset()
        rec = 0.0
        for p in range(1, max_passos + 1):
            a = int(np.argmax(q_tabela[s]))
            s, r, fim = env.step(a)
            rec += r
            if fim:
                if r > 0:
                    sucessos += 1
                    passos_sucesso.append(p)
                break
        recompensas.append(rec)

    return dict(
        taxa_sucesso_pct=float(100 * sucessos / episodios),
        recompensa_media=float(np.mean(recompensas)),
        recompensa_desvio=float(np.std(recompensas)),
        passos_medios_sucesso=float(np.mean(passos_sucesso)) if passos_sucesso else None,
    )


def media_movel(vetor, janela=100):
    return np.convolve(vetor, np.ones(janela) / janela, mode="valid")


# =====================================================================
# PARTE 2 - EXPERIMENTOS, GRÁFICOS E ARQUIVOS DE SAÍDA
# =====================================================================
def main():
    """Executa os experimentos de RL, gera figuras e salva resultados."""
    todos = {}
    linhas = []

    def log(msg=""):
        print(msg)
        linhas.append(msg)

    env_ref = AmbienteLagoCongelado()
    log("=== Ambiente: FrozenLake 6x6 Estocástico (80% ação / 20% deslize) ===")
    log(f"Estados: {env_ref.n_estados} | Ações: {env_ref.n_acoes} | "
        f"Buracos: {sum(r.count('H') for r in env_ref.MAPA)}")
    todos["ambiente"] = dict(
        grade="6x6",
        estados=env_ref.n_estados,
        acoes=env_ref.n_acoes,
        escorregadio=True,
        mapa=env_ref.MAPA,
    )

    # ---------- Experimento 1: treinamento e comparação ----------
    log("\n=== Experimento 1: comparação entre agentes (3.000 episódios) ===")
    episodios = 3000
    configs = {
        "Aleatório": "aleatorio",
        "SARSA (On-Policy)": "sarsa",
        "Q-Learning (Off-Policy)": "q_learning",
    }

    todos["comparacao"] = {}
    q_tabelas = {}
    historicos = {}

    for nome, codigo in configs.items():
        t0 = time.perf_counter()
        q, hist = treinar_agente(metodo=codigo, episodios=episodios, semente=SEMENTE)
        tempo_ms = (time.perf_counter() - t0) * 1000
        aval = avaliar_politica(q, episodios=500)
        aval["tempo_treino_ms"] = float(tempo_ms)
        aval["sucesso_ultimos_500_treino_pct"] = float(100 * hist["sucessos"][-500:].mean())

        todos["comparacao"][nome] = aval
        q_tabelas[nome] = q
        historicos[nome] = hist

        log(f"{nome:24s} | Treino(últ.500)={aval['sucesso_ultimos_500_treino_pct']:5.1f}% | "
            f"Teste(500 ep): Sucesso={aval['taxa_sucesso_pct']:5.1f}% "
            f"Rec={aval['recompensa_media']:+.3f} "
            f"Passos={aval['passos_medios_sucesso'] or 0:4.1f} | {tempo_ms:.1f} ms")

    # Figura 1: Curvas de aprendizado (taxa de sucesso e recompensa média móvel)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
    cores = {
        "Aleatório": "#999999",
        "SARSA (On-Policy)": "#F58518",
        "Q-Learning (Off-Policy)": "#4C78A8",
    }
    for nome, hist in historicos.items():
        suc_mm = 100 * media_movel(hist["sucessos"], janela=120)
        rec_mm = media_movel(hist["recompensas"], janela=120)
        eixo_x = np.arange(len(suc_mm)) + 120
        axs[0].plot(eixo_x, suc_mm, label=nome, color=cores[nome], lw=1.8)
        axs[1].plot(eixo_x, rec_mm, label=nome, color=cores[nome], lw=1.8)

    axs[0].set_xlabel("Episódio")
    axs[0].set_ylabel("Taxa de sucesso (% - média móvel)")
    axs[0].set_title("Evolução da taxa de sucesso no treino", fontsize=10)
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)

    axs[1].set_xlabel("Episódio")
    axs[1].set_ylabel("Recompensa média por episódio")
    axs[1].set_title("Convergência da recompensa acumulada", fontsize=10)
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/3-fig1_aprendizado.png", dpi=170)
    plt.close()

    # ---------- Experimento 2: sensibilidade a hiperparâmetros ----------
    log("\n=== Experimento 2: efeito de alpha (taxa aprendizado) e gamma (desconto) ===")
    todos["hiperparametros"] = {"alpha": {}, "gamma": {}}

    alphas = [0.02, 0.05, 0.15, 0.30, 0.60]
    res_alpha = []
    log("-- Q-Learning: variação de alpha (gamma=0.98) --")
    for a in alphas:
        q_tmp, _ = treinar_agente("q_learning", episodios=3000, alpha=a, gamma=0.98, semente=SEMENTE)
        av = avaliar_politica(q_tmp, episodios=500)
        res_alpha.append(av["taxa_sucesso_pct"])
        todos["hiperparametros"]["alpha"][str(a)] = av
        log(f"alpha={a:<5.2f} | Sucesso teste={av['taxa_sucesso_pct']:5.1f}% | "
            f"Recompensa={av['recompensa_media']:+.3f}")

    gammas = [0.70, 0.85, 0.92, 0.96, 0.99]
    res_gamma = []
    log("-- Q-Learning: variação de gamma (alpha=0.15) --")
    for g in gammas:
        q_tmp, _ = treinar_agente("q_learning", episodios=3000, alpha=0.15, gamma=g, semente=SEMENTE)
        av = avaliar_politica(q_tmp, episodios=500)
        res_gamma.append(av["taxa_sucesso_pct"])
        todos["hiperparametros"]["gamma"][str(g)] = av
        log(f"gamma={g:<5.2f} | Sucesso teste={av['taxa_sucesso_pct']:5.1f}% | "
            f"Recompensa={av['recompensa_media']:+.3f}")

    # Figura 2: Sensibilidade de alpha e gamma
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    axs[0].plot(alphas, res_alpha, marker="o", color="#4C78A8", lw=2)
    axs[0].set_xlabel("Taxa de aprendizado (α)")
    axs[0].set_ylabel("Taxa de sucesso no teste (%)")
    axs[0].set_title("Q-Learning: efeito de α", fontsize=10)
    axs[0].set_ylim(0, 105)
    axs[0].grid(alpha=0.3)

    axs[1].plot(gammas, res_gamma, marker="s", color="#54A24B", lw=2)
    axs[1].set_xlabel("Fator de desconto (γ)")
    axs[1].set_ylabel("Taxa de sucesso no teste (%)")
    axs[1].set_title("Q-Learning: efeito de γ (horizonte de planejamento)", fontsize=10)
    axs[1].set_ylim(0, 105)
    axs[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/3-fig2_parametros.png", dpi=170)
    plt.close()

    # ---------- Experimento 3: política ótima e valores de estado ----------
    melhor_agente = max(
        ("SARSA (On-Policy)", "Q-Learning (Off-Policy)"),
        key=lambda n: todos["comparacao"][n]["taxa_sucesso_pct"],
    )
    q_melhor = q_tabelas[melhor_agente]
    valores_v = np.max(q_melhor, axis=1).reshape(6, 6)
    politica_idx = np.argmax(q_melhor, axis=1).reshape(6, 6)

    log(f"\n=== Experimento 3: política aprendida ({melhor_agente}) ===")
    politica_texto = []
    for l in range(6):
        linha_str = []
        for c in range(6):
            cel = env_ref.MAPA[l][c]
            if cel in ("H", "G"):
                linha_str.append(f" [{cel}] ")
            else:
                seta = env_ref.NOMES_ACOES[politica_idx[l, c]]
                linha_str.append(f"  {seta}  ")
        txt = "".join(linha_str)
        politica_texto.append(txt)
        log(txt)

    todos["melhor_politica"] = dict(
        agente=melhor_agente,
        taxa_sucesso_pct=todos["comparacao"][melhor_agente]["taxa_sucesso_pct"],
        mapa_setas=politica_texto,
        valores_estado_V=np.round(valores_v, 3).tolist(),
    )

    # Figura 3: Mapa de calor de V(s) e Política Ótima
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))

    im = axs[0].imshow(valores_v, cmap="YlGnBu", vmin=-0.2, vmax=1.0)
    for l in range(6):
        for c in range(6):
            cel = env_ref.MAPA[l][c]
            rotulo = cel if cel in ("H", "G") else f"{valores_v[l, c]:.2f}"
            cor_txt = "white" if valores_v[l, c] > 0.55 else "black"
            if cel == "H":
                axs[0].add_patch(plt.Rectangle((c - 0.5, l - 0.5), 1, 1, color="#2B2D42"))
                cor_txt = "white"
            axs[0].text(c, l, rotulo, ha="center", va="center", color=cor_txt, fontsize=8.5, fontweight="bold")
    axs[0].set_title(f"Função Valor V(s) = max_a Q(s,a)\n({melhor_agente})", fontsize=9.5)
    axs[0].set_xticks(range(6))
    axs[0].set_yticks(range(6))
    plt.colorbar(im, ax=axs[0], fraction=0.046, pad=0.04)

    axs[1].imshow(np.zeros((6, 6)), cmap="Greys", vmin=0, vmax=1)
    for l in range(6):
        for c in range(6):
            cel = env_ref.MAPA[l][c]
            if cel == "H":
                cor_fundo, txt, cor_t = "#D62728", "BURACO\n(H)", "white"
            elif cel == "G":
                cor_fundo, txt, cor_t = "#2CA02C", "META\n(G)", "white"
            elif cel == "S":
                cor_fundo, txt, cor_t = "#AED6F1", f"INÍCIO\n{env_ref.NOMES_ACOES[politica_idx[l, c]]}", "black"
            else:
                cor_fundo, txt, cor_t = "#F8F9F9", env_ref.NOMES_ACOES[politica_idx[l, c]], "black"
            axs[1].add_patch(plt.Rectangle((c - 0.5, l - 0.5), 1, 1, facecolor=cor_fundo, edgecolor="#BDC3C7"))
            tam = 8 if cel in ("H", "G", "S") else 14
            axs[1].text(c, l, txt, ha="center", va="center", color=cor_t, fontsize=tam, fontweight="bold")
    axs[1].set_xlim(-0.5, 5.5)
    axs[1].set_ylim(5.5, -0.5)
    axs[1].set_xticks(range(6))
    axs[1].set_yticks(range(6))
    axs[1].set_title("Política Gulosa Extraída da Tabela Q", fontsize=9.5)

    plt.tight_layout()
    plt.savefig(f"{SAIDA}/3-fig3_politica_otima.png", dpi=170)
    plt.close()

    # ---------- Arquivos de saída ----------
    with open(f"{SAIDA}/resultados-reforco.json", "w", encoding="utf-8") as f:
        json.dump(todos, f, ensure_ascii=False, indent=2)
    with open(f"{SAIDA}/resultados-reforco.txt", "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("RELATÓRIO DE RESULTADOS - PROJETO 3: APRENDIZADO POR REFORÇO\n")
        f.write("=" * 70 + "\n\n" + "\n".join(linhas) + "\n")

    print(f"\nArquivos salvos com sucesso na pasta ./{SAIDA}:\n"
          "  - 3-fig1_aprendizado.png\n"
          "  - 3-fig2_parametros.png\n"
          "  - 3-fig3_politica_otima.png\n"
          "  - resultados-reforco.json\n"
          "  - resultados-reforco.txt\n")


if __name__ == "__main__":
    main()
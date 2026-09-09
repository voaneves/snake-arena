"""Bandits como meta-controladores — quem escolhe o comportamento, e com que critério.

Todo algoritmo deste repositório resolve a exploração com uma **regra fixa**: o ε do DQN
decai numa reta, o coeficiente de entropia do PPO decai noutra, o ruído da `NoisyDense`
encolhe sozinho. Nenhuma dessas regras olha para o resultado — o ε de 0,3 no passo 1 M é
0,3 porque o agendamento diz, não porque explorar tanto ali esteja rendendo alguma coisa.

Um bandit inverte isso: cada configuração de comportamento vira um **braço**, o retorno do
episódio jogado com ela vira a recompensa do braço, e a escolha passa a ser aprendida. É a
peça que o Agent57 introduziu e que o LBC generaliza — e é a única parte deste repositório
em que a exploração é medida em vez de agendada.

Por que a janela deslizante, e não a média de sempre
----------------------------------------------------
O problema **não é estacionário**, e por um motivo que não é sutil: a política muda embaixo
do bandit. Um braço muito exploratório é ótimo nos primeiros 500 mil passos e péssimo no
fim; um braço quase guloso é o contrário. Um UCB clássico, que faz média sobre todas as
puxadas desde o início, leva centenas de milhares de passos para esquecer que o braço
exploratório já foi bom — e nesse intervalo ele continua sendo escolhido.

A correção padrão é a de Garivier & Moulines (2011): média sobre uma **janela dos retornos
recentes**, e a contagem do bônus de exploração também dentro da janela. Um braço que era
bom e deixou de ser cai em `janela` puxadas, não em ninguém sabe quantas.

Por que os valores são normalizados antes do bônus
--------------------------------------------------
O score do UCB soma duas coisas de naturezas diferentes: um valor (aqui, o score do
episódio de Snake, que vai de 0 a 97) e um bônus de exploração da ordem de `c·√log t`, que
raramente passa de 3. Somar os dois crus faz o `c` deixar de significar nada — no começo do
treino, com todos os braços perto de 1 ponto, o bônus domina e a escolha é aleatória; no
fim, com braços em 60 e 80 pontos, o bônus é ruído e a escolha é gulosa. O mesmo `c`, dois
regimes opostos, sem que ninguém tenha mexido nele.

Normalizar os valores para `[0, 1]` pelo mínimo e máximo **entre os braços** resolve: o `c`
passa a ser lido como "quanto de incerteza vale um intervalo inteiro de desempenho entre o
pior e o melhor braço", que é uma grandeza estável do começo ao fim. É um desvio do paper
do LBC, que usa o retorno cru — lá as escalas do Atari variam por ordens de grandeza entre
jogos e o mesmo problema existe, só que resolvido jogo a jogo pelo `c` da população de
bandits. Ver `docs/LBC.md`.
"""

from __future__ import annotations

from collections import deque

import numpy as np

__all__ = ["BanditUCB", "BanditUCBDescontado"]


class BanditUCB:
    """UCB não-estacionário com janela deslizante, sobre `n_bracos` braços.

    Parâmetros
    ----------
    n_bracos : int
        Quantos braços. No LBC, quantas regiões o espaço de comportamento foi dividido.
    c : float
        Peso do bônus de exploração. Com os valores normalizados para `[0, 1]` (o padrão),
        `c = 1` significa "uma incerteza máxima vale tanto quanto ser o melhor braço".
    janela : int
        Quantos retornos recentes cada braço guarda. Curta demais e o valor é ruído;
        longa demais e o bandit demora a perceber que o comportamento envelheceu.
    temperatura : float
        Temperatura da softmax que transforma o score em `P_Ψ`. Ela existe **por causa**
        da normalização: com os scores comprimidos em `[0, 1]`, uma softmax de temperatura
        1 nunca dá a um braço mais que ~2,7 vezes a probabilidade de outro, e o bandit
        fica preso perto do uniforme por construção — decidir deixaria de ser possível.
        Baixa demais e a seleção vira `argmax`, que é o outro extremo: todos os atores no
        mesmo braço e nenhuma evidência nova sobre os outros. 0,1 dá ~7× de vantagem para
        uma diferença de 20% do intervalo entre o pior e o melhor braço.
    normalizar : bool
        Normaliza os valores para `[0, 1]` antes de somar o bônus. Ver o docstring do
        módulo — desligar reproduz a fórmula crua do paper.
    rng : np.random.Generator, opcional
        Gerador próprio, para reprodutibilidade.
    """

    def __init__(self, n_bracos, c=1.0, janela=64, temperatura=0.25, normalizar=True,
                 min_puxadas=8, piso_uniforme=0.1, rng=None):
        if int(n_bracos) < 1:
            raise ValueError("um bandit precisa de pelo menos um braço")
        if not 0.0 <= float(piso_uniforme) < 1.0:
            raise ValueError("piso_uniforme tem que estar em [0, 1)")
        self.n = int(n_bracos)
        self.c = float(c)
        self.janela = int(janela)
        self.temperatura = float(temperatura)
        self.normalizar = bool(normalizar)
        self.min_puxadas = int(min_puxadas)
        self.piso_uniforme = float(piso_uniforme)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._retornos = [deque(maxlen=self.janela) for _ in range(self.n)]
        #: Puxadas desde sempre. Não entra no bônus — serve só para o relatório, porque é
        #: o número que diz se o bandit convergiu para um braço ou continua varrendo.
        self.puxadas_totais = np.zeros(self.n, dtype=np.int64)

    def __len__(self):
        return self.n

    # ------------------------------------------------------------------ leitura
    def visitas(self):
        """Puxadas **dentro da janela** — é esta a contagem que o bônus usa."""
        return np.array([len(d) for d in self._retornos], dtype=np.float64)

    def valores(self):
        """Retorno médio recente por braço. `NaN` onde a janela está vazia.

        `NaN` e não zero: um braço nunca puxado não tem valor estimado, e escrever zero
        ali seria afirmar que ele é ruim — exatamente o contrário do que a ausência de
        dados autoriza.
        """
        return np.array([np.mean(d) if len(d) >= self.min_puxadas else np.nan
                         for d in self._retornos], dtype=np.float64)

    def score(self):
        """`V_k + c·√(log(1 + Σ_{j≠k} N_j) / (1 + N_k))` — o score do LBC (eq. do §4.2).

        O somatório exclui o próprio braço de propósito: o bônus cresce com o que os
        **outros** braços foram puxados, que é a formulação de Garivier & Moulines para o
        caso comutante. Um braço puxado o tempo todo não infla o próprio bônus.
        """
        v = self.valores()
        n = self.visitas()
        total = n.sum()

        if self.normalizar:
            v = self._normaliza(v, self._ruido())
        # Otimismo diante da incerteza: um braço sem visita entra com o melhor valor
        # observado, não com a média. Sem isso, um braço que ninguém puxou compete com
        # valor `NaN` e some do argmax mesmo com o bônus máximo.
        finitos = v[np.isfinite(v)]
        v = np.where(np.isfinite(v), v, finitos.max() if finitos.size else 0.0)

        bonus = self.c * np.sqrt(np.log(1.0 + (total - n)) / (1.0 + n))
        return v + bonus

    def distribuicao(self):
        """`softmax(score)` — a distribuição de seleção `P_Ψ` do paper.

        Softmax e não `argmax`: com vários atores escolhendo ao mesmo tempo, o argmax
        colocaria todos no mesmo braço e o bandit deixaria de receber dados sobre os
        outros. A cauda da softmax é o que mantém a estimativa dos braços perdedores viva
        o suficiente para que uma virada seja percebida — e é ela, não o bônus do UCB, que
        garante que todo braço continue sendo medido de vez em quando.

        `temperatura` decide a dureza dessa softmax. Ver o parâmetro no construtor: com os
        valores normalizados, sem ela a distribuição não conseguiria concentrar.
        """
        s = self.score() / max(self.temperatura, 1e-12)
        e = np.exp(s - s.max())
        p = e / e.sum()
        if self.piso_uniforme > 0.0:
            p = (1.0 - self.piso_uniforme) * p + self.piso_uniforme / self.n
        return p

    # ------------------------------------------------------------------ escolha
    def amostrar(self, tamanho=None):
        """Sorteia braços de `P_Ψ`. `tamanho=None` devolve um inteiro."""
        p = self.distribuicao()
        return self.rng.choice(self.n, size=tamanho, p=p)

    # -------------------------------------------------------------- atualização
    def registrar(self, braco, retorno):
        """Guarda o retorno de um episódio jogado com o braço `braco`."""
        b = int(braco)
        self._retornos[b].append(float(retorno))
        self.puxadas_totais[b] += 1

    def registrar_lote(self, bracos, retornos):
        for b, r in zip(np.asarray(bracos).ravel(), np.asarray(retornos).ravel()):
            self.registrar(b, r)

    # ---------------------------------------------------------------- relatório
    def resumo(self):
        """Números para o registro da execução — o que responde "o bandit está fazendo algo?".

        `entropia` é a da distribuição de seleção, em nats: perto de `log K` o bandit
        ainda está varrendo, perto de zero ele decidiu. Uma execução em que ela nunca sai
        de `log K` é uma execução em que a seleção não aprendeu nada, e a curva deveria
        ser comparável à da ablação de seleção aleatória — que é justamente a ablação da
        Fig. 5 do paper.
        """
        p = self.distribuicao()
        v = self.valores()
        finitos = np.isfinite(v)
        return {
            "mab_entropia": float(-(p * np.log(p + 1e-12)).sum()),
            "mab_entropia_max": float(np.log(self.n)),
            "mab_braco_top": int(np.argmax(p)),
            "mab_p_top": float(p.max()),
            "mab_valor_top": float(v[np.argmax(p)]) if finitos[np.argmax(p)] else float("nan"),
            "mab_bracos_visitados": int(finitos.sum()),
            #: Diferença entre o melhor e o pior braço em unidades de erro padrão. Abaixo
            #: de ~2 o bandit não tem evidência para separar braço nenhum, e a seleção
            #: **deve** estar perto do uniforme — se `mab_entropia` estiver baixa com este
            #: número baixo, o meta-controlador travou em ruído.
            "mab_sinal_ruido": float(
                (np.nanmax(v) - np.nanmin(v)) / self._ruido()) if (
                    finitos.sum() >= 2 and self._ruido() > 0) else float("nan"),
        }

    def _ruido(self):
        """Erro padrão **combinado** das médias por braço — a régua do que é diferença real.

        A normalização min–max é cega à incerteza: ela estica a distância entre o pior e o
        melhor braço para o intervalo inteiro `[0, 1]` *sempre*, mesmo quando essa
        distância é menor que o próprio erro amostral. No começo do treino, com todos os
        braços rendendo ~0,02 ponto, o que separa o "melhor" do "pior" é ruído puro — e a
        normalização o promove a um sinal de amplitude máxima, que a temperatura de 0,1
        então transforma em quase-`argmax`. Foi assim que a execução `seed0` travou em
        `mab_p_top = 0,999` no passo 800 mil, com 512 ambientes no mesmo braço e nenhuma
        evidência nova sobre os outros quinze.

        Este número é o denominador mínimo: enquanto a diferença entre os braços não passar
        de ~2 erros padrão, os valores normalizados ficam pequenos e o bônus do UCB domina.
        O bandit só decide quando tem motivo para decidir.
        """
        sems = [np.std(d, ddof=1) / np.sqrt(len(d))
                for d in self._retornos if len(d) >= 2]
        return float(np.mean(sems)) if sems else 0.0

    @staticmethod
    def _normaliza(v, ruido=0.0):
        """Min–max **entre os braços**, ignorando os não visitados.

        Entre os braços, e não contra uma escala fixa, porque a escala do retorno muda
        durante o treino inteiro: no passo 100 mil todo braço rende ~1 ponto, no passo
        5 M os bons rendem 80. O que interessa ao bandit é a ordem e a distância
        *relativa*, e essas duas sobrevivem à normalização.
        """
        finitos = v[np.isfinite(v)]
        if finitos.size == 0:
            return np.zeros_like(v)
        lo, hi = finitos.min(), finitos.max()
        # o denominador nunca encolhe abaixo de ~2 erros padrão: sem esse piso, uma
        # diferença de ruído entre os braços vira um sinal de amplitude 1 — ver `_ruido`
        escala = max(hi - lo, 2.0 * float(ruido))
        if escala < 1e-12:
            return np.where(np.isfinite(v), 0.0, np.nan)
        return (v - lo) / escala


class BanditUCBDescontado:
    """UCB **descontado** com seleção ε-gulosa — o meta-controlador do Agent57 e do MEME.

    O `BanditUCB` acima esquece por **janela**: guarda os últimos `janela` retornos de cada
    braço e joga fora o que saiu. Este esquece por **desconto**: cada retorno novo multiplica
    todo o histórico por `gamma`, de modo que a memória decai exponencialmente em vez de
    cair de um penhasco. As duas formas resolvem o mesmo problema — a política muda embaixo
    do bandit, e uma média desde o início nunca esquece que o braço exploratório já foi bom
    — e são as duas metades do mesmo par de artigos (Garivier & Moulines, 2008 e 2011).

    Este é o que o MEME usa (Apêndice E): *"a discounted variant of UCB-Tuned"*, com
    `Bandit β = 1,0`, `Bandit ε = 0,5` e `Bandit γ = 0,999` da Tabela 2. As três peças:

    * **desconto** `γ`: `N_k ← γN_k + 1{a=k}`, e o mesmo para as somas. Meia-vida de ~693
      episódios com `γ = 0,999`;
    * **UCB-Tuned** (Auer et al., 2002): o bônus usa a variância medida do braço em vez da
      constante de Hoeffding — `√(log(n)/N_k · min(1/4, V_k))`, com
      `V_k = σ²_k + √(2 log(n)/N_k)`. Um braço de retorno estável ganha bônus menor que um
      braço de retorno errático com a mesma média, que é a diferença entre "já sei" e
      "ainda não sei";
    * **ε-guloso** por cima: com probabilidade `ε` o braço sai uniforme. É o que garante
      que todo braço continue sendo medido mesmo quando o UCB já decidiu — o papel que no
      `BanditUCB` cabe à cauda da softmax.

    Sobre a normalização (`normalizar=True`, padrão)
    -----------------------------------------------
    O UCB-Tuned é derivado para recompensas em `[0, 1]`; o retorno do Snake vai de 0 a 97 e
    o `min(1/4, V_k)` seria sempre `1/4` — o bônus degeneraria no UCB1 de Hoeffding, e a
    variância medida, que é a razão de ser do "Tuned", deixaria de entrar na conta. A
    normalização min–max **entre os braços** (a mesma do `BanditUCB`, pelo mesmo motivo e
    com o mesmo piso de ruído) devolve os valores à faixa em que a fórmula foi derivada. No
    Atari isso não aparece porque a recompensa já entra cortada em ±1.

    Parâmetros
    ----------
    n_bracos : int
        Quantos braços — no MEME, `N` políticas da família.
    beta : float
        Peso do bônus de exploração. `Bandit β` da Tabela 2 do paper (1,0).
    epsilon : float
        Fração de escolhas uniformes. `Bandit ε` da Tabela 2 (0,5).
    gamma : float
        Desconto do histórico, por episódio registrado. `Bandit γ` da Tabela 2 (0,999).
    normalizar : bool
        Ver acima. `False` reproduz a fórmula crua.
    rng : np.random.Generator, opcional
    """

    def __init__(self, n_bracos, beta=1.0, epsilon=0.5, gamma=0.999, normalizar=True,
                 min_puxadas=1.0, rng=None):
        if int(n_bracos) < 1:
            raise ValueError("um bandit precisa de pelo menos um braço")
        if not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon tem que estar em [0, 1]")
        if not 0.0 < float(gamma) <= 1.0:
            raise ValueError("gamma tem que estar em (0, 1]")
        self.n = int(n_bracos)
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self.normalizar = bool(normalizar)
        self.min_puxadas = float(min_puxadas)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        #: Contagens e somas **descontadas**. `n_k`, `s_k` e `q_k` são
        #: `Σ_t γ^{T-t}·1`, `Σ_t γ^{T-t}·r_t` e `Σ_t γ^{T-t}·r_t²` do braço `k`.
        self.contagens = np.zeros(self.n, dtype=np.float64)
        self.somas = np.zeros(self.n, dtype=np.float64)
        self.somas2 = np.zeros(self.n, dtype=np.float64)
        self.puxadas_totais = np.zeros(self.n, dtype=np.int64)

    def __len__(self):
        return self.n

    # ------------------------------------------------------------------ leitura
    def visitas(self):
        """Contagem **descontada** por braço — é esta que entra no denominador do bônus."""
        return self.contagens.copy()

    def valores(self):
        """Média descontada por braço. `NaN` onde ainda não há puxadas suficientes."""
        with np.errstate(invalid="ignore", divide="ignore"):
            v = self.somas / self.contagens
        return np.where(self.contagens >= self.min_puxadas, v, np.nan)

    def variancias(self):
        """Variância descontada por braço, `E[r²] − E[r]²`, recortada em zero."""
        with np.errstate(invalid="ignore", divide="ignore"):
            m = self.somas / self.contagens
            m2 = self.somas2 / self.contagens
        var = np.where(self.contagens >= 2.0, m2 - m * m, np.nan)
        return np.maximum(var, 0.0)

    def score(self):
        """`μ_k + β·√(log(n)/N_k · min(1/4, V_k))` — o UCB-Tuned descontado.

        Um braço sem puxada entra com o **melhor** valor observado, não com a média: é o
        otimismo diante da incerteza, e sem ele um braço de valor `NaN` sumiria do `argmax`
        por mais alto que fosse o bônus.
        """
        v = self.valores()
        n = self.visitas()
        total = max(n.sum(), 1.0)
        escala = self._escala()

        if self.normalizar:
            v = self._normaliza(v, escala)
        finitos = v[np.isfinite(v)]
        v = np.where(np.isfinite(v), v, finitos.max() if finitos.size else 0.0)

        # `log(total)` e não `log(1 + total)`: com `total < 1` o logaritmo é negativo e a
        # raiz viraria NaN. O piso em 1 é o que o UCB1 faz no primeiro passo.
        logn = np.log(max(total, np.e))
        denom = np.maximum(n, 1e-9)
        var = self.variancias()
        if self.normalizar:
            var = var / max(escala, 1e-12) ** 2
        var = np.where(np.isfinite(var), var, 0.25)
        v_tuned = np.minimum(0.25, var + np.sqrt(2.0 * logn / denom))
        return v + self.beta * np.sqrt(logn / denom * v_tuned)

    def distribuicao(self):
        """`(1−ε)·1{k = argmax score} + ε/K` — a distribuição de seleção ε-gulosa."""
        s = self.score()
        p = np.full(self.n, self.epsilon / self.n)
        p[int(np.argmax(s))] += 1.0 - self.epsilon
        return p

    # ------------------------------------------------------------------ escolha
    def amostrar(self, tamanho=None):
        """Sorteia braços da política ε-gulosa. `tamanho=None` devolve um inteiro."""
        return self.rng.choice(self.n, size=tamanho, p=self.distribuicao())

    def guloso(self):
        """O braço do `argmax` — o que os *evaluators* do paper consultam."""
        return int(np.argmax(self.score()))

    # -------------------------------------------------------------- atualização
    def registrar(self, braco, retorno):
        """Desconta o histórico inteiro e credita `retorno` ao braço `braco`.

        O desconto é aplicado a **todos** os braços, e não só ao escolhido: é o que faz a
        contagem de um braço não escolhido encolher com o tempo e o bônus dele voltar a
        crescer. Descontar só o braço puxado seria o contrário do que o esquecimento
        precisa fazer.
        """
        b = int(braco)
        r = float(retorno)
        self.contagens *= self.gamma
        self.somas *= self.gamma
        self.somas2 *= self.gamma
        self.contagens[b] += 1.0
        self.somas[b] += r
        self.somas2[b] += r * r
        self.puxadas_totais[b] += 1

    def registrar_lote(self, bracos, retornos):
        for b, r in zip(np.asarray(bracos).ravel(), np.asarray(retornos).ravel()):
            self.registrar(b, r)

    # ---------------------------------------------------------------- relatório
    def resumo(self):
        """As mesmas chaves `mab_*` do `BanditUCB` — a curva não precisa saber qual é qual."""
        p = self.distribuicao()
        v = self.valores()
        finitos = np.isfinite(v)
        top = int(np.argmax(p))
        escala = self._escala()
        return {
            "mab_entropia": float(-(p * np.log(p + 1e-12)).sum()),
            "mab_entropia_max": float(np.log(self.n)),
            "mab_braco_top": top,
            "mab_p_top": float(p.max()),
            "mab_valor_top": float(v[top]) if finitos[top] else float("nan"),
            "mab_bracos_visitados": int(finitos.sum()),
            "mab_sinal_ruido": float(
                (np.nanmax(v) - np.nanmin(v)) / escala) if (
                    finitos.sum() >= 2 and escala > 0) else float("nan"),
        }

    def _escala(self):
        """A régua do que é diferença real entre braços: o maior entre o intervalo
        observado e ~2 erros padrão combinados. Mesmo papel do `_ruido` do `BanditUCB`."""
        v = self.valores()
        finitos = v[np.isfinite(v)]
        intervalo = float(finitos.max() - finitos.min()) if finitos.size >= 2 else 0.0
        var = self.variancias()
        n = np.maximum(self.contagens, 1.0)
        sems = np.sqrt(np.where(np.isfinite(var), var, 0.0) / n)
        ruido = float(sems[self.contagens >= 2.0].mean()) if (self.contagens >= 2.0).any() \
            else 0.0
        return max(intervalo, 2.0 * ruido, 1e-12)

    def _normaliza(self, v, escala):
        finitos = v[np.isfinite(v)]
        if finitos.size == 0:
            return np.zeros_like(v)
        lo = finitos.min()
        return (v - lo) / escala


class PopulacaoDeBandits:
    """O conjunto de MABs do §4.2, em vez de um bandit só — o terceiro desvio, revogado.

    **O que o paper faz.** «As for the nonstationary problem, we are inspired from GDI,
    which ensembles several MAB with different learning rates and discretization accuracy.
    We can extend to handle the nonstationary problem by jointly training a population of
    bandits from very exploratory to purely exploitative (i.e., different `c` of the UCB
    item, similar to the policy population of Agent57). Moreover, we will periodically
    replace the members of the MAB population to ease the nonstationary problem further.»

    **O que este repositório fazia.** Um `BanditUCB` com janela deslizante, e a
    justificativa escrita no §2.3 era que a janela já trata a não-estacionariedade que
    importa e que o conjunto acrescentaria uma meta-meta-seleção indistinguível de ruído.

    A justificativa não sobreviveu à medição. Duas execuções da mesma configuração e da
    mesma semente deram 24,82 e 61,35, e o que as separou foi **qual braço o bandit
    escolheu**: a boa fixou em `ω≈π1` (a política avaliada) e a ruim em `ω≈π2` (outra).
    Um bandit só, com um `c` só, é um ponto único de falha — se ele se prende no braço
    errado cedo, a execução inteira treina a política avaliada com dados de outra. Um
    conjunto com `c` diferentes não escolhe todos o mesmo braço errado ao mesmo tempo.

    Como funciona
    -------------
    * `n_membros` bandits sobre os **mesmos** braços, com `c` em progressão geométrica de
      `c_min` (quase guloso) a `c_max` (muito exploratório) **e janelas diferentes**;
    * cada episódio sorteia **qual membro decide** e depois o braço pela distribuição dele;
    * **todos** os membros registram todo retorno — a evidência é compartilhada, só a
      leitura dela difere;
    * a cada `troca_a_cada` registros, o membro mais concentrado é reinicializado com um
      `c` novo. É a substituição periódica do §4.2 — **desligada por padrão**, porque foi
      medida piorando o resultado (ver abaixo).

    Por que a janela também varia
    -----------------------------
    A primeira versão desta classe dava aos membros apenas `c` diferente, e ela ficou
    **mais** concentrada que um bandit só no caso que importa — o de braços empatados.
    O motivo é que todos os membros veem os mesmos retornos: com a mesma janela, as
    estimativas de valor são *idênticas*, e o que os separa é só o bônus de exploração.
    Membros quase perfeitamente correlacionados não diversificam nada, e os de `c` baixo
    puxam a média para o pico.

    O paper pede «different learning rates **and** discretization accuracy», e a janela é a
    taxa de aprendizado deste bandit: ela decide quanto passado entra na média. Com janelas
    diferentes sobre o mesmo fluxo, o membro curto reage ao que acabou de acontecer e o
    longo segura a estimativa — e aí as estimativas de fato diferem, que é a condição para
    o conjunto valer o que custa.

    O que foi medido antes de gastar GPU
    ------------------------------------
    Em bancada, contra um `BanditUCB` só, com o mesmo fluxo de retornos:

    | cenário | bandit único | conjunto (4) |
    |---|---|---|
    | **não-estacionário** (o braço bom muda de fase) — acerto médio | 0,673 | 0,676 |
    | o mesmo, com substituição periódica ligada | — | **0,592** |
    | **trava no braço errado**: 3 braços quase empatados, 12 sementes | 11/12 | **12/12** |

    Duas conclusões, e a primeira é contra a própria justificativa do paper. A
    não-estacionariedade **não** é o que o conjunto resolve aqui, porque a janela
    deslizante do `BanditUCB` já a trata — o argumento original da §2.3 sobrevive ao
    próprio teste. E a substituição periódica *piora*, porque reciclar um membro joga fora
    a evidência que ele acumulou; por isso `troca_a_cada` vem **desligado** por padrão,
    apesar de o §4.2 pedi-la.

    O que o conjunto resolve é **trava**: com braços quase empatados, um bandit só às vezes
    fixa no errado e não sai mais. Foi exatamente a falha observada — duas execuções da
    mesma semente, uma fixando em `ω≈π1` (61,35) e a outra em `ω≈π2` (24,82).

    A interface é a do `BanditUCB` de propósito: o LBC troca um pelo outro sem saber.
    """

    def __init__(self, n_bracos, c_min=0.25, c_max=4.0, n_membros=4, janela=64,
                 temperatura=0.25, min_puxadas=8, piso_uniforme=0.1, troca_a_cada=0,
                 janela_espalha=4.0, rng=None):
        if int(n_membros) < 1:
            raise ValueError("uma população precisa de pelo menos um bandit")
        if not 0 < c_min <= c_max:
            raise ValueError("é preciso 0 < c_min <= c_max")
        self.n = int(n_bracos)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.c_min, self.c_max = float(c_min), float(c_max)
        self.troca_a_cada = int(troca_a_cada)
        self._registros = 0
        self.janela = int(janela)
        self.janela_espalha = float(janela_espalha)
        self._comum = dict(temperatura=temperatura, min_puxadas=min_puxadas,
                           piso_uniforme=piso_uniforme)
        n = int(n_membros)
        # `c` sobe enquanto a janela desce: o membro guloso é o que tem memória longa
        # (estimativa estável, decide com confiança) e o exploratório é o de memória curta
        # (reage ao que acabou de acontecer). É o pareamento que mais descorrelaciona.
        cs = np.geomspace(c_min, c_max, n) if n > 1 else np.array([c_min])
        js = (np.geomspace(janela * np.sqrt(janela_espalha),
                           janela / np.sqrt(janela_espalha), n).round().astype(int)
              if n > 1 and janela_espalha > 1 else np.full(n, janela, dtype=int))
        self.janelas = np.maximum(js, 8)
        self.membros = [
            BanditUCB(n_bracos, c=float(c), janela=int(j),
                      rng=np.random.default_rng(self.rng.integers(1 << 31)),
                      **self._comum)
            for c, j in zip(cs, self.janelas)
        ]

    def __len__(self):
        return self.n

    # ------------------------------------------------------------------ leitura
    def valores(self):
        """Média dos valores entre os membros — todos veem os mesmos retornos, então isto
        difere do valor de um membro só apenas onde `min_puxadas` ainda não foi atingido."""
        v = np.array([m.valores() for m in self.membros], dtype=np.float64)
        # `nanmean` de uma coluna toda-NaN avisa e devolve NaN; NaN é a resposta certa
        # (braço sem `min_puxadas` em nenhum membro não tem valor estimado), o aviso é que
        # não é. Ver `BanditUCB.valores`.
        with np.errstate(invalid="ignore"):
            vivos = np.isfinite(v).any(axis=0)
            saida = np.full(v.shape[1], np.nan)
            if vivos.any():
                saida[vivos] = np.nanmean(v[:, vivos], axis=0)
        return saida

    def visitas(self):
        return self.membros[0].visitas()

    def distribuicao(self):
        """A mistura uniforme das distribuições dos membros — é ela que o ensemble
        realiza, já que cada episódio sorteia um membro para decidir."""
        return np.mean([m.distribuicao() for m in self.membros], axis=0)

    # ------------------------------------------------------------------ escolha
    def amostrar(self, tamanho=None):
        """Sorteia o membro que decide, e então o braço pela distribuição dele."""
        n = 1 if tamanho is None else int(tamanho)
        quem = self.rng.integers(0, len(self.membros), size=n)
        saida = np.empty(n, dtype=np.int64)
        for i, m in enumerate(self.membros):
            sel = quem == i
            if sel.any():
                saida[sel] = m.amostrar(int(sel.sum()))
        return int(saida[0]) if tamanho is None else saida

    # -------------------------------------------------------------- atualização
    def registrar(self, braco, retorno):
        for m in self.membros:
            m.registrar(braco, retorno)
        self._registros += 1
        self._talvez_trocar()

    def registrar_lote(self, bracos, retornos):
        b = np.asarray(bracos).ravel(); r = np.asarray(retornos).ravel()
        for m in self.membros:
            m.registrar_lote(b, r)
        self._registros += b.size
        self._talvez_trocar()

    def _talvez_trocar(self):
        """Substituição periódica (§4.2): o membro mais concentrado — o que já decidiu —
        recomeça com um `c` novo. Quem decidiu cedo é justamente quem pode ter decidido
        sobre ruído, e é o candidato certo a ser reciclado."""
        if self.troca_a_cada <= 0 or len(self.membros) < 2:
            return
        if self._registros < self.troca_a_cada:
            return
        self._registros = 0
        ent = [float(-(p * np.log(p + 1e-12)).sum())
               for p in (m.distribuicao() for m in self.membros)]
        alvo = int(np.argmin(ent))
        c_novo = float(np.exp(self.rng.uniform(np.log(self.c_min), np.log(self.c_max))))
        self.membros[alvo] = BanditUCB(
            self.n, c=c_novo, janela=int(self.janelas[alvo]),
            rng=np.random.default_rng(self.rng.integers(1 << 31)), **self._comum)

    # ---------------------------------------------------------------- relatório
    def resumo(self):
        """As mesmas chaves do `BanditUCB`, mais duas sobre o conjunto.

        `mab_discordancia` é a entropia da distribuição **média** menos a média das
        entropias: zero quer dizer que todos os membros querem o mesmo braço, e alto quer
        dizer que eles discordam — que é exatamente a diversificação pela qual o conjunto
        existe. Um conjunto com discordância zero é um bandit só, caro.
        """
        p = self.distribuicao()
        v = self.valores()
        finitos = np.isfinite(v)
        ent_media = float(-(p * np.log(p + 1e-12)).sum())
        ents = [float(-(q * np.log(q + 1e-12)).sum())
                for q in (m.distribuicao() for m in self.membros)]
        return {
            "mab_entropia": ent_media,
            "mab_entropia_max": float(np.log(self.n)),
            "mab_braco_top": int(np.argmax(p)),
            "mab_p_top": float(p.max()),
            "mab_valor_top": float(v[np.argmax(p)]) if finitos[np.argmax(p)] else float("nan"),
            "mab_bracos_visitados": int(finitos.sum()),
            "mab_sinal_ruido": self.membros[0].resumo()["mab_sinal_ruido"],
            "mab_membros": len(self.membros),
            "mab_janelas": f"{int(self.janelas.min())}-{int(self.janelas.max())}",
            "mab_discordancia": ent_media - float(np.mean(ents)),
        }

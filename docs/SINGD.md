# SINGD — gradiente natural estruturado livre de inversão

Do K-FAC (Martens & Grosse, 2015) ao EK-FAC (George et al., 2018), todos os métodos de curvatura
aproximada por produto de Kronecker neste repositório compartilhavam um mesmo gargalo:
**eles dependem de inversão explícita ou de decomposição espectral das matrizes de covariância**.

No ACKTR (`snakeai/agents/acktr.py`), a cada `inv_every` passos resolve-se sistemas lineares via Cholesky:
`Δ = A⁻¹ ∇W G⁻¹`. No ACEKTR (`snakeai/agents/acektr.py`), decompõe-se `A` e `G` em autovetores via `eigh`
para projetar o gradiente na base KFE. Em ponto flutuante de precisão reduzida (FP16/BF16) ou em redes
largas, essas operações são caras `O(d³)` e numericamente instáveis.

O **SINGD** (*Structured Inverse-Free Natural Gradient Descent*, Lin et al., ICML 2024, [arXiv:2312.05705](https://arxiv.org/abs/2312.05705))
elimina por completo a necessidade de inversões e de autovalores. Em vez de estimar a Fisher `F` e depois invertê-la,
o SINGD opera no espaço logarítmico da álgebra de Lie das matrizes de precisão, mantendo diretamente os fatores
da inversa `K` e `C` (`K Kᵀ ≈ A⁻¹` e `C Cᵀ ≈ G⁻¹`), atualizados apenas por multiplicações e subtrações de matrizes:

```
K ← K (I - β₁ m_K)
C ← C (I - β₁ m_C)
```

onde `m_K` e `m_C` são momentos Riemannianos no espaço tangente logarítmico.

Este documento registra a teoria, as estruturas implementadas em `snakeai/kfac.py` (classe `SINGD`),
a integração no agente `ASINGD` (`snakeai/agents/asingd.py`) e o notebook correspondente `notebooks/14_asingd.ipynb`.

---

## 1. Por que livre de inversão (Inverse-Free)?

Em otimização sobre a variedade riemanniana de matrizes definidas positivas, uma matriz de precisão `S`
pode ser parametrizada por um fator não-singular `A` tal que `S = A⁻ᵀ A⁻¹`.
Ao aplicar um mapa de reparametrização local no espaço tangente logarítmico:

```
A_{t+1} = A_t Expm(½ M)
```

o bloco da matriz de Fisher fica localmente ortonormalizado na origem `M_0 = 0`. Com isso:
1. O passo de gradiente natural na variedade vira um **passo de gradiente euclidiano simples** no espaço de Lie;
2. Substitui-se a inversão matricial por uma subtração;
3. Truncando a exponencial matricial em primeira ordem (`Expm(-½ β₁ M) ≈ I - ½ β₁ M`), a atualização
   restringe-se exclusivamente a multiplicações matriciais.

Para camadas de redes neurais com fatoração de Kronecker `A ⊗ G`, os fatores da inversa `K` e `C`
satisfazem:

```
(K Kᵀ) ⊗ (C Cᵀ) ≈ (A + λI)⁻¹ ⊗ (G + λI)⁻¹
```

E a direção natural sobre o gradiente de pesos `∇W ∈ ℝ^{d_i × d_o}` é calculada diretamente como:

```
Δ = K Kᵀ ∇W C Cᵀ = K ( (Kᵀ ∇W) C ) Cᵀ
```

Parentetizando as multiplicações dessa forma, **nenhuma matriz inversa, Cholesky ou autovalor é computada**.

---

## 2. Invariância de escala e amortecimento adaptativo

A fatoração de Kronecker `A ⊗ G` tem uma indeterminação de escala: para qualquer constante `c > 0`,
`(c A) ⊗ ((1/c) G) = A ⊗ G`. O K-FAC tradicional não é invariante a essa escala — se a norma de `A`
cresce e a de `G` diminui na mesma proporção, o amortecimento estático `λ I` deforma desigualmente os dois lados.

O SINGD resolve isso introduzindo termos de traço acoplados e amortecimento adaptativo:
* `H_K = Kᵀ A K` e `H_C = Cᵀ G C`
* `c² = λ Tr(Cᵀ C)` e `κ² = λ Tr(Kᵀ K)`
* Gradientes no espaço tangente:
  ```
  V_K = (1 / 2 d_o) [ Tr(H_C) H_K + c² Kᵀ K - d_o I_{d_i} ]
  V_C = (1 / 2 d_i) [ Tr(H_K) H_C + κ² Cᵀ C - d_i I_{d_o} ]
  ```

Os termos `Tr(H_C)` e `Tr(H_K)` acoplam as escalas de entrada e saída, tornando a dinâmica estritamente
invariante à escala da aproximação de Kronecker.

### O caso particular IKFAC (Teorema 1)
Quando os termos de traço são desacoplados (substituindo `Tr(H_C) / d_o → 1` e `c² / d_o → λ`):

```
m_K = ½ (H_K + λ Kᵀ K - I)
m_C = ½ (H_C + λ Cᵀ C - I)
```

O **Teorema 1** de Lin et al. (2024) prova que `K Kᵀ = (S_K + λ I)⁻¹ + O(β₁²)` a cada iteração:
a dinâmica recupera exatamente o K-FAC amortecido, mas sem efetuar inversões de matrizes.
Esse modo está disponível no repositório via `singd_mode="ikfac"`.

---

## 3. Estruturas Esparsas Preservadas

No K-FAC comum, impor estruturas esparsas (como matrizes diagonais ou triangulares) é complexo,
pois a inversa de uma matriz esparsa geralmente é densa. No SINGD, o espaço tangente logarítmico
forma uma álgebra de Lie: estruturas fechadas sob produto e soma matricial são preservadas.

A projeção ortogonal `Π̂` no espaço tangente mapeia o gradiente denso para o subespaço correspondente:

| Estrutura | Projeção `Π̂(M)` | Custo de Memória | Custo de Pré-condicionamento |
|---|---|---|---|
| `"dense"` | `½ (M + Mᵀ)` | `d_i² + d_o²` | `4` produtos matriciais |
| `"diag"` | `Diag(M)` | `d_i + d_o` | `O(d_i · d_o)` (produto de Hadamard elemento a elemento) |
| `"tril"` | `tril(M, 0) + tril(M, -1)` (peso 2 abaixo da diagonal) | `½ d_i² + ½ d_o²` | produtos triangulares inferiores |

Na estrutura diagonal (`structure="diag"`), o fator `K` é um vetor de dimensão `d_i` e `C` tem dimensão `d_o`.
A direção natural simplifica-se para:

```
Δ = (K²)[;, None] ⊙ ∇W ⊙ (C²)[None, :]
```

Isto permite aplicar gradiente natural em redes de grande porte com consumo de memória de primeira ordem (idêntico ao AdamW).

---

## 4. O Agente ASINGD (Notebook 14)

O agente `ASINGD` (`snakeai/agents/asingd.py`) conecta o pré-condicionador SINGD ao loop de Actor-Critic
com região de confiança calibrada:

* **Herança do ACKTR/ACEKTR:** Herda todo o arcabouço canônico de A2C, GAE(λ), agendamento de entropia e
  calibração debiasada da divergência KL (`kl_cal_debias=True`, prior empírico `kl_fator_inicial=15.0`);
* **Passo por Região de Confiança:** O passo é determinado pela curvatura local `η = min(lr_max, √(2·kl_max / Δᵀ∇))`;
* **Inversão Livre:** Como o SINGD não tem o custo proibitivo de decomposição `O(d³)`, as atualizações
  dos fatores ocorrem com frequência unitária (`inv_every=1`) ou amortizada, mantendo os fatores sempre frescos;
* **Compatibilidade e Contrato:** Segue estritamente as regras de comparabilidade (5 M passos de ambiente,
  avaliação em 1.000 episódios greedy, 5 canais egocêntricos, tronco `resnet_small`).

---

## 5. O que foi medido

Três sementes no orçamento oficial (5 M passos, tronco `resnet_small`, avaliação de 1.000
episódios greedy na semente 123), gravadas em `runs/asingd/resnet_small/`:

| semente | score (last) | tabuleiro cheio | fim por fome | plataforma | tempo |
|---|---:|---:|---:|---|---:|
| 0 | 82,42 | 64,9% | 0,5% | Colab (T4) | 44 min |
| 1 | 74,06 | 11,1% | 0,5% | Kaggle | 33 min |
| 2 | 66,66 | 0,0% | 1,1% | Kaggle | 34 min |
| **mediana** | **74,06** | 11,1% | 0,5% | — | — |

O par direto, no mesmo tronco e no mesmo orçamento: **ACKTR 78,13** (mediana de três) e
**ACEKTR 80,02**. As três curvas diferem **só** no pré-condicionador — K-FAC, EK-FAC e
SINGD —, que é o arranjo que `tests/test_asingd.py::test_asingd_is_acktr_with_one_method_replaced`
existe para manter.

**A leitura honesta é a dispersão, não a mediana.** ±15,76 de amplitude entre as pontas,
com a semente 0 enchendo 64,9% dos tabuleiros e a semente 2 nenhum. Isso é da mesma ordem
do ACKTR (±19,11) e maior que a do ACEKTR (±7,71), então não separa os três algoritmos: com
três sementes, a diferença entre 74 e 80 está dentro do ruído desta família. O que **não**
é ruído é a fome: 0,5% · 0,5% · 1,1%, na mesma faixa das três sementes do ACKTR (0,1% ·
1,7% · 0,0%) e do ACEKTR (0,8% · 1,1% · 0,2%). Trocar a inversa pelos fatores da inversa
não afrouxou a região de confiança — que é o modo de falha esperado, e o que o
`97_ppo_canal_de_fome` mostra quando ele acontece.

Nenhuma das três divergiu, e nenhuma produziu `NaN` — o que era a pergunta em aberto, já que
o passo no espaço de Lie é multiplicativo (`K ← K(I − step)`) e um `step` grande demais
colapsaria o fator em vez de só desacelerar o treino. O que protege é a normalização
`β / max(1, ‖m‖_∞)` do §6.2.

## 6. Os desvios, e o que fica em aberto

1. **O amortecimento não é o mesmo do `KFac` deste repositório.** O `SINGD` amortece `λI`
   dos dois lados; o `KFac` usa o Tikhonov fatorado com a divisão `π` do apêndice do K-FAC
   (`√λ·π` em `A`, `√λ/π` em `G`). Por isso `singd_mode="ikfac"` converge para
   `(A + λI)⁻¹ ∇W (G + λI)⁻¹` — conferido contra `np.linalg.solve` com erro relativo
   `< 1e-4` — e **não** para a direção que `KFac.precondiciona` devolve com o mesmo
   `damping`; a diferença entre as duas é de ~9%, e é convenção, não defeito.
2. **O passo é normalizado, e a normalização não está no paper.** `β_K = β / max(1, ‖m_K‖_∞)`
   segue a implementação de referência dos autores ([`f-dangel/singd`](https://github.com/f-dangel/singd))
   e é o que torna `lr_cov` seguro sem busca de passo. O momento é uma média móvel convexa
   (`α m + (1−α) V`) em vez do acúmulo puro.
3. **Os traços entram como médias.** `Tr(H)/d` no lugar de `Tr(H)`, com o fator `1/(2d)` do
   paper absorvido. A direção é a mesma; a razão da forma é `d_o = 1`, onde o traço cru
   deixa a atualização dependente da largura da camada.
4. **`diag` e `tril` não foram medidas no orçamento oficial.** A promessa das duas é de
   memória (`O(d_i + d_o)` na diagonal, metade da densa na triangular), e nesta rede —
   180.464 parâmetros — não há memória a economizar: elas são a resposta ao regime de redes
   largas do paper, que este repositório não tem. Ficam como braços `+diag` e `+tril`, com
   os testes que provam que a estrutura é preservada, e sem curva.
5. **A instabilidade que o paper ataca não aparece aqui.** Metade do argumento do SINGD é
   FP16/BF16, onde `cholesky` e `eigh` falham; a arena roda float32 e o ACKTR nunca quebrou
   por isso. O que sobra de vantagem neste regime é o custo — sem `O(d³)` a base pode ser
   atualizada a cada passo (`inv_every=1`, contra 10 do ACEKTR e 20 do ACKTR).
6. **? A dispersão entre sementes é do algoritmo ou do orçamento?** Três sementes não
   separam 74 de 80 nesta família. Responder exige mais sementes, e o custo é ~35 min de
   T4 por semente — o mais barato da arena, e por isso a primeira fila quando houver GPU
   sobrando.

## 7. Os testes

`tests/test_asingd.py` (20 testes) trava o que uma curva plausível esconderia:

| camada | o que prova |
|---|---|
| **Teorema 1** | `K Kᵀ (A + λI) = I` e a direção igual à inversa explícita — a inversa obtida sem inverter |
| **inversão livre** | `tf.linalg.inv`, `cholesky`, `eigh`, `solve`, `svd`, `qr`, `lu` e `pinv` são substituídas por uma função que estoura; o passo inteiro roda sem tocar em nenhuma |
| **invariância de escala** | `(cA) ⊗ (G/c)` com `c = 10` muda a direção do modo `singd` em `< 0,1%` e a do `ikfac` — o controle desacoplado — em 9,3% |
| **estruturas** | `diag` guarda vetores e coincide com a densa quando `A` e `G` são diagonais; `tril` continua triangular depois de 100 passos |
| **estabilidade** | mil atualizações sem `NaN`, sem `inf` e sem fator colapsando |
| **a troca única** | `ASINGD` só sobrescreve `_cria_precondicionador`; `collect`, `iterate` e `_forward_e_gradientes` são os objetos do `ACKTR` |

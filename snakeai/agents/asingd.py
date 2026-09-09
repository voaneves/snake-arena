"""ASINGD — Actor-Critic com Gradiente Natural Estruturado Livre de Inversão.

*Actor-Critic using Structured Inverse-Free Natural Gradient Descent* (Lin et al., ICML 2024,
arXiv:2312.05705). É a evolução natural da família de segunda ordem deste repositório:
onde o ACKTR (Wu et al., 2017) usa K-FAC e o ACEKTR (George et al., 2018) usa EK-FAC,
o ASINGD elimina por completo a inversão de matrizes e as decomposições espectrais (`eigh`,
`cholesky`), operando no espaço logarítmico da álgebra de Lie das matrizes de precisão.

O que o SINGD acrescenta sobre o K-FAC e o EK-FAC
-------------------------------------------------
1. **Livre de Inversão (Inverse-Free):**
   Tanto o K-FAC quanto o EK-FAC requerem inversões explícitas ou decomposições de Cholesky
   e autovalores a cada `inv_every` passos. Em ponto flutuante de baixa precisão (FP16, BF16),
   tais operações frequentemente falham ou tornam-se numericamente instáveis. O SINGD mantém
   os fatores da inversa diretamente atualizados por multiplicações e subtrações:

       K ← K (I - β₁ m_K)
       C ← C (I - β₁ m_C)

   onde `m_K` e `m_C` residem no espaço tangente logarítmico.

2. **Invariância de Escala e Amortecimento Adaptativo:**
   A decomposição `A ⊗ G` do K-FAC é indeterminada por um escalar arbitrário `c > 0`:
   `(c A) ⊗ (G / c) = A ⊗ G`. O K-FAC não é invariante a essa escala. O SINGD introduz
   termos de acoplamento via traço (`Tr(H_C) H_K` e `Tr(H_K) H_C`) com amortecimento
   adaptativo `c² = λ Tr(Cᵀ C)` e `κ² = λ Tr(Kᵀ K)`, conferindo invariância estrita de escala.
   O caso particular `mode="ikfac"` desacopla esses traços, recuperando a dinâmica do K-FAC
   sem matriz inversa (Teorema 1 de Lin et al., 2024).

3. **Estruturas Esparsas Preservadas:**
   Via projeção ortogonal `Π̂`, o SINGD preserva álgebras associativas sob multiplicação:
   * `"dense"`: Matrizes cheias (INGD);
   * `"diag"`: Matrizes diagonais em `O(d_in + d_out)` memória e tempo `O(d_in · d_out)`;
   * `"tril"`: Matrizes triangulares inferiores.

4. **Região de Confiança Calibrada:**
   Herda integralmente o mecanismo de região de confiança do ACKTR/ACEKTR, garantindo que
   os passos respeitem o teto da divergência KL sobre a política com calibração debiasada.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..kfac import SINGD
from .acktr import ACKTR, ACKTRConfig

__all__ = ["ASINGDConfig", "ASINGD", "ASINGTRConfig", "ASINGTR"]


@dataclass
class ASINGDConfig(ACKTRConfig):
    #: Estrutura dos fatores da inversa: "dense" (cheio), "diag" (diagonal) ou "tril" (triangular inferior).
    structure: str = "dense"

    #: Modo de atualização: "singd" (com traços acoplados e invariância de escala) ou
    #: "ikfac" (inversão livre desacoplada estilo K-FAC, Teorema 1).
    singd_mode: str = "singd"

    #: Taxa de aprendizado dos fatores K e C no espaço de Lie (β₁ no paper, default 1e-2).
    lr_cov: float = 0.01

    #: Momento Riemanniano no espaço tangente logarítmico (α₁ no paper, default 0.5).
    momentum_cov: float = 0.5

    #: Frequência de atualização dos fatores no espaço tangente.
    #: Como o SINGD é livre de inversão O(d³), pode rodar a cada passo (1) ou amortizado.
    inv_every: int = 1

    #: Calibração debiasada ligada por padrão, herdada da validação do ACEKTR.
    kl_cal_debias: bool = True

    #: Prior empírico do fator de calibração da KL.
    kl_fator_inicial: float = 15.0

    @classmethod
    def diagonal(cls, **kw):
        """Preset de alta eficiência de memória com fatores diagonais O(d)."""
        return cls(structure="diag", **kw)

    @classmethod
    def triangular(cls, **kw):
        """Preset com fatores triangulares inferiores."""
        return cls(structure="tril", **kw)

    @classmethod
    def ikfac(cls, **kw):
        """Preset no modo IKFAC desacoplado."""
        return cls(singd_mode="ikfac", **kw)


class ASINGD(ACKTR):
    """Actor-Critic com Gradiente Natural Estruturado Livre de Inversão (SINGD)."""

    algo = "asingd"

    def __init__(self, cfg: ASINGDConfig = None, model=None, variant=None):
        super().__init__(cfg or ASINGDConfig(), model=model, variant=variant)

    def _cria_precondicionador(self):
        c = self.cfg
        return SINGD(
            self.model,
            damping=c.damping,
            ema=c.kfac_ema,
            inv_every=c.inv_every,
            lr_cov=getattr(c, "lr_cov", 0.1),
            momentum_cov=getattr(c, "momentum_cov", 0.9),
            structure=getattr(c, "structure", "dense"),
            mode=getattr(c, "singd_mode", "singd"),
        )

    @staticmethod
    def _variante_da_regiao(cfg):
        """Identidade da variante na arena."""
        marcas = [ACKTR._variante_da_regiao(cfg)]
        if getattr(cfg, "structure", "dense") != "dense":
            marcas.append(cfg.structure)
        if getattr(cfg, "singd_mode", "singd") != "singd":
            marcas.append(cfg.singd_mode)
        if cfg.inv_every != 1:
            marcas.append(f"inv{cfg.inv_every}")
        return "+".join(marcas)

    def update(self, lote):
        saida = super().update(lote)
        saida["singd_inversao_livre"] = 1.0
        res = self.kfac.resumo()
        if "norma_media_K" in res:
            saida["singd_norma_k"] = res["norma_media_K"]
            saida["singd_norma_c"] = res["norma_media_C"]
        return saida


#: Apelidos de Trust Region para equivalência com ACKTR/ACEKTR
ASINGTRConfig = ASINGDConfig
ASINGTR = ASINGD

"""Agentes — cada um implementa `iterate()`; o laço comum vem de `base.py`."""

from .a2c import A2C, A2CConfig
from .acektr import ACEKTR, ACEKTRConfig
from .acktr import ACKTR, ACKTRConfig
from .acer import ACER, ACERConfig, retrace
from .alphazero import AlphaZero, AlphaZeroConfig
from .asingd import ASINGD, ASINGDConfig, ASINGTR, ASINGTRConfig
from .base import AgentBase, BaseConfig
from .dreamerv3 import DreamerV3, DreamerV3Config
from .dqn import DQN, DQNConfig
from .lbc import LBC, LBCConfig, MisturaBoltzmann, vtrace
from .meme import (MEME, MEMEConfig, MemoriaEpisodica, NormalizadorTD, PoliticaMEME,
                   coeficientes_soft_watkins, comprime, familia_beta_gamma, h_escala,
                   h_inversa, monta_extras, regiao_de_confianca, soft_watkins)
from .muzero import MuZero, MuZeroConfig
from .ppo import PPO, PPOConfig, compute_gae
from .rainbow import Rainbow, RainbowConfig
from .soap import (SOAP, PoliticaComOpcoes, SOAPConfig, gae_de_opcoes,
                   vantagem_de_opcao, espelha)

__all__ = [
    "AgentBase", "BaseConfig",
    "PPO", "PPOConfig", "compute_gae",
    "A2C", "A2CConfig",
    "ACER", "ACERConfig", "retrace",
    "ACKTR", "ACKTRConfig",
    "ACEKTR", "ACEKTRConfig",
    "ASINGD", "ASINGDConfig", "ASINGTR", "ASINGTRConfig",
    "AlphaZero", "AlphaZeroConfig",
    "DQN", "DQNConfig",
    "DreamerV3", "DreamerV3Config",
    "LBC", "LBCConfig", "MisturaBoltzmann", "vtrace",
    "MEME", "MEMEConfig", "PoliticaMEME", "familia_beta_gamma", "soft_watkins",
    "monta_extras", "comprime",
    "coeficientes_soft_watkins", "regiao_de_confianca", "NormalizadorTD",
    "MemoriaEpisodica", "h_escala", "h_inversa",
    "MuZero", "MuZeroConfig",
    "Rainbow", "RainbowConfig",
    "SOAP", "SOAPConfig", "PoliticaComOpcoes", "gae_de_opcoes", "vantagem_de_opcao", "espelha",
]

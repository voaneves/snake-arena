# Ablação do DQN: `target_update` com o truncamento por fome corrigido

Fecha a pergunta aberta em `ANTES_DO_ARTIGO.md`: a correção do DQN mudou duas coisas ao
mesmo tempo (truncamento por fome e `target_update` 2.000 → 250) e o efeito líquido foi
negativo. Este braço muda **uma** variável em relação ao `dqn/base` atual.

| | `dqn/base` | `dqn/base+alvo2000` |
|---|---|---|
| truncamento por fome | corrigido | corrigido |
| `target_update` | 250 | 2.000 |
| sementes | 0, 1, 2 | 0, 1, 2 |

## Previsão, registrada antes de rodar (2026-12-03)

A média das três sementes fica **a no máximo 5 pontos** da média de `dqn/base` (47,11), isto
é, voltar `target_update` para 2.000 **não** recupera os 57,43 antigos: o número antigo vinha
do bug. A previsão **falha** se a média for 53 ou mais (o `target_update` explica a queda) ou
42 ou menos (o alvo lento piora o agente corrigido).

## Ambiente

Protocolo e orçamento oficiais (5 M passos, 1.000 episódios de avaliação). Diferença
declarada: estas sementes rodam em **CPU** (Windows), e as de `dqn/base` rodaram em GPU
(Kaggle). O tempo de parede não é comparável entre os dois braços.

## Resultado

Pendente.

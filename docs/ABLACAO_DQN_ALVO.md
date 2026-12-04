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

| semente | score (1.000 episódios) | morte por fome |
|---|---|---|
| 0 | 30,35 | 1,1% |
| 1 | 31,67 | 0,0% |
| 2 | 26,83 | 16,3% |

Média **29,62**, mediana entre sementes 30,35. **A previsão falhou pelo lado de baixo** (limite:
42). Os "47,11" citados acima são a mediana entre sementes, que é o número da arena; a média de
`dqn/base` é 46,91. O veredito é o mesmo com qualquer um dos dois.

Código no commit `3187e98` (o `meta["commit"]` saiu `desconhecido` porque o treino rodou sobre
uma cópia por `git archive`). Cerca de 6 h por semente, três em paralelo.

O orçamento de gradiente é o mesmo nos dois braços: 19.454 atualizações aqui, e os 38.908
gravados em `dqn/base` são o dobro por causa da contagem dupla corrigida depois daquelas
execuções (`REVISAO_ALGORITMOS.md` §2.18).

## Descoberto depois de rodar: este braço não reverte a mudança antiga

A tabela e a previsão acima partem de uma premissa errada. Quando `dqn/base_antigo` foi
treinada (18/08), `target_update` era contado em **passos de ambiente**, não em atualizações de
gradiente. Com uma atualização a cada 256 passos (4 iterações × 64 ambientes), os 2.000
nominais davam uma sincronização a cada **8 atualizações**. O braço `base+alvo2000` usa 2.000
*atualizações*: 250 vezes a defasagem antiga e 8 vezes a atual.

O que ele mostra: com o truncamento corrigido, passar a defasagem de 250 para 2.000
atualizações derruba o score de cerca de 47 para cerca de 30. O que ele **não** mostra: de onde
vinham os 57,43. Para isso falta o braço com o truncamento corrigido e defasagem 8.

## Segundo braço: `dqn/base+alvo8`

Reproduz a defasagem **efetiva** antiga (`target_update = 8` atualizações) com o truncamento
corrigido. Fora o truncamento e a defasagem, a configuração de `dqn/base_antigo` e a de
`dqn/base` são iguais. Mesmo protocolo, sementes 0, 1, 2, CPU.

### Previsão, registrada antes de rodar (2026-12-03)

A **mediana** entre sementes (o número da arena) fica em **53 ou mais**: a defasagem curta, e
não o bug, explica a maior parte da queda de 57,43 para 47,11. A previsão **falha** abaixo de
53; entre 42 e 53, defasagens 8 e 250 não se distinguem por este critério, e os 57,43 não se
explicam pela defasagem.

### Resultado

| semente | score (1.000 episódios) | morte por fome |
|---|---|---|
| 0 | 31,06 | 26,2% |
| 1 | 53,39 | 7,0% |
| 2 | 62,86 | 27,8% |

Mediana **53,39**, média 49,10. Pelo critério registrado (mediana ≥ 53) a previsão **se
sustenta, por 0,39 ponto**. Não é evidência forte: as sementes vão de 31 a 63, e a média fica a
2,2 pontos da média de `dqn/base` (46,91). Com n=3 não dá para afirmar que a defasagem curta
explica os 57,43; dá para dizer que ela produz resultados nessa faixa em duas de três sementes,
com variância muito maior que a de defasagem 250.

A semente 2 encheu o tabuleiro em 7 dos 1.000 episódios (0,7%); em `dqn/base` nenhuma semente
fez isso (máximo 89 de 97).

O score do último passo também oscila muito: a semente 2 marcava 43,46 na avaliação de
4,75 M passos e 62,86 na de 5 M.

Mesmo orçamento (19.454 atualizações), código do mesmo pacote do braço anterior, CPU, cerca de
8,3 h por semente com três em paralelo.

**Observação posterior, não prevista:** com o truncamento corrigido, a defasagem 8 ainda
termina de 7% a 28% dos episódios por fome (contra 0% a 4% em `dqn/base`). Os 34,3% de
`dqn/base_antigo` tinham sido atribuídos ao bug; parte disso pode vir da defasagem. A
comparação não isola essa causa (muda também a plataforma), então fica como hipótese.

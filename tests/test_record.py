"""O porteiro do benchmark.

Se estes testes passam, é impossível um resultado fora do contrato virar uma linha no
gráfico da arena sem que alguém tenha desligado a validação de propósito.
"""

import json
import os
import sys

import numpy as np
import pytest

from snakeai.record import (
    CONTRATO,
    ORCAMENTO_OFICIAL,
    SCHEMA_VERSION,
    ContractViolation,
    Recorder,
    RunRecord,
    assert_valid,
    from_legacy_csv,
    load,
    load_all,
    model_card,
    save,
    validate,
)


def registro_valido(**kw):
    base = dict(
        algo="ppo",
        variant="resnet_small",
        seed=0,
        net="resnet_small",
        params=135_000,
        # a curva vai até o orçamento porque `validate` confere o que foi **gasto**, e
        # não o que o `config` declara — ver `docs/REVISAO_ALGORITMOS.md` §1.3
        curve=[
            {"global_step": 0, "train_score_mean": 1.0},
            {"global_step": 50_000, "train_score_mean": 4.0, "eval_score_mean": 3.5},
            {"global_step": ORCAMENTO_OFICIAL, "train_score_mean": 9.0,
             "eval_score_mean": 8.1},
        ],
        # as chaves de causa de fim fazem parte do protocolo atual — sem elas, o
        # registro é de uma régua anterior e `validate` reprova
        final={"episodes": 1000, "score_mean": 8.1, "completo": True,
               "fim_fome": 0.02, "fim_colisao": 0.85, "fim_tabuleiro_cheio": 0.13},
        config={"total_steps": ORCAMENTO_OFICIAL},
    )
    base.update(kw)
    return RunRecord(**base)


# ------------------------------------------------------------------- validação
def test_a_valid_record_passes():
    assert validate(registro_valido()) == []


def test_the_record_must_say_how_the_episodes_ended():
    """As chaves de causa de fim nasceram com o protocolo atual (a maçã final do episódio
    vencedor veio no mesmo commit). Exigi-las reprova sozinha qualquer registro medido com
    a régua antiga — que é a única forma de pegar isso, porque `episodes` e `completo`
    continuam iguais. Ver `docs/ANTES_DO_ARTIGO.md`."""
    r = registro_valido()
    problemas = validate(r)
    assert problemas == [], problemas

    antigo = registro_valido()
    antigo.final = {"episodes": 1000, "completo": True, "score_mean": 83.9,
                    "win_rate": 0.672, "score_max": 96}
    assert any("fim_fome" in p for p in validate(antigo))


def test_the_package_signature_stands_in_for_the_commit():
    """No Kaggle não há clone git e o `commit` sai como `desconhecido`. A assinatura que o
    gerador calcula identifica o pacote inteiro e vive dentro do próprio notebook."""
    import snakeai.record as rec_mod

    meta = rec_mod._ambiente()
    assert meta.get("assinatura_pacote") in (None, "")

    rec_mod.ASSINATURA_PACOTE = "0ff4681ca5371696"
    try:
        meta = rec_mod._ambiente()
        assert meta["assinatura_pacote"] == "0ff4681ca5371696"
    finally:
        del rec_mod.ASSINATURA_PACOTE


def test_configurations_with_fewer_than_three_seeds_are_named():
    """O contrato pede três sementes por configuração, mas isso era convenção escrita: a
    arena publicava um ACKTR de uma semente ao lado de um PPO de três."""
    from snakeai.record import SEMENTES_OFICIAIS, configuracoes_incompletas

    assert SEMENTES_OFICIAIS == 3
    registros = [registro_valido(algo="ppo", variant="resnet_small", seed=s)
                 for s in range(3)]
    registros.append(registro_valido(algo="acktr", variant="resnet_small", seed=0))
    faltando = configuracoes_incompletas(registros)
    assert [(c["algo"], c["variant"], c["sementes"]) for c in faltando] == \
           [("acktr", "resnet_small", 1)]


def test_env_spec_must_match_the_contract():
    r = registro_valido()
    r.env_spec["board_size"] = 20
    problemas = validate(r)
    assert any("board_size" in p for p in problemas)


def test_missing_env_spec_key_is_caught():
    r = registro_valido()
    del r.env_spec["starve_base"]
    assert any("starve_base" in p for p in validate(r))


def test_metric_must_be_score_not_length():
    """O erro original do repositório antigo, agora impossível de repetir em silêncio."""
    r = registro_valido()
    r.env_spec["metric"] = "length"
    assert any("metric" in p for p in validate(r))


def test_eval_must_use_the_official_episode_count():
    r = registro_valido(final={"episodes": 50, "score_mean": 8.1, "completo": True})
    assert any("episódios" in p for p in validate(r))


def test_incomplete_eval_is_rejected():
    r = registro_valido(final={"episodes": 1000, "score_mean": 8.1, "completo": False})
    assert any("incompleta" in p for p in validate(r))


def test_impossible_score_is_rejected():
    r = registro_valido(final={"episodes": 1000, "score_mean": 120.0, "completo": True})
    assert any("faixa" in p for p in validate(r))


def test_empty_curve_is_rejected():
    assert any("curva vazia" in p for p in validate(registro_valido(curve=[])))


def test_non_monotonic_steps_are_rejected():
    r = registro_valido(curve=[{"global_step": 10}, {"global_step": 5}])
    assert any("monotônico" in p for p in validate(r))


def test_net_and_params_are_required():
    assert any("net" in p for p in validate(registro_valido(net="")))
    assert any("params" in p for p in validate(registro_valido(params=0)))


def test_assert_valid_raises_with_a_useful_message():
    r = registro_valido(net="")
    with pytest.raises(ContractViolation) as e:
        assert_valid(r)
    assert "ppo/resnet_small/seed0" in str(e.value)
    assert "net" in str(e.value)


# ------------------------------------------------------- curvas não comparáveis
def test_non_comparable_records_skip_the_contract_but_need_a_caveat():
    r = registro_valido(comparable=False, caveat="", env_spec={"env": "outro"},
                        final={}, net="", params=0)
    assert any("caveat" in p for p in validate(r))

    r.caveat = "medido no ambiente antigo"
    assert validate(r) == []


# --------------------------------------------------------------------- gravação
def test_recorder_roundtrip(tmp_path):
    rec = Recorder("ppo", variant="resnet_small", seed=1, net="resnet_small",
                   params=135_000,
                   config={"lr": 3e-4, "total_steps": ORCAMENTO_OFICIAL},
                   root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    rec.log(50_000, train_score_mean=np.float32(4.0), eval_score_mean=3.5)
    rec.log(ORCAMENTO_OFICIAL, train_score_mean=9.0, eval_score_mean=8.1)
    rec.finish({"episodes": 1000, "score_mean": np.float64(8.1), "completo": True,
                "fim_fome": 0.02, "fim_colisao": 0.85, "fim_tabuleiro_cheio": 0.13})
    caminho = rec.save()

    assert os.path.exists(caminho)
    lido = load(caminho)
    assert lido.algo == "ppo"
    assert lido.seed == 1
    assert lido.config["lr"] == pytest.approx(3e-4)
    assert lido.final["score_mean"] == pytest.approx(8.1)
    assert lido.schema_version == SCHEMA_VERSION
    assert validate(lido) == []


def test_recorder_refuses_to_save_an_invalid_run(tmp_path):
    rec = Recorder("dqn", seed=0, net="", params=0, root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    rec.finish({"episodes": 10, "score_mean": 1.0})
    with pytest.raises(ContractViolation):
        rec.save()


def test_numpy_types_survive_serialization(tmp_path):
    rec = Recorder("a2c", seed=0, net="cnn3", params=1234,
                   config={"total_steps": ORCAMENTO_OFICIAL}, root=str(tmp_path))
    rec.log(np.int64(0), x=np.float32(1.5), y=np.int32(3), z=np.array([1, 2]))
    rec.log(ORCAMENTO_OFICIAL, x=np.float32(2.5))
    rec.finish({"episodes": 1000, "score_mean": np.float64(5.0), "completo": True,
                "fim_fome": 0.02, "fim_colisao": 0.85, "fim_tabuleiro_cheio": 0.13})
    caminho = rec.save()
    bruto = json.load(open(caminho, encoding="utf-8"))
    ponto = bruto["curve"][0]
    assert isinstance(ponto["x"], float) and isinstance(ponto["y"], int)
    assert ponto["z"] == [1, 2]


def test_provenance_is_stamped(tmp_path):
    rec = Recorder("ppo", seed=0, net="resnet_small", params=10, root=str(tmp_path))
    assert "commit" in rec.record.meta
    assert "numpy" in rec.record.meta
    assert "created_at" in rec.record.meta


def test_load_all_finds_and_sorts(tmp_path):
    for algo, seed in (("ppo", 1), ("ppo", 0), ("dqn", 0)):
        r = registro_valido(algo=algo, seed=seed)
        save(r, os.path.join(str(tmp_path), algo, "v", f"seed{seed}", "history.json"))
    todos = load_all(str(tmp_path))
    assert [(r.algo, r.seed) for r in todos] == [("dqn", 0), ("ppo", 0), ("ppo", 1)]


def test_eval_curve_only_returns_evaluated_points():
    x, y = registro_valido().eval_curve()
    assert x.tolist() == [50_000, ORCAMENTO_OFICIAL]
    assert y.tolist() == [3.5, 8.1]


def test_rel_path_matches_the_contract_layout():
    assert registro_valido().rel_path.replace("\\", "/") == \
        "runs/ppo/resnet_small/seed0/history.json"


def test_every_recorded_run_sits_where_its_identity_says():
    """A pasta de uma execução tem de ser a identidade que está dentro do `history.json`.

    `load_all` agrupa por `(algo, variant, seed)` lido do JSON, **não** pelo caminho — e o
    `plot.py` agrega as sementes da arena por esse mesmo par. Então uma execução gravada
    com um `variant` e movida para outra pasta à mão fica com a identidade da pasta antiga:
    ela some do grupo onde o caminho diz que está e reaparece, silenciosamente, dentro do
    grupo de outra configuração — misturando dois braços de uma ablação numa mediana só.

    Foi o que aconteceu com o A2C esparso: rodado antes de `A2CConfig.esparso()` existir,
    saiu com `sufixo_variante=""`, virou `a2c/resnet_small/seed0` e foi renomeado para
    `runs/a2c/resnet_small_esparso/seed0/` depois. A colisão só apareceria quando o braço
    denso — que é `a2c/resnet_small/seed0` por direito — fosse medido, e apareceria como
    uma mediana de duas sementes onde só existe uma.

    O caminho é a única coisa que um humano vê no `git status`; esta é a asserção que faz
    dele a fonte de verdade.
    """
    import pathlib

    raiz = pathlib.Path(__file__).resolve().parent.parent / "runs"
    if not raiz.is_dir():
        pytest.skip("sem `runs/` neste checkout")

    divergentes = []
    for caminho in sorted(raiz.rglob("history.json")):
        rel = caminho.relative_to(raiz.parent).as_posix()
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        pasta = caminho.parent.relative_to(raiz).as_posix()          # <algo>/<variant>/seedN
        identidade = f"{dados.get('algo')}/{dados.get('variant')}/seed{dados.get('seed')}"
        if pasta != identidade:
            divergentes.append(f"{rel}: identidade `{identidade}`")

    assert not divergentes, (
        "a identidade gravada não bate com a pasta — `load_all` vai agrupar estas "
        "execuções pelo `variant` do JSON, não pelo caminho:\n  "
        + "\n  ".join(divergentes))


# ---------------------------------------------------------------------- legado
def test_legacy_csv_becomes_a_non_comparable_record(tmp_path):
    csv_path = tmp_path / "epsgreedy" / "keras_training_data.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text(
        ",0,1,2,3\n"
        "0,3.0,16.0,0.0,-1.075\n"
        "1,5.0,40.0,0.1,-1.010\n"
        "2,7.0,90.0,0.2,0.500\n",
        encoding="utf-8",
    )
    r = from_legacy_csv(str(csv_path))
    assert r.comparable is False
    assert r.caveat
    assert r.variant == "epsgreedy"
    # comprimento 3 vira score 0 — a conversão que torna as curvas sobreponíveis
    assert r.curve[0]["train_score_mean"] == 0.0
    assert r.curve[2]["train_score_mean"] == 4.0
    assert validate(r) == [], "curva legada válida deve passar pela porta de contexto"


def test_legacy_csv_without_usable_rows_raises(tmp_path):
    ruim = tmp_path / "vazio.csv"
    ruim.write_text(",0,1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        from_legacy_csv(str(ruim))


def test_budget_is_part_of_the_contract():
    """Comparar 5 M passos com 500 mil mede paciência, não algoritmo."""
    curto = registro_valido(config={"total_steps": 500_000})
    assert any("orçamento" in p for p in validate(curto))
    sem = registro_valido(config={})
    assert any("total_steps" in p for p in validate(sem))


def test_contract_constant_is_the_documented_one():
    """Se alguém mexer no contrato, este teste obriga a mexer conscientemente."""
    assert CONTRATO["board_size"] == 10
    assert CONTRATO["metric"] == "score"
    assert CONTRATO["eval_episodes"] == 1000
    assert CONTRATO["eval_seed"] == 123
    assert CONTRATO["eval_safety"] is False


def test_no_test_writes_run_artifacts_into_the_repository():
    """Nenhum teste pode chamar `train()` sem redirecionar `runs_dir` e `ckpt_dir`.

    Isto é um meta-teste porque a falha é invisível pelo caminho normal: um teste sem esses
    dois parâmetros usa os padrões e escreve em `runs/<algo>/<variante>/seed0/` **dentro do
    repositório**. Foi o que aconteceu com `runs/ppo/resnet_tiny/seed0/`, e o diff aparecia
    só em `wall_s` — parece ruído, e por isso ninguém olhava. Num diretório com resultado de
    verdade, seria uma execução de 5 M passos sobrescrita por um teste de 400.

    A varredura é textual de propósito: exercitar isto de verdade exigiria rodar a suíte
    inteira duas vezes e comparar o `git status`, o que custa vinte minutos para proteger
    algo que uma expressão regular pega em milissegundos.
    """
    import pathlib
    import re

    faltando = []
    for caminho in sorted(pathlib.Path(__file__).parent.glob("test_*.py")):
        texto = caminho.read_text(encoding="utf-8")
        for m in re.finditer(r"def (test_\w+)\([^)]*\)[^\n]*\n(.*?)(?=\ndef |\Z)",
                             texto, re.S):
            nome, corpo = m.groups()
            if ".train(" in corpo and "runs_dir" not in corpo:
                faltando.append(f"{caminho.name}::{nome}")

    assert not faltando, (
        "estes testes chamam train() sem isolar o disco e vão sujar o repositório:\n  "
        + "\n  ".join(faltando))


# ------------------------------------------- a coluna com busca, campo de primeira classe
def _busca(**kw):
    base = {"episodes": 1000, "score_mean": 95.6, "completo": True,
            "num_simulations": 32, "checkpoint": "last",
            "fim_fome": 0.01, "fim_colisao": 0.04, "fim_tabuleiro_cheio": 0.95}
    base.update(kw)
    return base


def test_the_search_column_is_a_field_and_not_a_corner_of_meta():
    """Antes ela morava em `meta["com_busca"]`, gravada com `skip_validation=True`. O que
    mora em `meta` não passa por `validate()` — e isto é um resultado."""
    r = registro_valido(busca={"last_sims32": _busca()})
    assert validate(r) == []
    assert "busca" in json.loads(json.dumps(__import__("dataclasses").asdict(r)))


def test_a_search_entry_must_say_which_budget_produced_it():
    """`score_mean` sem `num_simulations` não é interpretável: é o número de um agente que
    não se sabe quanto pensou."""
    r = registro_valido(busca={"last": _busca(num_simulations=None)})
    assert any("num_simulations" in p for p in validate(r))
    fora = registro_valido(busca={"last_sims32": _busca(score_mean=1e9)})
    assert any("fora da faixa" in p for p in validate(fora))


def test_only_a_full_protocol_search_measurement_reaches_the_arena():
    """Uma espiada de 200 episódios e uma medição que estourou o teto de tempo ficam
    gravadas — e nenhuma das duas entra na coluna. A segunda é pior que a primeira: ela é
    enviesada para episódios curtos, que são justamente os ruins."""
    r = registro_valido(busca={
        "last_sims32": _busca(),                              # o protocolo inteiro
        "last_sims16": _busca(episodes=200, score_mean=94.0),  # espiada
        "last_sims64": _busca(completo=False, score_mean=96.0),  # estourou o tempo
    })
    assert validate(r) == [], "as três são gravadas sem violar o contrato"
    assert set(r.busca_oficial) == {"last_sims32"}
    assert r.melhor_com_busca()["score_mean"] == pytest.approx(95.6)


def test_the_best_search_measurement_can_be_filtered_by_checkpoint():
    r = registro_valido(busca={
        "last_sims32": _busca(score_mean=90.0, checkpoint="last"),
        "best_sims32": _busca(score_mean=95.6, checkpoint="best"),
    })
    assert r.melhor_com_busca()["score_mean"] == pytest.approx(95.6)
    assert r.melhor_com_busca("last")["score_mean"] == pytest.approx(90.0)
    assert r.melhor_com_busca("best")["score_mean"] == pytest.approx(95.6)
    assert registro_valido().melhor_com_busca() is None


def test_records_written_before_the_field_existed_are_migrated_on_load(tmp_path):
    """Migrar na leitura em vez de reescrever mantém os `history.json` já publicados byte
    a byte iguais — a assinatura de um registro é parte do que o torna citável."""
    r = registro_valido()
    r.meta["com_busca"] = {"last_sims32": _busca()}
    caminho = tmp_path / "history.json"
    save(r, str(caminho))
    # o arquivo em disco continua com a coluna no lugar antigo
    assert json.loads(caminho.read_text(encoding="utf-8"))["meta"]["com_busca"]
    lido = load(str(caminho))
    assert set(lido.busca) == {"last_sims32"}
    assert set(lido.busca_oficial) == {"last_sims32"}
    assert validate(lido) == []


def test_the_new_field_wins_over_the_migrated_one(tmp_path):
    """Se os dois lugares existirem, o campo manda — senão uma medição nova ficaria
    silenciosamente escondida por uma antiga."""
    r = registro_valido(busca={"last_sims32": _busca(score_mean=95.6)})
    r.meta["com_busca"] = {"last_sims32": _busca(score_mean=1.0)}
    caminho = tmp_path / "history.json"
    save(r, str(caminho))
    assert load(str(caminho)).busca["last_sims32"]["score_mean"] == pytest.approx(95.6)


# ------------------------------------------------------------------ model card
# O que estes testes trancam é uma frase só: **a pasta da execução se explica sozinha**.
# Ela é o que sai daqui para o mundo — para o GitHub, para um Release, para quem quiser
# conferir um número do RESULTADOS.md — e até aqui saía como três arquivos sem legenda.
def test_the_run_folder_gets_a_model_card(tmp_path):
    rec = Recorder("ppo", variant="resnet_small", seed=1, net="resnet_small",
                   params=135_000, config={"total_steps": ORCAMENTO_OFICIAL},
                   root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    rec.log(ORCAMENTO_OFICIAL, train_score_mean=9.0, eval_score_mean=8.1)
    rec.finish({"episodes": 1000, "score_mean": 8.1, "completo": True,
                "fim_fome": 0.02, "fim_colisao": 0.85, "fim_tabuleiro_cheio": 0.13})
    caminho = rec.save()

    cartao = os.path.join(os.path.dirname(caminho), "README.md")
    assert os.path.exists(cartao), "salvar o registro tem que deixar o model card junto"
    texto = open(cartao, encoding="utf-8").read()
    assert "ppo/resnet_small/seed1" in texto
    assert "8.10" in texto, "o número oficial é a primeira coisa que o cartão responde"
    assert "tools/reavaliar.py" in texto, "sem o caminho de conferência não é model card"


def test_the_model_card_lists_what_the_folder_actually_has(tmp_path):
    rec = Recorder("ppo", variant="v", seed=0, net="resnet_small", params=1,
                   config={"total_steps": ORCAMENTO_OFICIAL}, root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    rec.log(ORCAMENTO_OFICIAL, train_score_mean=9.0)
    rec.finish({"episodes": 1000, "score_mean": 8.1, "completo": True,
                "fim_fome": 0.0, "fim_colisao": 0.9, "fim_tabuleiro_cheio": 0.1})
    pasta = os.path.dirname(rec.save())
    os.makedirs(os.path.join(pasta, "modelos"), exist_ok=True)
    open(os.path.join(pasta, "modelos", "last.keras"), "wb").write(b"x" * 2048)

    texto = model_card(load(os.path.join(pasta, "history.json")), pasta)
    assert "last.keras" in texto, "o inventário sai do disco, não de uma lista fixa"
    assert "não retoma treino" in texto, "sem `.json`, a pasta não continua treino"


def test_the_model_card_says_what_does_not_come_back_on_resume(tmp_path):
    rec = Recorder("acktr", variant="v", seed=0, net="resnet_small", params=1,
                   config={"total_steps": ORCAMENTO_OFICIAL}, root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    rec.log(ORCAMENTO_OFICIAL, train_score_mean=9.0)
    rec.finish({"episodes": 1000, "score_mean": 8.1, "completo": True,
                "fim_fome": 0.0, "fim_colisao": 0.9, "fim_tabuleiro_cheio": 0.1})
    pasta = os.path.dirname(rec.save())
    os.makedirs(os.path.join(pasta, "modelos"), exist_ok=True)
    for ext in ("keras", "npz", "json"):
        open(os.path.join(pasta, "modelos", f"last.{ext}"), "wb").write(b"x")

    texto = model_card(load(os.path.join(pasta, "history.json")), pasta)
    assert "otimizadores" in texto, "o estado do Adam é metade do que faz retomar valer"
    assert "buffer de replay" in texto, "a limitação que vale para todos tem que estar lá"
    assert "K-FAC" in texto, "e a específica do agente também"


def test_a_partial_record_says_it_is_partial(tmp_path):
    """A gravação do meio do treino é a que mais confunde quem acha a pasta depois."""
    rec = Recorder("ppo", variant="v", seed=0, net="resnet_small", params=1,
                   config={"total_steps": ORCAMENTO_OFICIAL}, root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    pasta = os.path.dirname(rec.save(skip_validation=True))
    texto = open(os.path.join(pasta, "README.md"), encoding="utf-8").read()
    assert "andamento" in texto


def test_a_run_outside_the_contract_says_so_on_the_card(tmp_path):
    rec = Recorder("ppo", variant="v", seed=0, net="resnet_small", params=1,
                   config={"total_steps": ORCAMENTO_OFICIAL}, root=str(tmp_path))
    rec.log(0, train_score_mean=1.0)
    rec.log(ORCAMENTO_OFICIAL, train_score_mean=9.0)
    # 200 episódios em vez dos 1.000 do contrato: mede, mas não compete
    rec.finish({"episodes": 200, "score_mean": 8.1, "completo": True,
                "fim_fome": 0.0, "fim_colisao": 0.9, "fim_tabuleiro_cheio": 0.1})
    pasta = os.path.dirname(rec.save(skip_validation=True))
    texto = open(os.path.join(pasta, "README.md"), encoding="utf-8").read()
    assert "não entra na arena" in texto
    assert "200" in texto, "o cartão nomeia a violação, não só o fato de haver uma"


def test_every_published_run_has_an_up_to_date_card():
    """O `runs/` do repositório está em dia. É o teste que o CI usa como porteiro."""
    import subprocess

    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(os.path.join(raiz, "runs")):
        pytest.skip("sem `runs/` neste checkout")
    r = subprocess.run([sys.executable, os.path.join(raiz, "tools", "model_cards.py"),
                        "--conferir"], capture_output=True, text=True, cwd=raiz)
    assert r.returncode == 0, (
        "há pasta de execução sem model card ou com um desatualizado. "
        "Rode `python tools/model_cards.py`.\n" + r.stdout + r.stderr)


def test_model_cards_keeps_card_when_weights_are_absent(tmp_path):
    """Sem os `.keras` (fora do git): o cartão não é reescrito, mas o resto é conferido."""
    import shutil
    import subprocess
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    origem = os.path.join(raiz, "runs", "dqn", "base", "seed0")
    if not os.path.isdir(origem):
        pytest.skip("sem `runs/` neste checkout")
    pasta = tmp_path / "x" / "seed0"
    pasta.mkdir(parents=True)
    for nome in ("history.json", "README.md"):
        shutil.copy(os.path.join(origem, nome), pasta / nome)

    def rodar(*extra):
        return subprocess.run([sys.executable, os.path.join(raiz, "tools", "model_cards.py"),
                               str(tmp_path), *extra], capture_output=True, cwd=raiz)

    cartao = pasta / "README.md"
    original = cartao.read_bytes()
    assert rodar("--conferir").returncode == 0
    assert rodar().returncode == 0
    assert cartao.read_bytes() == original
    cartao.write_bytes(b"editado a mao\n" + original)
    assert rodar("--conferir").returncode == 1

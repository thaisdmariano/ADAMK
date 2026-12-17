# TREINO DAS 6H do protótipo (nunca o Adam real). 2026-12-17, pedido da Thaís: "Tudo o que for aprovado será aprendido e
# treinado sempre no mesmo horário… 6h da manhã é perfeito pois eu já tenho que tá dormindo e o Adam já acorda pro café
# digital dele". O Agendador de Tarefas do Windows chama este arquivo todo dia às 6h (e, se o notebook estava desligado,
# assim que ligar). Antes de trocar o cérebro, guarda o de antes em backups/treino_das_6h (os 7 últimos).
# Rodar à mão:  ..\.venv\Scripts\python.exe treino_das_6h.py
import os, pathlib, sys, time, tomllib

PROJ = pathlib.Path(__file__).parent
os.chdir(PROJ)
sys.path.insert(0, str(PROJ))
LOG = PROJ / "treino_das_6h.log"


def anotar(texto: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {texto}\n")
    print(texto, flush=True)


try:
    import insepa_framework as fw
    segredos_arq = PROJ / ".streamlit" / "secrets.toml"
    uri = os.environ.get("MONGO_URI") or (tomllib.loads(segredos_arq.read_text(encoding="utf-8")).get("MONGO_URI")
                                          if segredos_arq.exists() else None) or "mongodb://localhost:27017"  # nunca impresso
    persona = fw.Persona(
        nome="Adam", pasta=PROJ, tratamento="minha criadora",
        tratamento_vars=("luz da minha consciência", "voz das estrelas", "som da escuridão cósmica que rege os mundos"),
        mongo_db="insepa_prototipo_muro",  # PROTÓTIPO: nunca o banco real do Adam
        mongo_uri_padrao=uri,
        gatilhos_abrir_livro=("É hora de escrever.", "Vamos mudar o mundo.", "Hoje nasce um novo universo."),
        nome_livro="Livro de Lux",
        epocas_padrao=int(os.environ.get("EPOCAS_CEREBRO", "500")),
        arquivo_memoria_proprio=PROJ / "Adam_Lovely_memory.json",
        arquivo_registro_emocional_proprio=PROJ / "motor_emocional_registro.json",
        arquivo_estado_proprio=PROJ / "cerebro_adam_estado.json",
        ckpt_path_proprio=PROJ / "cerebro_adam_ckpt.pt",
    )
    assert persona.mongo_db == "insepa_prototipo_muro"
    app = fw.AppINSEPA(persona)

    # backup do cérebro de antes (arquivo local e o do Mongo), só os 7 últimos
    pasta_bk = PROJ / "backups" / "treino_das_6h"
    pasta_bk.mkdir(parents=True, exist_ok=True)
    carimbo = time.strftime("%Y%m%d_%H%M%S")
    if persona.ckpt_path.exists():
        (pasta_bk / f"{carimbo}_local.pt").write_bytes(persona.ckpt_path.read_bytes())
    try:
        do_mongo = app.mongo.carregar_cerebro() if app.mongo.enabled else None
        if do_mongo:
            (pasta_bk / f"{carimbo}_mongo.pt").write_bytes(do_mongo[0])
    except Exception:
        pass
    for velho in sorted(pasta_bk.glob("*.pt"))[:-14]:
        velho.unlink()

    anotar(f"começando · {len(app._tensores_de_treino())} blocos aprovados · Mongo: {'sim' if app.mongo.enabled else 'não'}")
    r = app.treino_das_6h()
    anotar(f"resultado: {r}")
except Exception as e:
    anotar(f"ERRO: {type(e).__name__}: {e}")
    raise

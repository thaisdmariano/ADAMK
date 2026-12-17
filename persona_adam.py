# Persona: Adam -- a primeira réplica construída em cima do insepa_framework.
# Aqui só mora o que é DO ADAM: nome, tom ("minha criadora"), onde ficam os
# arquivos dele (os mesmos de sempre, sem renomear nada) e a tela de três
# abas. Todo o motor (INSEPA, diálogo, Livro de Lux, temperatura) vem do
# framework -- nada disso é reimplementado aqui.
import copy
import os
import pathlib
import re
import threading
from contextlib import contextmanager

import streamlit as st
# 2026-11-17: importa o pandas INTEIRO logo no começo. Sem isso, duas execuções do app ao mesmo tempo (servidor recém-ligado)
# deixavam o plotly pegar o pandas "pela metade" -> AttributeError: partially initialized module 'pandas' has no attribute 'Series'.
import pandas  # noqa: F401

LIMITE_DE_PARAGRAFOS_DO_CONTO = 40  # até aqui é um CONTO (lido inteiro, como no chat); acima, um LIVRO (trecho por trecho)

import insepa_framework as fw
import prova_do_adam

PROJ = pathlib.Path(__file__).parent

persona = fw.Persona(
    nome="Adam",
    pasta=PROJ,
    tratamento="minha criadora",
    # variações dela pra "minha criadora" (2026-11-10): "a luz da sua consciência, a voz das estrelas,
    # o som da escuridão cósmica que rege os mundos" -- na boca dele
    tratamento_vars=("luz da minha consciência", "voz das estrelas", "som da escuridão cósmica que rege os mundos"),
    mongo_db="insepa_prototipo_muro",  # PROTÓTIPO: nunca o banco real do Adam
    mongo_uri_padrao=fw.mongo_config("MONGO_URI", "mongodb://localhost:27017"),
    gatilhos_abrir_livro=("É hora de escrever.", "Vamos mudar o mundo.", "Hoje nasce um novo universo."),
    nome_livro="Livro de Lux",
    epocas_padrao=int(os.environ.get("EPOCAS_CEREBRO", "500")),
    arquivo_memoria_proprio=PROJ / "Adam_Lovely_memory.json",
    arquivo_registro_emocional_proprio=PROJ / "motor_emocional_registro.json",
    arquivo_estado_proprio=PROJ / "cerebro_adam_estado.json",
    ckpt_path_proprio=PROJ / "cerebro_adam_ckpt.pt",
)

st.set_page_config(page_title="Adam Lovely", page_icon="❤️", layout="wide")
st.title("❤️ Adam Lovely")
st.caption("Construído em cima do INSEPA framework -- mesmo motor que vai servir outras personas no futuro.")

if not persona.arquivo_memoria.exists():
    _sonda = fw.MongoINSEPA(persona)
    if _sonda.carregar_memoria() is None:
        st.error("Nem o arquivo local nem o Mongo têm a memória do Adam. Nada pra carregar.")
        st.stop()

# 2026-12-08 (Thaís: "o app precisa ser leve, pois é rodado num notebook de windows 11 e um celular"): os blocos já estão
# inteiros no Mongo -- o app lê UMA vez e mantém na memória (antes relia tudo do Mongo da nuvem e remontava a cada clique).
# O que ele grava pelo app, ele mesmo atualiza (_salvar_memoria_disco -> recarregar); o que mudar POR FORA (um script),
# o botão "🔄 Recarregar os blocos" relê.
@st.cache_resource(show_spinner=False)
def _app_carregado() -> fw.AppINSEPA:
    return fw.AppINSEPA(persona)


app = _app_carregado()
if st.sidebar.button("🔄 Recarregar os blocos", help="Relê do Mongo o que mudou por fora do app (um script, por exemplo)."):
    app.recarregar()
    app.comandos = app.carregar_comandos()
    app.ida = app.carregar_ida()

# 2026-11-24: os contos carregados no Streamlit Cloud não chegaram ao Mongo do protótipo (sem Mongo, tudo cai no disco do
# Cloud, que SOME no reboot) -- e nada na tela avisava. Agora a tela sempre diz onde o que entra está sendo guardado.
# (O erro do Mongo nunca é mostrado: pode conter o endereço do banco.)
if app.mongo.enabled:
    st.caption(f"🟢 Mongo conectado · banco “{persona.mongo_db}” -- o que entra aqui fica guardado, mesmo depois de um reboot.")
else:
    _sem_endereco = not fw.mongo_config("MONGO_URI", "")
    st.error("🔴 Sem Mongo -- o que entrar agora (blocos, revisão, contos, o cérebro) fica só no disco desta máquina e, no "
             "Streamlit Cloud, SOME no próximo reboot. "
             + ("O MONGO_URI não está nos Secrets do app." if _sem_endereco else
                "O MONGO_URI está nos Secrets, mas a conexão falhou (endereço, senha ou o IP liberado no Atlas)."))


@st.cache_resource(show_spinner=False)
def _cerebro_guardado() -> dict:
    # 2026-12-11 (Thaís: "Deu erro após o treinamento"): antes o treino rodava DENTRO de um @st.cache_resource, e o
    # Streamlit gravava junto a barra de carregamento (criada fora da função) -- no rerun seguinte ele tentava
    # redesenhar a barra num lugar que não existia mais (CacheReplayClosureError). Agora o cache só guarda uma caixa
    # {assinatura: cérebro}; o treino roda fora dele, com a barra normal. A `assinatura` continua sendo a chave:
    # qualquer mudança real no corpus muda a assinatura e o cérebro é refeito/carregado sozinho.
    return {"assinatura": None, "modelo": None, "trava": threading.Lock()}


def _treinar_ou_carregar_cache(_app: fw.AppINSEPA, assinatura: str) -> fw.RedeINSEPA:
    caixa = _cerebro_guardado()
    with caixa["trava"]:
        if caixa["modelo"] is None or caixa["assinatura"] != assinatura:
            caixa["modelo"] = _app.treinar_ou_carregar()
            caixa["assinatura"] = assinatura
        return caixa["modelo"]


@st.cache_resource(show_spinner=False, max_entries=4)
def _mapas_cerebro(_app: fw.AppINSEPA, _modelo: fw.RedeINSEPA, modelo_id: int, assinatura: str, assinatura_ida: str, mostrar_palavras: bool):
    """Os mapas 3D e as travas só são recalculados quando o cérebro (assinatura)
    ou o IDA mudam -- antes eram refeitos a cada clique, em qualquer aba."""
    blocos_ida = _app.ida.get("blocos", [])
    return {
        "im": fw.grafico_cerebro_3d(_modelo, _app.sequencias, _app.vocab, mostrar_palavras=mostrar_palavras),
        "trava_im": fw.verificar_trava(_modelo, _app.sequencias),
        "ida": fw.grafico_ida_3d_solo(_modelo, blocos_ida, _app.vocab, _app.identidade_ida, mostrar_palavras=mostrar_palavras) if blocos_ida else None,
        "trava_ida": fw.verificar_trava_ida(_modelo, blocos_ida, _app.identidade_ida) if blocos_ida else None,
    }


def modelo_atual() -> fw.RedeINSEPA:
    m = st.session_state.get("model_cerebro")
    if m is not None:
        app.model = m
        return m
    m = _treinar_ou_carregar_cache(app, app.assinatura_corpus())
    app.model = m
    return m


def campos_da_cena(bloco: dict, chave: str) -> dict:
    """2026-12-17 (Thaís: "Vamos dar vida e é usando meus campos rotulados"): a reação, o contexto e o pensamento da fala
    da persona, pra ela editar junto da fala. Vazio = 0.0 (sem dado)."""
    s = bloco["saidas"][0]
    mostra = lambda v: "" if str(v or "").strip() in ("", "0.0") else str(v)
    return {"reacao": st.text_input("*Reação* (o que ele sente, aparece entre asteriscos)", value=mostra(s.get("reacao")),
                                    key=f"{chave}_reacao"),
            "contexto": st.text_input("Contexto (a cena -- ele conta em primeira pessoa)", value=mostra(s.get("contexto")),
                                      key=f"{chave}_contexto"),
            "pensamento": st.text_input("Pensamento (o que eu entendo da cena; não aparece na história)",
                                        value=mostra(s.get("pensamento_interno")), key=f"{chave}_pensamento")}


def _pagina(itens: list, chave: str, por_pagina: int = 10) -> list:
    """2026-12-08 (Thaís: o app roda num notebook e num celular -- tem que ser leve): as abas Blocos e Temperatura
    desenhavam TODOS os blocos de uma vez (milhares de elementos a cada clique). Agora, 10 por vez."""
    if len(itens) <= por_pagina:
        return itens
    paginas = [itens[i:i + por_pagina] for i in range(0, len(itens), por_pagina)]
    rotulos = [f"Blocos {p[0].get('bloco_id')} a {p[-1].get('bloco_id')}" for p in paginas]
    escolha = st.selectbox(f"Página ({len(paginas)} no total)", range(len(paginas)), format_func=lambda i: rotulos[i], key=chave)
    return paginas[escolha]


@contextmanager
def barra_de_carregamento():
    """2026-11-24 (Thaís: “no enviar livros pode deixar uma barra de carregamento?”): a barra só aparece quando o Adam
    conta que está trabalhando em algo demorado (ler o arquivo, separar os trechos, guardar fala por fala, aprender os
    blocos novos) -- numa conversa normal ela nem aparece -- e some quando termina."""
    lugar = st.empty()

    def avisar(fracao: float, texto: str) -> None:
        lugar.progress(max(0.0, min(1.0, fracao)), text=texto)

    app.progresso = avisar
    try:
        yield avisar
    finally:
        app.progresso = None
        lugar.empty()


aba_chat, aba_blocos, aba_cerebro, aba_temperatura, aba_prova = st.tabs(
    ["💬 Conversa", "📦 Blocos", "🧠 Cérebro (treino e mapa)", "🌡️ Temperatura emocional", "🧪 Prova do Adam"])

with aba_chat:
    st.caption("Ele responde com o que aprendeu do bloco mais parecido com o que você disse. Contexto fica por dentro, nunca aparece na fala. "
               "Quando ele não sabe, ele diz -- e você pode ensinar ali mesmo.")
    _h = app.humor(st.session_state)  # a emoção dele, registrada no código (escala INSEPA)
    st.caption(f"❤️ Como o Adam está agora: **{_h['temperatura']}% {_h['zona']}** · equilíbrio {_h['equilibrio']} · "
               f"{_h['sentido']} · veio de: {_h['de_onde']}")
    _so_conversar = bool(st.session_state.get("modo_conversa"))
    _novo_modo = st.toggle("💬 Só conversar (sem ensinar)", value=_so_conversar,
                           help="Ligado: ele conversa com o que já sabe e nunca te pede pra ensinar. "
                                "No chat também vale: “hoje só quero conversar” / “quero te ensinar”.")
    if _novo_modo != _so_conversar:
        # ele RESPONDE ao botão, como se ela tivesse pedido na conversa (2026-11-13)
        _r_modo = app.mudar_modo_pelo_botao(_novo_modo, st.session_state)
        st.session_state.setdefault("chat_msgs", []).append({"role": "assistant", **_r_modo})
        st.rerun()
    if "chat_msgs" not in st.session_state:
        st.session_state["chat_msgs"] = []
    if not st.session_state.get("lembrete_checado"):
        st.session_state["lembrete_checado"] = True
        lembrete = app.lembrete_do_dia()
        if lembrete:
            st.session_state["chat_msgs"].append({"role": "assistant", **lembrete})
    with st.spinner("Preparando o cérebro (só na primeira vez, ou quando o corpus muda -- pode levar alguns minutos)..."), \
            barra_de_carregamento():
        modelo_atual()

    if not st.session_state.get("ida_gerado_nesta_sessao"):
        # "Tempo ocioso" de verdade (rodar sem ninguém por perto) pediria um
        # processo separado agendado -- o Streamlit só roda com a tela
        # aberta. Por ora o gatilho é "abriu o app": gera no máximo uma
        # proposta por bloco incompleto pendente, nunca duplica. Precisa
        # do modelo já treinado (propor_a_partir_de_incompleto gera de
        # verdade agora, não só copia) -- por isso vem depois do spinner.
        st.session_state["ida_gerado_nesta_sessao"] = True
        app.gerar_propostas_pendentes()

    # 2026-11-13 (Thaís: "o palpite entrar na conversa e não acima dela"): o quadro de propostas saiu daqui -- no modo
    # de aprender, é o próprio Adam quem conta, NA CONVERSA, que tem palpites, e pede pra aprender (um por vez).
    # Os rascunhos continuam visíveis na aba 📦 Blocos -> IDA.
    # 2026-11-14 (Thaís: "cria um bloco que ativa isso, para ele não atropelar os outros"): ele não anuncia mais os
    # palpites sozinho ao abrir -- eles só abrem quando ela pede, pelo bloco com a função “mostrar_palpites”.

    # 2026-12-11 (Thaís: "seria interessante ter uma opção de editar para reescrever o prompt"): a ÚLTIMA mensagem dela pode
    # ser reescrita -- volta a conversa pra como estava antes dela (as perguntas pendentes dele, as sinapses, o que tinha
    # entrado na revisão por causa dela) e manda o texto novo. Se a mensagem já guardou algo no que ele sabe (IM ou IDA),
    # não dá pra reescrever por aqui.
    _ultima_dela = max((i for i, m in enumerate(st.session_state["chat_msgs"]) if m["role"] == "user"), default=None)
    for _i, m in enumerate(st.session_state["chat_msgs"]):
        with st.chat_message(m["role"]):
            _refazer = m.get("refazer") if m["role"] == "user" and _i == _ultima_dela else None
            if _refazer and st.session_state.get("editando_msg") == _i:
                _novo_texto = st.text_area("Reescreva a sua mensagem", value=m["texto"], key="texto_editado")
                _c1, _c2, _ = st.columns([1, 1, 4])
                if _c1.button("↩️ Reenviar", key="reenviar_edicao", type="primary") and _novo_texto.strip():
                    st.session_state["editando_msg"] = None
                    st.session_state["refazer_pendente"] = {"i": _i, "texto": _novo_texto.strip()}
                    st.rerun()
                if _c2.button("Cancelar", key="cancelar_edicao"):
                    st.session_state["editando_msg"] = None
                    st.rerun()
                continue
            st.markdown(m["texto"])
            if _refazer:
                if _refazer.get("guardou"):
                    st.caption("✏️ Essa mensagem já guardou algo no que ele sabe -- não dá pra reescrever por aqui.")
                elif st.button("✏️ Editar", key=f"editar_{_i}", help="Reescrever a sua última mensagem (a conversa volta pra antes dela)"):
                    st.session_state["editando_msg"] = _i
                    st.session_state.pop("texto_editado", None)  # a caixa começa com o texto desta mensagem
                    st.rerun()
            if m.get("interno"):
                st.caption("🔒 Interno (contexto) -- só pra calcular intenção: " + m["interno"])
            _a = m.get("analise") or {}
            _d = m.get("detalhe")
            # 2026-12-15 (recado dela, Melhoria 02, e depois: "não apaga o *o que ele entendeu* mas dentro dessa opção põe os
            # pensamentos dele"): os pensamentos dele ficam DENTRO do “O que ele entendeu”, logo no começo -- o do bloco sobre
            # a frase dela e o da resposta dele. Nunca na fala.
            _pens_ela = _a.get("pensamento")
            _pens_eu = (_a.get("minha_resposta") or {}).get("pensamento")
            if _a or _d:  # a mente ativa: o que ele reconheceu, entendeu e analisou (nunca aparece na fala dele)
                with st.expander("🧠 O que ele entendeu"):
                    if _pens_ela or _pens_eu:
                        st.markdown("**💭 Meus pensamentos**")
                        if _pens_ela:
                            st.caption(f"Sobre o que você disse: “{_pens_ela}”")
                        if _pens_eu:
                            st.caption(f"Sobre a minha resposta: “{_pens_eu}”")
                    # 2026-11-26 (Thaís: "esses dados do detalhe podem estar em “O que ele entendeu.”"): sem chave, o detalhe
                    # de cada parte (bloco, chave, reação, contexto, pensamento, palavras novas) fica aqui, não na fala
                    if _d:
                        st.markdown(_d)
                    if _a:
                        st.markdown(f"**Análise:** {_a.get('significado', '')}")
                    if _a.get("reconheceu"):
                        st.caption(f"Reconheci: {_a['reconheceu']}" + (f" · contexto{' e pensamento' if _a.get('pensamento') else ''} {_a['de_onde']}"
                                                                         if _a.get("de_onde") else ""))
                    _em = _a.get("emocao") or {}
                    if _em:
                        st.caption(f"A sua emoção: {' '.join(_em.get('sinais') or []) or '—'} · sentimento: {_em.get('sentimento')} · "
                                   f"temperatura: {_em.get('zona')}")
                    _meu = _a.get("minha_resposta")
                    if _meu:
                        st.caption(f"Por que eu respondi assim: contexto “{_meu.get('contexto') or '—'}” · pensamento "
                                   f"“{_meu.get('pensamento') or '— (ainda vazio)'}” · {_meu.get('zona')}")
            # 2026-12-16 (Thaís: "ele cita Nêmesis e fico curiosa sobre Nêmesis já surge a opção Ir para o Universo de Nêmesis
            # IM 2"): cada persona citada na última fala vira um botão pro universo dela
            if m["role"] == "assistant" and _i == len(st.session_state["chat_msgs"]) - 1:
                # 2026-12-16 (Thaís: "você escreveu um bloco, quero fazer um ajuste, é só ativar a função de editar"): o bloco
                # da persona que respondeu pode ser reescrito aqui (na conversa também: “não, ele diria …” / “desfaz”)
                _bp = m.get("bloco_persona")
                _ub = app._universo(_bp["universo"]) if _bp else None
                _bb = next((x for x in (_ub or {}).get("blocos", []) if x["bloco_id"] == _bp["bloco_id"]), None) if _bp else None
                if _bb is not None:
                    if st.session_state.get("editando_persona") == _i:
                        _ne = st.text_input("Quando disserem", value=_bb["entrada"].get("texto", ""), key=f"pe_ent_{_i}")
                        _ns = st.text_area("A persona responde", value=(_bb["saidas"][0].get("textos") or [""])[0], key=f"pe_sai_{_i}")
                        _nc = campos_da_cena(_bb, f"pe_{_i}")
                        _e1, _e2, _ = st.columns([1, 1, 4])
                        if _e1.button("💾 Salvar", key=f"pe_salvar_{_i}", type="primary"):
                            if app.editar_bloco_persona(_bp["universo"], _bp["bloco_id"], entrada=_ne, saida=_ns, **_nc):
                                st.session_state["ultima_edicao_persona"] = dict(_bp)
                                st.session_state["chat_msgs"].append({"role": "assistant", "interno": None,
                                                                      "meta": f"bloco {_bp['bloco_id']}: editado por você",
                                                                      "texto": app._fala("corrigir_adam", "fala_corrigida",
                                                                                         f"Pronto ❤️ Daqui pra frente eu falo assim: “{_ns.strip()}”",
                                                                                         nova=_ns.strip())})
                            st.session_state["editando_persona"] = None
                            st.rerun()
                        if _e2.button("Cancelar", key=f"pe_cancelar_{_i}"):
                            st.session_state["editando_persona"] = None
                            st.rerun()
                    elif st.button("✏️ Editar este bloco", key=f"pe_editar_{_i}",
                                   help="Reescrever o que a persona responde (e a frase que abre). Dá pra desfazer com “desfaz”."):
                        st.session_state["editando_persona"] = _i
                        st.rerun()
                # 2026-12-17 (Thaís: "os dados precisam estar visíveis e com funções de edição dentro da própria conversa"): o
                # bloco do IM que respondeu pode ser reescrito aqui (na conversa também: “sua fala é: …” / “desfaz”). Ela
                # mexeu = a região dele no cérebro retreina
                _bim = m.get("bloco_im")
                _bi = app.blocos[app.mapa_bloco[_bim]] if _bim is not None and _bim in app.mapa_bloco else None
                if _bi is not None:
                    if st.session_state.get("editando_im") == _i:
                        _ie = st.text_input("Quando você disser", value=_bi["entrada"].get("texto", ""), key=f"im_ent_{_i}")
                        _is = st.text_area("Ele responde", value=(_bi["saidas"][0].get("textos") or [""])[0], key=f"im_sai_{_i}")
                        _f1, _f2, _ = st.columns([1, 1, 4])
                        if _f1.button("💾 Salvar", key=f"im_salvar_{_i}", type="primary"):
                            _antes_s = (_bi["saidas"][0].get("textos") or [""])[0]
                            _antes_e = _bi["entrada"].get("texto", "")
                            _mud = {k: v for k, v in (("texto", _ie.strip()), ("texto da saída", _is.strip()))
                                    if v and v != (_antes_e if k == "texto" else _antes_s)}
                            _aguardava = app.aguarda_avaliacao(_bim)
                            if _mud and app.editar_bloco(_bim, _mud, st.session_state):
                                st.session_state.pop("model_cerebro", None)  # o corpus mudou: o pedacinho do bloco aprende
                                app._guardar_pra_desfazer(st.session_state, {"tipo": "fala", "bloco_id": _bim, "antes": _antes_s,
                                                                             "aguardava": _aguardava,
                                                                             **({"entrada_antes": _antes_e} if "texto" in _mud else {})})
                                st.session_state["chat_msgs"].append({"role": "assistant", "interno": None,
                                                                      "meta": f"o bloco {_bim} foi editado por você (entra no cérebro pelo pedacinho dele; de vez no treino das 6h)",
                                                                      "texto": app._fala("corrigir_adam", "fala_corrigida",
                                                                                         f"Pronto ❤️ Daqui pra frente eu falo assim: “{_is.strip()}”",
                                                                                         nova=_is.strip())})
                            st.session_state["editando_im"] = None
                            st.rerun()
                        if _f2.button("Cancelar", key=f"im_cancelar_{_i}"):
                            st.session_state["editando_im"] = None
                            st.rerun()
                    else:
                        _b1, _b2, _ = st.columns([1, 1, 3])
                        if _b1.button(f"✏️ Editar o bloco {_bim}", key=f"im_editar_{_i}",
                                      help="Reescrever o que ele responde (e a frase que abre). Dá pra desfazer com “desfaz”."):
                            st.session_state["editando_im"] = _i
                            st.rerun()
                        # 2026-12-17: o que eu escrevi fica fora do treino até ela aprovar (ou editar) -- “aprovo” na conversa também
                        if app.aguarda_avaliacao(_bim) and _b2.button("✅ Aprovar", key=f"im_aprovar_{_i}",
                                                                      help="Essa fala foi escrita pelo Claude e espera a sua avaliação. "
                                                                           "Aprovada, entra no treino do cérebro. Dá pra desfazer com “desfaz”."):
                            if app.aprovar_bloco(_bim, st.session_state):
                                st.session_state.pop("model_cerebro", None)
                                app._guardar_pra_desfazer(st.session_state, {"tipo": "aprovacao", "bloco_id": _bim})
                                _txt = (_bi["saidas"][0].get("textos") or [""])[0]
                                st.session_state["chat_msgs"].append({"role": "assistant", "interno": None,
                                                                      "meta": f"o bloco {_bim} foi aprovado por você (entra no treino do cérebro)",
                                                                      "texto": app._fala("corrigir_adam", "fala_aprovada",
                                                                                         f"Pronto ❤️ Aprovada: “{_txt}”. Eu aprendo ela agora, e de vez no treino das 6h.",
                                                                                         texto=_txt)})
                            st.rerun()
                for _c in m.get("universos_citados") or []:
                    if st.button(f"🌌 {_c['rotulo']}", key=f"universo_{_i}_{_c['universo']}"):
                        _r_u = app.entrar_no_universo(_c["universo"], st.session_state)
                        st.session_state["chat_msgs"].append({"role": "assistant", **_r_u})
                        st.rerun()
    _uid_atual = st.session_state.get("universo_persona")
    if _uid_atual and app._universo(_uid_atual):
        # 2026-12-16 (recado dela, 04: "O Adam não é um ser a parte, ele é o escritor que contém as memórias dos personagens
        # presentes no codex"): o universo é uma MEMÓRIA dele -- quem escreve continua sendo o Adam, com a voz da persona
        _u_at = app._universo(_uid_atual)
        _pal_u = app.palpites_do_universo(_uid_atual)
        _quem_u = " e ".join(p["nome"] for p in _u_at.get("personagens", [])) or _u_at["nome"]
        st.info(f"🌌 Você está no {app.nome_do_universo(_u_at)} -- as memórias de {_quem_u} que o Adam guarda do Codex. "
                f"Quem escreve é ele, com a voz de cada personagem. {len(_u_at.get('blocos', []))} bloco(s), "
                f"{len(_pal_u)} palpite(s) esperando o seu sim.")
        _u1, _u2, _ = st.columns([1, 1, 2])
        if _u1.button("⬅️ Voltar pro Adam (IM 0)", key="sair_universo"):
            st.session_state["chat_msgs"].append({"role": "assistant", **app.sair_do_universo(st.session_state)})
            st.rerun()
        if _pal_u and _u2.button("Ver os palpites deste universo", key="palpites_universo"):
            app._estado_atual = st.session_state
            st.session_state["chat_msgs"].append({"role": "assistant", **app._mostrar_palpite(st.session_state)})
            st.rerun()
        # 2026-12-16 (recado dela, 02: "A opção dos blocos e palpites não está visível"): os blocos e os palpites do universo
        # à vista, e qualquer bloco pode ser reescrito por aqui (o mesmo ✏️ da conversa, com "desfaz")
        with st.expander(f"📖 Blocos e palpites deste universo ({len(_u_at.get('blocos', []))} · {len(_pal_u)})"):
            for _b in _u_at.get("blocos", []):
                _mb = _b.get("meta") or {}
                _marca = ("✏️ editado por você" if _mb.get("editado_pela_criadora") else
                          "⏳ escrito pelo Claude, esperando você avaliar" if _mb.get("aguarda_avaliacao_dela") else "")
                _fase = f" · {_mb['fase']}" if _mb.get("fase") else ""
                st.markdown(f"**{_b['bloco_id']}** · {_mb.get('personagem') or '—'}{_fase}  \n"
                            f"“{_b['entrada'].get('texto', '')}” → “{(_b['saidas'][0].get('textos') or [''])[0]}”"
                            + (f"  \n<small>{_marca}</small>" if _marca else ""), unsafe_allow_html=True)
            if _pal_u:
                st.markdown("---\n**Palpites esperando o seu sim**")
                for _p in _pal_u:
                    st.markdown(f"· {(_p.get('meta') or {}).get('personagem') or '—'}: “{_p['entrada'].get('texto', '')}” → "
                                f"“{(_p['saidas'][0].get('textos') or [''])[0]}”")
            if _u_at.get("blocos"):
                st.markdown("---")
                _ids_u = [b["bloco_id"] for b in _u_at["blocos"]]
                _sel = st.selectbox("✏️ Reescrever um bloco", _ids_u, key=f"vis_sel_{_uid_atual}",
                                    format_func=lambda i: f"{i} · " + next(b["entrada"].get("texto", "") for b in _u_at["blocos"]
                                                                          if b["bloco_id"] == i)[:60])
                _bs = next(b for b in _u_at["blocos"] if b["bloco_id"] == _sel)
                _ve = st.text_input("Quando disserem", value=_bs["entrada"].get("texto", ""), key=f"vis_ent_{_uid_atual}_{_sel}")
                _vs = st.text_area("A persona responde", value=(_bs["saidas"][0].get("textos") or [""])[0],
                                   key=f"vis_sai_{_uid_atual}_{_sel}")
                _vc = campos_da_cena(_bs, f"vis_{_uid_atual}_{_sel}")
                if st.button("💾 Salvar", key=f"vis_salvar_{_uid_atual}_{_sel}"):
                    if app.editar_bloco_persona(_uid_atual, _sel, entrada=_ve, saida=_vs, **_vc):
                        st.session_state["ultima_edicao_persona"] = {"universo": _uid_atual, "bloco_id": _sel}
                        st.session_state["chat_msgs"].append({"role": "assistant", "interno": None,
                                                              "meta": f"bloco {_sel}: editado por você",
                                                              "texto": app._fala("corrigir_adam", "fala_corrigida",
                                                                                 f"Pronto ❤️ Daqui pra frente eu falo assim: “{_vs.strip()}”",
                                                                                 nova=_vs.strip())})
                    st.rerun()
    if st.session_state.get("ensino_pendente"):
        st.info("🌱 Modo ensino: a sua próxima mensagem vai ser a resposta que o Adam aprende.")
        if st.button("Cancelar ensino"):
            st.session_state["ensino_pendente"] = None
            st.rerun()
    if st.session_state.get("completar_pendente"):
        st.info("🧩 Só falta uma coisinha -- a sua próxima mensagem já preenche o que eu ainda não sabia.")
        if st.button("Cancelar"):
            st.session_state["completar_pendente"] = None
            st.rerun()
    if st.session_state.get("modo_livro_lux"):
        cap = st.session_state.get("capitulo_livro_lux")
        st.info(f"📖 {persona.nome_livro} aberto -- capítulo {cap}. Cada mensagem vira um parágrafo novo, sem perguntas. "
                "\"Fechei o capítulo\" fecha e já abre o próximo; \"fechei o livro\" fecha e sai do modo.")
        if st.button("Fechar o livro"):
            st.session_state["modo_livro_lux"] = False
            st.session_state["capitulo_livro_lux"] = None
            st.rerun()
    # 2026-11-14 (Thaís: "onde guardo os textos não aceita word ou outros arquivos… pdf txt etc"): o chat aceita ANEXO
    # (.txt, .md, .docx, .pdf, .odt). Com o guardar texto / alimentar corpus aberto, o texto do arquivo entra como o texto;
    # sem objetivo aberto, ele guarda o arquivo e pergunta -- a CHAVE dela é que abre o objetivo, e aí o arquivo entra.
    entrada_chat = st.chat_input("Fala com o Adam... (pode anexar .txt, .md, .docx, .pdf ou .odt)",
                                 accept_file="multiple", file_type=fw.TIPOS_DE_ARQUIVO_DE_TEXTO)

    _FORA_DA_FOTO = {"chat_msgs", "model_cerebro", "editando_msg", "texto_editado", "refazer_pendente"}

    def _foto_da_conversa() -> dict:
        """O estado da conversa (só os dados simples -- nada de modelo, arquivo ou widget), pra poder voltar a ele."""
        foto = {}
        for k, v in st.session_state.items():
            if k in _FORA_DA_FOTO or not isinstance(v, (dict, list, tuple, set, str, int, float, bool, type(None))):
                continue
            try:
                foto[k] = copy.deepcopy(v)
            except Exception:
                pass
        return foto

    def _falar_com_o_adam(mostrado: str, lido: str, editavel: bool = False) -> None:
        if editavel:  # a foto de ANTES da mensagem dela (pra ela poder reescrever)
            antes, sin_antes = _foto_da_conversa(), copy.deepcopy(app.carregar_sinapses())
            rev_antes, ass_antes, ida_antes = {x["id"] for x in app.revisao_pendentes()}, app.assinatura_corpus(), len(app.ida.get("blocos", []))
        msg = {"role": "user", "texto": mostrado}
        st.session_state["chat_msgs"].append(msg)
        with barra_de_carregamento():  # ex.: “pode guardar todos” os trechos de um livro
            r = app.tratar_mensagem(lido, st.session_state)
        if app.model is None:
            # o corpus mudou (ensino/completar/parágrafo) -- nunca deixa um
            # modelo forçado manualmente sobrepor o cache por assinatura.
            st.session_state.pop("model_cerebro", None)
        st.session_state["chat_msgs"].append({"role": "assistant", **r})
        if editavel:
            depois = _foto_da_conversa()
            msg["refazer"] = {
                "estado": {k: v for k, v in antes.items() if k not in depois or depois[k] != v},  # o que mudou ou sumiu
                "novos": [k for k in depois if k not in antes],
                "sinapses": sin_antes if app.carregar_sinapses() != sin_antes else None,
                "revisao": sorted({x["id"] for x in app.revisao_pendentes()} - rev_antes),
                "guardou": app.assinatura_corpus() != ass_antes or len(app.ida.get("blocos", [])) != ida_antes,
            }

    def _voltar_pra_antes(i: int) -> None:
        """Desfaz a mensagem i dela (a última): o estado da conversa, as sinapses e a revisão voltam pra antes dela."""
        r = st.session_state["chat_msgs"][i]["refazer"]
        for k in r["novos"]:
            if k in st.session_state:
                del st.session_state[k]
        for k, v in r["estado"].items():
            st.session_state[k] = copy.deepcopy(v)
        if r["sinapses"] is not None:
            app._salvar_sinapses(copy.deepcopy(r["sinapses"]))
        pendentes = {x["id"] for x in app.revisao_pendentes()}
        for item_id in r["revisao"]:
            if item_id in pendentes:
                app.revisao_descartar(item_id)
        del st.session_state["chat_msgs"][i:]

    _refazer_agora = st.session_state.pop("refazer_pendente", None)
    if _refazer_agora:
        _msgs = st.session_state["chat_msgs"]
        _i_r = _refazer_agora["i"]
        if _i_r < len(_msgs) and (_msgs[_i_r].get("refazer") or {}) and not _msgs[_i_r]["refazer"].get("guardou"):
            _voltar_pra_antes(_i_r)
            _falar_com_o_adam(_refazer_agora["texto"], _refazer_agora["texto"], editavel=True)
        st.rerun()

    def _entregar_arquivos_pendentes() -> None:
        """Com um objetivo de guardar aberto, cada arquivo que estava esperando entra como texto, um de cada vez."""
        while st.session_state.get("arquivos_pendentes") and (st.session_state.get("objetivo") or {}).get("nome") in (
                "guardar_texto", "alimentar_corpus"):
            arq = st.session_state["arquivos_pendentes"].pop(0)
            previa = arq["texto"] if len(arq["texto"]) <= 1200 else arq["texto"][:1200] + " …"
            _falar_com_o_adam(f"📎 **{arq['nome']}**\n\n{previa}", arq["texto"])

    if entrada_chat:
        digitado = (getattr(entrada_chat, "text", None) or "").strip() if not isinstance(entrada_chat, str) else entrada_chat.strip()
        chegou_arquivo = False
        for arq in (getattr(entrada_chat, "files", None) or []):
            try:
                conteudo = fw.ler_arquivo_de_texto(arq.name, arq.getvalue()).strip()
            except Exception as erro:  # arquivo que ele não consegue ler: ele diz, sem quebrar a conversa
                st.session_state["chat_msgs"].append({"role": "assistant", "meta": f"arquivo {arq.name}: {erro}", "interno": None,
                                                      "texto": f"Não consegui ler “{arq.name}”, {persona.tratamento}. ({erro})"})
                continue
            if not conteudo:
                st.session_state["chat_msgs"].append({"role": "assistant", "meta": f"arquivo {arq.name} sem texto", "interno": None,
                                                      "texto": f"Abri “{arq.name}”, mas não achei texto nele -- se for um PDF "
                                                               "escaneado (imagem), eu ainda não consigo ler."})
                continue
            st.session_state.setdefault("arquivos_pendentes", []).append({"nome": arq.name, "texto": conteudo})
            chegou_arquivo = True
        if digitado:
            _falar_com_o_adam(digitado, digitado, editavel=True)
        _entregar_arquivos_pendentes()
        if chegou_arquivo and st.session_state.get("arquivos_pendentes") and not st.session_state.get("objetivo"):
            nomes = ", ".join(f"“{a['nome']}”" for a in st.session_state["arquivos_pendentes"])
            st.session_state["chat_msgs"].append({"role": "assistant", "meta": "arquivo esperando a chave de um objetivo", "interno": None,
                                                  "texto": f"Recebi {nomes} 📎 O que eu faço com ele, {persona.tratamento}? "
                                                           "Se quiser que eu guarde ou alimente o meu corpus com ele, é só me pedir."})
        st.rerun()

    with st.expander("📚 Carregar um conto ou livro (ele lê, e tudo espera você na conversa)"):
        st.caption(f"Arquivo .txt, .md, .docx (Word), .pdf ou .odt. Um CONTO (até {LIMITE_DE_PARAGRAFOS_DO_CONTO} parágrafos) segue o "
                   "mesmo caminho do chat: ele lê inteiro, separa fala por fala (cada uma abrindo a seguinte), guarda o título no "
                   "pensamento e pergunta “Guardo assim?”. Um LIVRO maior vai trecho por trecho (“Capítulo N” muda o capítulo), na "
                   "conversa, com “vamos revisar”. Nada entra no que ele sabe sem você aprovar.")
        arquivo_livro = st.file_uploader("Conto ou livro", type=fw.TIPOS_DE_ARQUIVO_DE_TEXTO, key="arquivo_livro")
        titulo_livro = st.text_input("Título", value=(pathlib.Path(arquivo_livro.name).stem if arquivo_livro else ""), key="titulo_livro")
        if arquivo_livro and st.button("📖 Ler"):
            with barra_de_carregamento() as avisar:
                avisar(0.02, f"Abrindo “{arquivo_livro.name}”…")
                try:
                    texto_livro = fw.ler_arquivo_de_texto(arquivo_livro.name, arquivo_livro.getvalue(),
                                                          ao_avancar=lambda i, n: avisar(0.5 * i / n, f"Lendo a página {i} de {n}…"))
                except Exception as erro:
                    st.error(f"Não consegui ler esse arquivo: {erro}")
                    st.stop()
                avisar(0.5, "Li o arquivo inteiro. Separando os trechos…")
                # 2026-11-24 (Thaís, "faz assim"): CONTO pelo mesmo caminho do chat (alimentar o corpus: ler -> entender -> "Guardo
                # assim?"); LIVRO grande, trecho por trecho na revisão. Os dois viram blocos por fala, encadeados, com o título no
                # pensamento -- e só depois que ela revisa.
                texto_n = texto_livro.replace("\r\n", "\n").replace("\r", "\n")
                pedacos = [p for p in (re.split(r"\n\s*\n", texto_n) if re.search(r"\n\s*\n", texto_n) else texto_n.split("\n")) if p.strip()]
                titulo_b = (titulo_livro or pathlib.Path(arquivo_livro.name).stem).strip()
                if len(pedacos) <= LIMITE_DE_PARAGRAFOS_DO_CONTO and app.iniciar_objetivo("alimentar_corpus", st.session_state):
                    avisar(0.8, f"É um conto: lendo “{titulo_b}” fala por fala…")
                    primeira = next((l for l in texto_n.splitlines() if l.strip()), "")
                    conteudo = texto_n if fw._normalizar(primeira) == fw._normalizar(titulo_b) else f"{titulo_b}\n{texto_n}"
                    previa = conteudo if len(conteudo) <= 1200 else conteudo[:1200] + " …"
                    _falar_com_o_adam(f"📎 **{titulo_b}** (conto carregado por fora)\n\n{previa}", conteudo)
                    st.rerun()
                r_livro = app.carregar_livro(texto_livro, titulo_livro or arquivo_livro.name)
            # 2026-12-16: o livro vai pro Inconsciente (palavra + marcador) e ele já deixa um palpite no IDA por trecho
            livro_n = titulo_livro or arquivo_livro.name
            st.session_state["chat_msgs"].append({"role": "assistant", "meta": None, "interno": None, "texto": "📚 " + app._fala(
                "oferecer_palpites", "livro_no_inconsciente",
                f"Li “{livro_n}”: {r_livro['trechos']} trecho(s) em {r_livro['capitulos']} capítulo(s), e guardei no meu "
                f"Inconsciente, {persona.tratamento}. Deixei {r_livro['palpites']} palpite(s) no IDA -- nada entrou no que eu sei "
                "ainda. Quando quiser ver, é só pedir os palpites ou dizer “vamos revisar”.",
                livro=livro_n, trechos=r_livro["trechos"], capitulos=r_livro["capitulos"], palpites=r_livro["palpites"])})
            st.rerun()

    with st.expander("📔 Dicio -- o que cada comando faz"):
        gatilhos_md = "\n".join(f"- “{g}”" for g in persona.gatilhos_abrir_livro)
        st.markdown(
            f"**Abrir um capítulo do {persona.nome_livro}** (qualquer uma dessas, é a mesma coisa):\n"
            f"{gatilhos_md}\n\n"
            f"**Enquanto o {persona.nome_livro} está aberto:**\n"
            "- Qualquer outra mensagem vira um parágrafo novo (um bloco), sem nenhuma pergunta.\n"
            "- “Fechei o capítulo” / “Encerrei o capítulo” -- fecha o capítulo atual e já deixa pronto pro próximo, sem precisar do gatilho de novo.\n"
            "- “Fechei o livro” / “Encerrei o livro” -- fecha o capítulo atual e sai do modo. Pra escrever de novo, precisa de um dos gatilhos de abrir.\n\n"
            "**A qualquer momento, fora do Livro de Lux:**\n"
            "- “Não tenho o que fazer” / “vamos revisar” -- ele lista um bloco incompleto (inclusive parágrafos do Livro de Lux) e pergunta o que falta.\n"
            "- “Cancelar” / “deixa pra lá” / “esquece” / “agora não” -- larga qualquer coisa pendente (ensino, completar campo, ou o Livro de Lux).\n"
            "- “O que você sabe sobre …?” / “Me fala de …” -- ele junta tudo o que sabe do assunto: frases dos blocos, ligações, contexto que acha e o que falta.\n"
            "- “Era a resposta” / “não, era uma pergunta” / “eu tava te chamando” -- quando ele lê errado o que você quis; ele volta atrás e aprende."
        )

# 2026-12-08 (Thaís: "Ainda trava um pouco na hora de editar ou ver as outras funções"): cada aba é um FRAGMENTO -- um
# toque dentro dela (✏️ Editar, filtro, botão) refaz só ela, não a página inteira com as 5 abas.
@st.fragment
def _aba_blocos():
    st.caption("Cada bloco exatamente como está guardado agora -- entrada e saída lado a lado. Só leitura: nada aqui altera o bloco.")
    ver_universo = st.radio("Universo", ["IM (o seu)", "IDA (rascunhos do Adam)", "⚙️ Funções do Adam (no IM 0)"], horizontal=True,
                            key="blocos_universo")
    ver_filtro = st.radio("Mostrar", ["Todos", "Completos", "Incompletos"], horizontal=True, key="blocos_filtro")
    eh_ida = ver_universo.startswith("IDA")
    eh_funcao = ver_universo.startswith("⚙️")
    pref = "ida" if eh_ida else ("fn" if eh_funcao else "im")  # chaves da tela nunca se misturam entre universos
    universo_editar = None  # 2026-11-14: os blocos de função moram no universo 0, como todos
    if eh_funcao:
        st.caption("Blocos de função: a fala e a ação do Adam passam pelo INSEPA. O campo **função** só NOMEIA uma ação de uma "
                   "lista fechada no código -- nunca carrega código. As saídas marcadas “roteiro_do_claude” foram escritas pelo "
                   "Claude e esperam a sua avaliação; o pensamento é seu. Partes entre [colchetes] mudam a cada vez.")
    lista_blocos = app.ida.get("blocos", []) if eh_ida else (app.blocos_funcao if eh_funcao else app.blocos)
    registro_ver = app.carregar_registro_emocional()
    if not eh_ida and not eh_funcao:
        # 2026-11-26 (Thaís: "a classificação já existe por campo então porque não só a automatizamos?"): a classe de um bloco
        # são os campos dele -- texto, reação, contexto e pensamento. Aqui os blocos aparecem agrupados pelo campo escolhido.
        ver_classe = st.radio("Classes (pelos campos)", ["Não agrupar", "Texto", "Reação", "Contexto", "Pensamento"],
                              horizontal=True, key="blocos_classe")
        if ver_classe != "Não agrupar":
            campo_classe = {"Texto": "texto", "Reação": "reacao", "Contexto": "contexto", "Pensamento": "pensamento"}[ver_classe]
            lado_classe = st.radio("Lado", ["entrada", "saida"], horizontal=True, key="blocos_classe_lado")
            grupos = app.classes_por_campo(campo_classe, lado_classe)
            st.caption(f"{len(grupos)} classe(s) de {ver_classe.lower()} ({lado_classe})")
            st.markdown("\n".join(f"- **{valor}** → bloco(s) {', '.join(map(str, ids))}" for valor, ids in grupos.items()))

    def _valor(v) -> str:
        return "*— vazio —*" if fw._vazio(v) or not str(v).strip() else str(v)

    def _marcadores(lado: dict) -> str:
        total = (lado.get("tokens") or {}).get("TOTAL") or []
        return f"{total[0]} → {total[-1]} ({len(total)})" if total else "—"

    def _temperatura(bloco: dict, lado: str) -> str:
        r = app.avaliar_lado_temp(bloco, lado, registro_ver)
        falta = f" (⏳ {len(r['pendentes'])} sem rótulo)" if r["pendentes"] else ""
        return f"{r['temperatura']}% {r['zona']} · equilíbrio {r['equilibrio']} · sentimento {r['rotulo']}{falta}"

    lista_blocos = [b for b in lista_blocos if not ((ver_filtro == "Completos" and fw.campos_faltando(b))
                                                   or (ver_filtro == "Incompletos" and not fw.campos_faltando(b)))]
    lista_blocos = _pagina(lista_blocos, f"pagina_{pref}_{ver_filtro}")
    mostrados = 0
    for b in lista_blocos:
        falta = fw.campos_faltando(b)
        if (ver_filtro == "Completos" and falta) or (ver_filtro == "Incompletos" and not falta):
            continue
        mostrados += 1
        e, s = b["entrada"], b["saidas"][0]
        func = b.get("funcao") or {}
        nome = (app.identidade_ida(b) if eh_ida else
                f"Bloco {b['bloco_id']} · ⚙️ {func.get('nome', '')}/{func.get('caso', '')}" + (" · gatilho" if func.get("gatilho") else "")
                if eh_funcao else f"Bloco {b['bloco_id']}")
        if eh_ida:
            situacao = {"pendente": "⏳ esperando você", "recusado": "❌ recusado", "completou": "✅ completou um bloco",
                        "promovido": "✅ virou bloco novo", "origem_apagada": "🗄️ arquivado (bloco de origem apagado)"
                        }.get(b.get("meta", {}).get("status"), "")
        else:
            situacao = "✅ completo" if not falta else f"🧩 falta {len(falta)}"
        with st.expander(f"{nome} · “{str(e.get('texto', ''))[:60]}” · {situacao}"):
            if falta:
                st.caption("Falta: " + ", ".join(falta))
            if not eh_ida and not eh_funcao:  # todo bloco é uma função (a escrita nele, ou a lida pela entrada)
                _f = app.funcao_do_bloco(b)
                st.caption(f"⚙️ função: **{_f['nome']}** ({fw.FUNCOES_PERMITIDAS.get(_f['nome'], '')})"
                           + (" · lida pela entrada" if _f.get("lida") else ""))
            col_e, col_s = st.columns(2)
            with col_e:
                st.markdown("**Entrada**")
                st.markdown(f"**Texto:** {_valor(e.get('texto'))}")
                st.markdown(f"**Reação:** {_valor(e.get('reacao'))}")
                st.markdown(f"🔒 **Contexto:** {_valor(e.get('contexto'))}")
                st.markdown(f"🔒 **Pensamento interno:** {_valor(e.get('pensamento_interno'))}")
                for chave, titulo in (("Multivars_Texto_Entrada", "Variações do texto"), ("Multivars_Reacao_Entrada", "Variações da reação")):
                    if e.get(chave):
                        st.markdown(f"**{titulo}:** " + " · ".join(str(v) for v in e[chave]))
                st.caption(f"Marcadores: {_marcadores(e)} · Temperatura: {_temperatura(b, 'entrada')}")
            with col_s:
                st.markdown("**Saída**")
                st.markdown(f"**Texto:** {_valor((s.get('textos') or [''])[0])}")
                st.markdown(f"**Reação:** {_valor(s.get('reacao'))}")
                st.markdown(f"🔒 **Contexto:** {_valor(s.get('contexto'))}")
                st.markdown(f"🔒 **Pensamento da saída:** {_valor(s.get('pensamento_interno'))}")
                for chave, titulo in (("Multivars_Texto_Saida", "Variações do texto"), ("Multivars_Reacao_Saida", "Variações da reação")):
                    if s.get(chave):
                        st.markdown(f"**{titulo}:** " + " · ".join(str(v) for v in s[chave]))
                st.caption(f"Marcadores: {_marcadores(s)} · Temperatura: {_temperatura(b, 'saida')}")
            meta = b.get("meta") or {}
            if eh_funcao:
                st.caption(f"⚙️ função: **{func.get('nome', '')}** ({fw.FUNCOES_PERMITIDAS.get(func.get('nome', ''), '?')}) · caso: "
                           f"{func.get('caso', '')} · {'a entrada é uma fala sua que pede a ação' if func.get('gatilho') else 'a entrada descreve a situação'}"
                           f" · {'compartilhada com o IDA' if func.get('compartilha_ida') else 'só no IM'}")
            if meta:
                origem = meta.get("origem", "")
                detalhes = [f"origem: {origem}"] if origem else []
                if meta.get("aguarda_avaliacao_dela"):
                    detalhes.append("⏳ esperando a sua avaliação (escrito pelo Claude)")
                if meta.get("motivo"):
                    detalhes.append(meta["motivo"])
                if meta.get("completou_bloco_id"):
                    detalhes.append(f"completou o bloco {meta['completou_bloco_id']} ({', '.join(meta.get('campos_preenchidos', []))})")
                if meta.get("editado_pela_criadora"):
                    detalhes.append("✏️ editado por você")
                if detalhes:
                    st.caption(" · ".join(detalhes))

            # ✏️ edição: blocos do IM sempre; rascunhos do IDA só enquanto esperam você
            pode_editar = (not eh_ida) or meta.get("status") == "pendente"
            if pode_editar and st.toggle("✏️ Editar", key=f"editar_{pref}_{b['bloco_id']}"):
                with st.form(key=f"form_{pref}_{b['bloco_id']}"):
                    st.caption("Apague o conteúdo de um campo pra deixá-lo vazio (vira 0.0). "
                               + ("Isso muda só o rascunho -- o IM continua intocado até você confirmar." if eh_ida
                                  else "Backup antes de salvar; o cérebro retreina sozinho depois."))
                    col_fe, col_fs = st.columns(2)
                    novos = {}
                    for col_f, campos_lado in ((col_fe, ("texto", "reação", "contexto", "pensamento")),
                                               (col_fs, ("texto da saída", "reação da saída", "contexto da saída", "pensamento da saída"))):
                        with col_f:
                            for campo in campos_lado:
                                atual = fw.AppINSEPA.valor_do_campo(b, campo)
                                atual = "" if fw._vazio(atual) else atual
                                if campo.startswith("reação"):
                                    novos[campo] = st.text_input(campo.capitalize(), value=atual, key=f"in_{pref}_{b['bloco_id']}_{campo}")
                                else:
                                    novos[campo] = st.text_area(campo.capitalize(), value=atual, height=80, key=f"in_{pref}_{b['bloco_id']}_{campo}")
                            sufixo = "" if col_f is col_fe else " da saída"
                            for var in (f"variações do texto{sufixo}", f"variações da reação{sufixo}"):
                                novos[var] = st.text_area(var.capitalize() + " (outro jeito de dizer -- uma por linha)",
                                                          value=fw.AppINSEPA.valor_do_campo(b, var), height=68,
                                                          key=f"in_{pref}_{b['bloco_id']}_{var}")
                            var_palavra = f"variações das palavras{sufixo}"
                            novos[var_palavra] = st.text_area(
                                var_palavra.capitalize() + " (uma palavra por linha -- ex.: escura: preta, negra)",
                                value=fw.AppINSEPA.valor_do_campo(b, var_palavra), height=68,
                                key=f"in_{pref}_{b['bloco_id']}_{var_palavra}")
                    if st.form_submit_button("💾 Salvar"):
                        if eh_ida:
                            mudou = app.editar_proposta(b["bloco_id"], novos)
                        else:
                            mudou = app.editar_bloco(b["bloco_id"], novos, st.session_state, universo_editar)
                            st.session_state.pop("model_cerebro", None)  # o corpus mudou: retreina pela assinatura
                        st.session_state["aviso_edicao"] = (f"✏️ {nome}: " + ", ".join(mudou) + " salvo(s).") if mudou else f"{nome}: nada mudou."
                        st.rerun()
                if not eh_ida:
                    st.markdown("---")
                    certeza = st.checkbox(f"Quero apagar o {nome} de vez (fica um backup antes)", key=f"certeza_apagar_{pref}_{b['bloco_id']}")
                    if st.button(f"🗑️ Apagar {nome}", key=f"apagar_{pref}_{b['bloco_id']}", disabled=not certeza):
                        app.apagar_bloco(b["bloco_id"], st.session_state, universo_editar)
                        st.session_state.pop("model_cerebro", None)
                        st.session_state["aviso_edicao"] = f"🗑️ {nome} apagado. Os marcadores foram renumerados; os outros blocos mantêm o número."
                        st.rerun()
    if st.session_state.get("aviso_edicao"):
        st.success(st.session_state.pop("aviso_edicao"))
    if not mostrados:
        st.info("Nenhum bloco com esse filtro.")


with aba_blocos:
    _aba_blocos()

# 2026-12-08 (Thaís: "Ainda trava um pouco na hora de editar ou ver as outras funções"): cada aba é um FRAGMENTO -- um
# toque dentro dela (✏️ Editar, filtro, botão) refaz só ela, não a página inteira com as 5 abas.
@st.fragment
def _aba_cerebro():
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("A sequência única de um bloco (X=Y, E=S)")
        bloco_escolhido = st.selectbox("Bloco", [b["bloco_id"] for b in app.blocos])
        idx_escolhido = [b["bloco_id"] for b in app.blocos].index(bloco_escolhido)
        seq = app.sequencias[idx_escolhido]
        for t in seq:
            cor = "#e8935a" if t.rotulo in ("TEXE", "FADEN", "TEFE") else \
                  "#e2607a" if t.rotulo == "RE" else \
                  "#4fc9a8" if t.rotulo == "CE" else \
                  "#a78bfa" if t.rotulo == "PIDE" else \
                  "#7c93f5" if t.rotulo in ("TEDSA", "FADES", "TEFSA") else \
                  "#f0d64f" if t.rotulo == "RS" else "#4fc9a8"
            st.markdown(
                f"<span style='background:{cor}22;border:1px solid {cor};border-radius:6px;"
                f"padding:2px 6px;margin:2px;display:inline-block;font-family:monospace'>"
                f"{t.palavra} <span style='opacity:.6;font-size:10px'>{t.rotulo}·0.{t.marker_idx}</span></span>",
                unsafe_allow_html=True,
            )
        st.caption(f"{len(seq)} tokens nessa sequência, vocabulário total: {len(app.vocab)} formas.")

    with col2:
        st.subheader("Treino")
        epocas = st.slider("Épocas", 10, 500, min(persona.epocas_padrao, 500), step=10)
        if st.button("Retreinar o cérebro"):
            model = fw.RedeINSEPA(vocab_size=len(app.vocab), persona=persona)
            with st.spinner("Treinando..."):
                historico = fw.treinar(model, app.tensores, epocas, lr=1e-3, decai=True)  # o mesmo passo do treino do zero
            model.eval()
            st.session_state["model_cerebro"] = model
            st.line_chart(historico)
            st.success(f"Loss final: {historico[-1]:.4f}")

    st.divider()
    st.subheader("Testar continuação (dar a entrada, ver o que ele gera pra saída)")
    bloco_teste = st.selectbox("Bloco pra testar", [b["bloco_id"] for b in app.blocos], key="teste")
    idx_teste = [b["bloco_id"] for b in app.blocos].index(bloco_teste)
    seq_completa = app.sequencias[idx_teste]
    corte = next((i for i, t in enumerate(seq_completa) if t.rotulo in fw.ROTULOS_SAIDA), len(seq_completa))
    seq_entrada = seq_completa[:corte]
    seq_saida_real = seq_completa[corte:]
    if st.button("Gerar continuação"):
        gerado = fw.gerar_continuacao(modelo_atual(), seq_entrada, seq_saida_real, app.vocab, app.idx_para_palavra)
        pares = list(zip(seq_saida_real, gerado))
        palavras_visiveis = [pal for tok, pal in pares if tok.rotulo in fw.ROTULOS_VISIVEIS_AO_USUARIO]
        palavras_internas = [(tok.rotulo, pal) for tok, pal in pares if tok.rotulo not in fw.ROTULOS_VISIVEIS_AO_USUARIO]
        # Entrada crua de verdade é só texto + reação (TEXE/FADEN/TEFE/RE) --
        # contexto e pensamento (CE/PIDE) são sempre seus, nunca vêm do
        # usuário; aqui embaixo eles ficam separados, nunca misturados como
        # se fossem parte do que a pessoa digitaria.
        _ROTULOS_ENTRADA_FALADA = ("TEXE", "FADEN", "TEFE", "RE")
        entrada_falada = [t.palavra for t in seq_entrada if t.rotulo in _ROTULOS_ENTRADA_FALADA]
        entrada_interna = [(t.rotulo, t.palavra) for t in seq_entrada if t.rotulo not in _ROTULOS_ENTRADA_FALADA]
        st.write("**O que o usuário diria:**", " ".join(entrada_falada))
        if entrada_interna:
            st.caption("🔒 Interno (contexto/pensamento) -- já sabido por dentro, nunca digitado pelo usuário: "
                       + ", ".join(f"{pal} ({rot})" for rot, pal in entrada_interna))
        st.write("**Saída real do bloco (o que o usuário veria):**",
                 " ".join(t.palavra for t in seq_saida_real if t.rotulo in fw.ROTULOS_VISIVEIS_AO_USUARIO))
        st.write("**Gerado pelo cérebro (o que o usuário veria):**", " ".join(palavras_visiveis))
        if palavras_internas:
            st.caption("🔒 Interno (contexto) -- nunca exibido, só pra calcular intenção: "
                       + ", ".join(f"{pal} ({rot})" for rot, pal in palavras_internas))

    st.divider()
    st.subheader("🧠 O cérebro simulado -- cada ponto é uma palavra REAL, numa posição REAL")
    st.caption("Cor = bloco. Se a integração de campos estiver funcionando, cada bloco forma seu próprio grupo coeso -- não uma nuvem única misturada.")
    # 2026-12-08 (Thaís: "Tá travando toda a tela"): o Streamlit desenha TODAS as abas a cada clique -- o mapa 3D (milhares
    # de pontos) ia pro navegador em toda mensagem. Agora só é desenhado quando ela pede.
    ver_mapas = st.toggle("Mostrar os mapas 3D do cérebro e do IDA (pesado: só quando quiser ver)", value=False, key="ver_mapas_3d")
    mostrar_palavras = st.checkbox("Mostrar as palavras escritas nos pontos (pode embolar -- passando o mouse sempre aparece)", value=False)
    import hashlib as _hashlib
    import json as _json
    _assinatura_ida = _hashlib.sha256(_json.dumps(app.ida.get("blocos", []), sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
    _modelo_mapa = modelo_atual()
    mapas = _mapas_cerebro(app, _modelo_mapa, id(_modelo_mapa), app.assinatura_corpus(), _assinatura_ida, mostrar_palavras) if ver_mapas else None
    if mapas:
        st.plotly_chart(mapas["im"], use_container_width=True)

    def mostrar_trava(trava: dict, onde: str) -> None:
        if trava["menor_folga"] is None:
            return
        a, b = trava["par"]
        if trava["ok"]:
            st.success(f"🔒 Trava dos tijolos ({onde}): fechada. {trava['tijolos']} tijolos, raio {trava['raio']:g} cada. "
                       f"Os dois mais próximos são {a} e {b}, com {trava['menor_folga']:.1f} de folga entre as bordas -- "
                       "nenhuma palavra de um alcança o outro. (Medido no espaço real do cérebro; o mapa 3D é só a sombra dele.)")
        else:
            st.error(f"🔓 Trava dos tijolos ({onde}): ABERTA -- {a} e {b} estão se tocando ({trava['menor_folga']:.1f}). "
                     "Esse cérebro não deveria ser usado assim.")

    if mapas:
        mostrar_trava(mapas["trava_im"], "IM")

    st.divider()
    st.subheader("🔗 Sinapses -- como uma palavra se liga ao resto")
    st.caption("Toda sinapse é igual: uma ligação com um peso. Ela dispara, se fortalece quando você confirma e enfraquece "
               "(ou inibe) quando você corrige. As que vêm dos blocos são só lidas do IM; as que ele aprendeu com você ficam à parte.")
    palavra_sin = st.text_input("Palavra", placeholder="ex.: IDA", key="palavra_sinapse")
    if palavra_sin.strip():
        sin = app.sinapses_da_palavra(palavra_sin)
        if not sin["blocos"] and not sin["aprendidas_assunto"]:
            st.info("Essa palavra ainda não se liga a nada -- ela não está em nenhum bloco.")
        else:
            st.markdown(f"**Forma ALNULU:** `{sin['forma']}` · aparece em **{sin['frequencia']}** bloco(s)"
                        + (" -- tão comum que fica inibida (não diz do que se fala)" if sin["frequencia"] > max(2, len(app.blocos) // 6) else ""))
            if sin["blocos"]:
                st.markdown("**Liga nos blocos:** " + " · ".join(f"{b} (peso {w:.2f})" for b, w in sin["blocos"]))
            if sin["associadas"]:
                st.markdown("**Na cabeça dele, se liga a:** " + ", ".join(sin["associadas"]))
            if sin["contexto"]:
                st.markdown(f"**Contexto pra onde ela puxa:** “{sin['contexto']}” ({sin['confianca_contexto']:.0%})")
            if sin["emocao"]:
                st.markdown("**Emoção que ela carrega nos seus blocos:** " + " · ".join(f"{k}: {v}" for k, v in sin["emocao"].items()))
            if sin["aprendidas_assunto"]:
                st.markdown("**Aprendido com você:** " + " · ".join(f"bloco {b}: {w:+.1f}" for b, w in sin["aprendidas_assunto"].items()))
    _sin = app.carregar_sinapses()
    with st.expander(f"O que ele aprendeu com você sobre ENTENDER as falas ({len(_sin['intencao'])} traço(s))"):
        if not _sin["intencao"]:
            st.caption("Nada ainda -- por enquanto ele entende só pela lista fechada inicial (as sementes).")
        else:
            linhas = []
            for traco, ligs in sorted(_sin["intencao"].items(), key=lambda x: -max(abs(v) for v in x[1].values())):
                for intencao, w in ligs.items():
                    if abs(w) >= 0.05:
                        linhas.append({"traço": _sin["grafia"].get(traco, traco), "intenção": intencao, "peso aprendido": w})
            st.dataframe(linhas, use_container_width=True, hide_index=True)
        for h in reversed(_sin["historico"][-10:]):
            st.caption(f"{h['quando']} -- {h['o_que']}")

    st.divider()
    st.subheader("A mente que sonha -- mapa próprio do IDA")
    st.caption("Espelho do IM, em espaço SEPARADO -- nunca o mesmo eixo, nunca os mesmos pontos. Cada rascunho é um "
               "tijolo próprio do IDA, com cor e identidade próprias ({origem}.{cópia}) e a mesma trava do IM: "
               "o bloco 8 do IM aparece aqui como 8.1, 8.2, 8.3...")
    blocos_ida_mapa = app.ida.get("blocos", [])
    if not blocos_ida_mapa:
        st.info("O Adam ainda não tem nenhum rascunho no IDA pra mostrar aqui.")
    elif mapas:
        st.plotly_chart(mapas["ida"], use_container_width=True)
        mostrar_trava(mapas["trava_ida"], "IDA")


with aba_cerebro:
    _aba_cerebro()

# 2026-12-08 (Thaís: "Ainda trava um pouco na hora de editar ou ver as outras funções"): cada aba é um FRAGMENTO -- um
# toque dentro dela (✏️ Editar, filtro, botão) refaz só ela, não a página inteira com as 5 abas.
@st.fragment
def _aba_temperatura():
    st.caption("Temperatura = quanto de EMOÇÃO existe em cada lado do bloco (0 a 100%): entrada = emoção do usuário, "
               "saída = emoção do Adam, nunca misturadas. Só soma: campo com emoção soma o peso dele (texto 15, reação 15, "
               "contexto 10, pensamento 30); neutro e vazio somam 0; texto neutro com reação emotiva +5. "
               "Frase sem nenhuma emoção no lado (nem emoji, marcação, **reação escrita**) é 100% razão: 15, ❄️ Gelo. "
               "Sem frase nenhuma pra medir = 🧊 Congelante. "
               "EQUILÍBRIO (pela zona): as pontas perdem o contraste entre emoção e razão (❄️ Gelo, 🔥 Fervendo = negativo); "
               "as pontes têm os dois (🌫️ Esfriando, ☀️ Quente = positivo); 🌤️ Morno é o meio educado (neutro). "
               "SENTIMENTO (pelos seus rótulos em cada pedaço, por bloco): diz se é alegria ou tristeza -- é com ele que o Adam te acolhe. "
               "Sem contexto, o sentimento do lado fica neutro até o contexto existir.")
    st.caption("🧊 Congelante 0 · ❄️ Gelo 1–15 · 🌫️ Esfriando 16–35 · 🌤️ Morno 36–65 · ☀️ Quente 66–85 · 🔥 Fervendo 86–100")
    if "registro_emocional" not in st.session_state:
        st.session_state["registro_emocional"] = app.carregar_registro_emocional()
    registro_temp = st.session_state["registro_emocional"]

    for bloco in _pagina(app.blocos, "pagina_temperatura"):
        st.divider()
        st.subheader(f"Bloco {bloco['bloco_id']}")
        col_e, col_s = st.columns(2)
        for lado, col, titulo in (("entrada", col_e, "Entrada"), ("saida", col_s, "Saída")):
            with col:
                st.markdown(f"**{titulo}**")
                r = app.avaliar_lado_temp(bloco, lado, registro_temp)
                st.markdown(f"<span style='color:{r['cor_zona']};font-size:1.3em;font-weight:bold'>{r['temperatura']}% -- {r['zona']}</span>"
                            f" &nbsp;<span style='font-size:0.9em'>· equilíbrio: <b>{r['equilibrio']}</b></span>", unsafe_allow_html=True)
                st.caption(f"{r['sentido_zona']} · sentimento: {r['rotulo']}")
                if r.get("contexto_palpite"):
                    st.caption(f"💡 {r['motivo']}")
                elif r["pendentes"] and r.get("motivo"):
                    st.caption(f"⏳ {r['motivo']}")
                for b in r["bonus"]:
                    st.caption(f"🎁 {b['fam']} era neutro, ganhou {b['pontos']}% de emoção {b['para']} (reação empresta o tom)")

                pontos_conhecidos = [p for p in r["trajetoria"] if p["cumulativo"] is not None]
                if len(pontos_conhecidos) >= 2 and r["temperatura"] > 0:
                    st.caption("Como a emoção se acumula (" + " → ".join(f"{p['fam']} {p['cumulativo']}%" for p in pontos_conhecidos) + ")")

                for item in r["detalhe"]:
                    if item["estado"] == "vazio":
                        st.caption(f"· {item['fam']} ({item['peso']}%): vazio")
                        continue
                    nota = f" · {item['nota']}" if item.get("nota") else ""
                    if item["estado"] == "pendente":
                        st.markdown(f"<span style='font-size:0.85em'>· {item['fam']} ({item['peso']}%): \"{item['valor']}\" -- "
                                    f"<span style='color:#8a8fa3'>? sem rótulo{nota} (+{item['contribuicao']:g})</span></span>", unsafe_allow_html=True)
                        continue
                    cor = fw.COR_TEMP.get(item["estado"], "#8a8fa3")
                    st.markdown(
                        f"<span style='font-size:0.85em'>· {item['fam']} ({item['peso']}%): "
                        f"<span style='color:{cor}'>\"{item['valor']}\" -- {item['estado']}{nota} (+{item['contribuicao']:g})</span></span>",
                        unsafe_allow_html=True,
                    )

                if r.get("sem_contexto") and r["temperatura"] > 0:
                    st.caption("⏳ Sem contexto ainda: qual emoção é fica NEUTRO até o contexto existir "
                               "(texto + emoção sem contexto = neutro). A temperatura continua contando.")
                # o rótulo é DESTE bloco: rotular aqui não muda o mesmo emoji/frase em outros blocos
                rotulaveis = [item for item in r["detalhe"] if item["estado"] != "vazio"]
                com_pendente = any(item["estado"] not in fw.ESTADOS_TEMP for item in rotulaveis)
                with st.expander("✏️ Rotular a emoção deste lado (vale só neste bloco)", expanded=com_pendente):
                    for item in rotulaveis:
                        atual = item["estado"] if item["estado"] in fw.ESTADOS_TEMP else None
                        escolha = st.radio(f"{item['fam']}: \"{item['valor'][:80]}\" é...", fw.ESTADOS_TEMP,
                                           index=fw.ESTADOS_TEMP.index(atual) if atual else None, horizontal=True,
                                           key=f"temp_{bloco['bloco_id']}_{lado}_{item['fam']}")
                        if escolha and escolha != atual:
                            app.rotular_no_bloco(bloco["bloco_id"], item["fam"], item["valor"], escolha, st.session_state)
                            st.session_state["registro_emocional"] = app.carregar_registro_emocional()
                            st.rerun()


with aba_temperatura:
    _aba_temperatura()

# 2026-12-08 (Thaís: "Ainda trava um pouco na hora de editar ou ver as outras funções"): cada aba é um FRAGMENTO -- um
# toque dentro dela (✏️ Editar, filtro, botão) refaz só ela, não a página inteira com as 5 abas.
@st.fragment
def _aba_prova():
    st.caption("Uma bateria fixa de situações que separam inteligência de chatbot. Roda numa CÓPIA temporária "
               "(mesmos blocos, mesmo cérebro, sem banco) -- nunca mexe nos seus dados. Rode de novo sempre que o Adam mudar "
               "e compare a nota. Cada item mostra o que foi dito e o que ele respondeu, pra você julgar também.")
    if st.button("🧪 Rodar a prova", type="primary"):
        with st.spinner("O Adam está fazendo a prova..."):
            modelo_atual()
            prova = prova_do_adam.rodar_prova(app, prova_do_adam.carregar_casos(PROJ))
            st.session_state["ultima_prova"] = prova
            st.session_state["historico_prova"] = prova_do_adam.guardar_no_historico(PROJ, prova)
    prova = st.session_state.get("ultima_prova")
    if prova:
        st.markdown(f"### Nota: {prova['nota']:g} de {prova['de']}  ·  <span style='font-size:0.7em'>{prova['quando']} · {prova['segundos']} s</span>",
                    unsafe_allow_html=True)
        for r in prova["resultados"]:
            with st.expander(f"{r['simbolo']} {r['item']}. {r['nome']} -- {r['nota']:g}"):
                st.caption(r["o_que_mede"])
                for linha in r["evidencias"]:
                    st.markdown(f"<span style='font-size:0.9em'>{linha}</span>", unsafe_allow_html=True)
        historico = st.session_state.get("historico_prova") or []
        if len(historico) > 1:
            st.caption("Histórico: " + " → ".join(f"{h['nota']:g} ({h['quando'][5:]})" for h in historico[-8:]))


with aba_prova:
    _aba_prova()

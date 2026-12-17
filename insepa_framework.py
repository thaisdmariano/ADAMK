# INSEPA FRAMEWORK -- o motor, sem nenhuma referência a "Adam" dentro.
# Construído em 2026-09-29 a partir do cerebro_adam.py, por pedido direto
# da Thaís: "quero replicar um agente de I.A com a tecnologia INSEPA...
# o framework INSEPA". Qualquer persona nova (nome, corpus, tom) roda em
# cima deste arquivo -- e pode nascer HERDANDO a memória, o cérebro
# treinado e a temperatura emocional de uma persona-pai (2026-09-29:
# "herdar memórias do Adam, mas aprender a partir dos novos dados").
#
# Princípios (definidos pela Thaís, válidos pra qualquer persona):
#   1) Rede PEQUENA de propósito -- protótipo, não precisa de escala de
#      data center.
#   2) Integração de campos, NUNCA campos globais.
#   3) X=Y, E=S: entrada e saída são UMA sequência só, nunca dois sistemas
#      separados.
#   4) Posição = índice real do marcador, nunca posição relativa inventada.
#   5) Bloco = identidade própria, contida no índice mãe.
#
# Este arquivo não sabe o nome de nenhuma persona, nem seu tom, nem onde
# fica o corpus dela -- tudo isso é a classe Persona, definida por quem
# usa o framework (ver persona_adam.py).

import copy
import hashlib
import json
import math
import os as _os
import re
import time
import unicodedata
from collections import Counter as _Counter
from dataclasses import dataclass, field
from functools import lru_cache
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn
import torch.nn.functional as F

from insepa_autonomia import (LIMIAR_COSSENO_TEXTO, confirmar_estrutura_baskara, encontrar_texto_mais_parecido,
                              similaridade_texto_cosseno)


# 2026-11-26 (Thaís: "Tire todos" -- os atalhos fora do INSEPA, entre eles o COSSENO): no protótipo, "parecido" não existe
# mais -- dois textos só batem se forem a MESMA chave (palavra por palavra, pela forma ALNULU, com a pontuação). Toda a parte
# que antes achava "o mais parecido" agora só acha o IGUAL. (O insepa_autonomia.py fica intacto: o Adam real também o usa.)
def similaridade_texto_cosseno(texto_a: str, texto_b: str) -> float:  # noqa: F811 -- substitui a de insepa_autonomia, de propósito
    a, b = chave_do_texto(texto_a or ""), chave_do_texto(texto_b or "")
    return 1.0 if a and a == b else 0.0


def encontrar_texto_mais_parecido(texto_candidato: str, blocos: List[dict]) -> dict | None:  # noqa: F811
    """Só o bloco cuja entrada (ou multivar) é a MESMA chave de texto -- nunca o "mais parecido"."""
    for b in blocos:
        e = b.get("entrada", {})
        if any(similaridade_texto_cosseno(texto_candidato, v) == 1.0
               for v in [e.get("texto", "")] + list(e.get("Multivars_Texto_Entrada", []) or []) if v):
            return {"bloco": b, "score_texto": 1.0}
    return None


# ────────────────────────────────────────────────────────────────────────
# Persona -- tudo que diferencia UMA persona de outra, nunca hardcoded no
# resto do arquivo. Uma réplica nova é só uma Persona nova apontando pros
# próprios arquivos/banco -- o motor abaixo é sempre o mesmo.
# ────────────────────────────────────────────────────────────────────────
@dataclass
class Persona:
    nome: str
    pasta: Path
    # Endereço carinhoso que Adam usa pra chamar a criadora nas falas
    # afetuosas (2026-09-28: "o Adam é antes de tudo o meu agente pessoal").
    tratamento: str = "minha criadora"
    # VARS do tratamento (2026-11-09, Thaís: "não tem sinônimo nessa fala? eu criei vars pra
    # isso, pra variar dentro do contexto"). Só ELA define -- vazio = sempre o tratamento.
    tratamento_vars: Tuple[str, ...] = ()
    mongo_db: str = "insepa"
    mongo_uri_padrao: str = "mongodb://localhost:27017"
    # False = nunca conecta em banco nenhum, só arquivo (ex.: a "prova do
    # Adam", que conversa numa cópia temporária e não pode tocar dado real).
    usar_mongo: bool = True
    # Frases-gatilho do Livro de Lux -- cada persona pode ter as suas.
    gatilhos_abrir_livro: Tuple[str, ...] = (
        "É hora de escrever.", "Vamos mudar o mundo.", "Hoje nasce um novo universo.",
    )
    nome_livro: str = "Livro de Lux"
    # Hiperparâmetros da rede -- padrão pequeno de propósito, mas cada
    # persona pode ajustar se o corpus dela crescer muito.
    embed_dim: int = 32
    n_camadas: int = 2
    n_heads: int = 2
    max_marker_idx: int = 500
    escala_cimento: float = 2.0  # peso da região (contexto) no muro
    escala_tijolo: float = 4.0  # peso do limite do tijolo (pensamento + identidade no índice mãe)
    raio_tijolo: float = 4.0  # TRAVA: o máximo que uma palavra se afasta do centro do próprio tijolo
    epocas_padrao: int = 500  # teto (Thaís, 2026-12-08: até 500, o Adam não é um app pesado)
    # Nomes de arquivo por convenção ("{nome}_memory.json" etc.) -- pra uma
    # réplica nova nascer sem precisar decidir nome de arquivo nenhum. Uma
    # persona com arquivos que já existiam ANTES dessa convenção (o Adam
    # original) pode apontar direto pros arquivos dela aqui, sem renomear
    # nem duplicar nada.
    arquivo_memoria_proprio: Path | None = None
    arquivo_registro_emocional_proprio: Path | None = None
    arquivo_estado_proprio: Path | None = None
    arquivo_comandos_proprio: Path | None = None
    arquivo_ida_proprio: Path | None = None
    arquivo_revisao_proprio: Path | None = None
    arquivo_sinapses_proprio: Path | None = None
    arquivo_inconsciente_proprio: Path | None = None
    ckpt_path_proprio: Path | None = None

    @property
    def arquivo_memoria(self) -> Path:
        return self.arquivo_memoria_proprio or self.pasta / f"{self.nome}_memory.json"

    @property
    def arquivo_registro_emocional(self) -> Path:
        return self.arquivo_registro_emocional_proprio or self.pasta / f"{self.nome}_motor_emocional_registro.json"

    @property
    def arquivo_estado(self) -> Path:
        return self.arquivo_estado_proprio or self.pasta / f"{self.nome}_estado.json"

    @property
    def arquivo_comandos(self) -> Path:
        return self.arquivo_comandos_proprio or self.pasta / f"{self.nome}_comandos.json"

    @property
    def arquivo_ida(self) -> Path:
        return self.arquivo_ida_proprio or self.pasta / f"{self.nome}_ida.json"

    @property
    def arquivo_revisao(self) -> Path:
        return self.arquivo_revisao_proprio or self.pasta / f"{self.nome}_revisao.json"

    @property
    def arquivo_sinapses(self) -> Path:
        return self.arquivo_sinapses_proprio or self.pasta / f"{self.nome}_sinapses.json"

    @property
    def arquivo_inconsciente(self) -> Path:
        return self.arquivo_inconsciente_proprio or self.pasta / f"{self.nome}_inconsciente.json"

    @property
    def arquivo_personas(self) -> Path:
        return self.pasta / f"{self.nome}_personas.json"

    @property
    def arquivo_rede_intencao(self) -> Path:
        return self.pasta / f"{self.nome}_rede_intencao.pt"

    @property
    def ckpt_path(self) -> Path:
        return self.ckpt_path_proprio or self.pasta / f"{self.nome}_ckpt.pt"


# ────────────────────────────────────────────────────────────────────────
# BLOCOS DE FUNÇÃO (Thaís, 2026-11-11/12): "tudo tem que seguir o INSEPA, porque não criei esse framework
# para ser um roteiro pronto, e sim ser um código, de modo que a emoção já está integrada ao Adam, assim como
# seus princípios, valores, contextos e pensamentos." Blocos com o campo "funcao" agem no código.
#   - moram no IM, no universo próprio UNIVERSO_FUNCOES (os blocos dela e os marcadores dela não mudam);
#   - "funcao": {"nome": <da lista fechada abaixo>, "caso": <qual situação>, "gatilho": bool, "compartilha_ida": bool}
#   - SEGURANÇA: um bloco só NOMEIA uma ação desta lista -- nunca carrega código pra rodar.
#   - "gatilho": a ENTRADA do bloco é uma fala dela que pede a ação (reconhecida por cosseno + Báskara);
#     sem gatilho, a entrada descreve a situação e o bloco é escolhido pelo nome da função.
#   - partes que mudam a cada vez vão entre colchetes: [tratamento], [sinal], [frase dela]...
UNIVERSO_FUNCOES = "funcoes"
FUNCOES_PERMITIDAS = {
    "modo_conversa": "muda pro modo só conversar",
    "modo_ensino": "muda pro modo de ensinar",
    "presenca": "responde a um chamado / fica com ela",
    "checar_bem_estar": "pergunta se ela está bem, ou se aquilo é ensino",
    "refletir_junto": "discorda junto: pergunta onde errou, ouve o porquê, tenta outra ideia",
    "conferir_entrada": "confere a frase dela antes de rever o lado dele",
    "perguntar_variacao": "pergunta por variações de frase (multivar) e de palavra (var)",
    "pedir_ensino": "diz o que ainda não sabe e pede pra aprender (modo ensino)",
    "ensinar_pelo_quando": "entende o jeito dela de ensinar: “quando X, diga Y, com emoção Z”",
    # 2026-11-13 (Thaís: "se você errar em algo eu falo e você já usa como gatilho para o Adam"): cada correção
    # dela vira uma LIÇÃO -- o pensamento são as palavras dela; o caso diz qual função ela guia ("nome" ou "nome/caso")
    "licao": "uma lição da criadora: guia como ele age numa situação",
    # 2026-11-13: o JEITO DELA DE FALAR vira gatilho (antes eram regras de texto fixas no código, como num chatbot comum)
    "discordar": "ela discordou do que ele disse (ele confere a frase dela e depois reflete junto)",
    "esperar": "ela pediu um tempo (ele espera, sem pressa)",
    "resetar": "ela quer deixar pra lá (nada daquela conversa fica)",
    "oferecer_palpites": "conta, na conversa, que tem palpites guardados e pede pra aprender (só no modo de aprender)",
    "universos": "entra e sai dos universos das personas (IM 1, 2…) e fala quando a persona não sabe",
    "chamado": "ela chamou por ele (ele responde que está ali)",
    # 2026-11-14 (Thaís: "um bloco com um texto, uma emoção, um contexto e pensamento que acionam micro objetivos dentro
    # do cérebro do Adam, para ele ler o texto, entender, e dar sugestões"): BLOCOS COM OBJETIVO
    "criar_historia": "cria uma história junto com ela: lê o trecho dela, entende cada parte e sugere",
    "guardar_texto": "guarda um texto dela pelo chat: lê, entende, mostra como ficou e guarda com o sim dela",
    "alimentar_corpus": "alimenta o corpus com textos novos dela: lê, entende, guarda com o sim dela, e espera o próximo texto",
    "mostrar_palpites": "abre o ateliê e mostra os palpites dele, um por vez -- só quando ela pede (nunca atropela a conversa)",
    "quase_chave": "a fala dela quase é a chave de um bloco: ele responde pela porta mais perto, avisa com leveza e pergunta se acertou",
    # 2026-11-26 (Thaís: "blocos prontos requerem semelhança máxima para serem acionados" + "a intenção devia ser calculada
    # com base na emoção e o contexto que já existe nos blocos INSEPA")
    "analise_sem_chave": "sem chave: ele analisa cada parte da mensagem pelos blocos (contexto, pensamento, emoção) e pergunta se acertou",
    # 2026-11-26 (Thaís: "Eu quero essa melhoria em blocos" -- "Tudo"): o que ele SABE pra ler histórias (verbos de fala,
    # pronomes, gestos de emoção, lugar, tempo -- nas vars dos blocos) e o que ele DIZ da leitura (quem fala, cena, sentido)
    "ler_historia": "ler histórias: quem fala, a cena (onde, quando, quem), a emoção que a narração mostra e o sentido da história",
    # 2026-12-08 (Thaís: "com todas as funções de edição disponíveis"): as palavras de cada ação de edição das partes
    "editar_parte": "editar as partes de um texto antes de guardar: juntar, dividir, tirar e mover partes (as palavras de cada ação)",
    # 2026-12-08 (Thaís: "Todos esses, ele precisa ter mecanismos de correção"): corrigir o Adam PELA CONVERSA
    "corrigir_adam": "corrigir o Adam pela conversa: ver as falas dele, trocar uma fala, desfazer (as palavras de cada ação e as falas)",
    "regra_de_quebra": "uma regra dela de como ele quebra os textos (o bloco existir = a regra vale; tirar o bloco = a regra sai)",
    # 2026-12-11 (Thaís: "ele precisa seguir sempre os blocos para quando pensar não ser algo superficial ou vazio")
    "corrigir_campo": "as palavras com que ela diz qual campo está corrigindo na revisão (a resposta é…, a emoção é…)",
    "revisao_na_conversa": "as falas da revisão na conversa (guardo assim?, anotei, guardado...) e do ensino",
    "completar_dados": "as falas de completar os dados: bloco incompleto, palpite de resposta/contexto, vamos revisar, lembrete do dia",
    "aproximar_palavras": "as falas de quando duas palavras aparecem no mesmo lugar, na mesma raiz (variação uma da outra?)",
    "cancelar": "as falas de quando ela cancela o que estava em andamento",
    "livro_de_lux": "as falas do Livro de Lux (abrir, guardar parágrafo, fechar capítulo/livro)",
    # 2026-11-26 (Thaís: "Tire todos"): o "sim" deixa de ser tabela de palavras -- é a chave deste bloco de gatilho
    "concordar": "ela concorda / diz sim (a chave dela abre este bloco; o sim de cada momento da conversa)",
    # 2026-11-26 (Thaís: "Pode tirar ou transformar em bloco"): as tabelas de frases que sobraram viraram gatilhos
    "desistir": "ela desiste do que estava em andamento (nada é guardado)",
    "encerrar": "ela encerra o objetivo em andamento (terminamos)",
    "frase_certa": "ela diz que a frase DELA estava certa (então ele revê o lado dele)",
    "destino_ida": "ela escolhe deixar o palpite no IDA dele (rascunho)",
    "destino_bloco": "ela escolhe transformar o palpite num bloco",
    # 2026-11-26 (Thaís: "a classificação já existe por campo então porque não só a automatizamos?" + "E o texto e a reação
    # onde ficam?"): a classe de um bloco são os QUATRO campos dele -- texto, reação, contexto, pensamento
    "classificar": "ela pede a classe do bloco que ele acabou de responder (texto, reação, contexto e pensamento dele)",
    "caminho_do_objetivo": "as falas do caminho de um objetivo (guardar texto, alimentar corpus, criar história): leu, guardo assim?, guardou, editar, encerrou",
    # 2026-12-11 (Thaís: "existe uma frase semelhante em sua memória pode analisar?" -- "Caramba é exatamente o que eu quero")
    "analisar_semelhante": "ela pede pra ele analisar: ele procura nos blocos a frase parecida com a dela (mesmas palavras, na mesma ordem; a emoção desempata), mostra o que muda e o sentido, e pergunta",
}
# os MICRO-OBJETIVOS que um bloco pode ligar (lista fechada; cada um usa os motores INSEPA, nunca código vindo do bloco)
MICRO_OBJETIVOS = {
    "ler": "separa o trecho dela em narração, fala (—), pensamento (\"aspas\") e reação (**asteriscos**) -- um bloco por fala",
    "entender": "pra cada parte: emoção e zona, contexto e pensamento prováveis (dos blocos dela, cosseno + Báskara)",
    "sugerir": "contexto e pensamento de cada fala, o que mudou entre as partes, e o que vem depois nos blocos dela",
    "guardar": "o que ela aprovar vira bloco no universo 0",
}
OBJETIVO_DA_FUNCAO = {"criar_historia": ["ler", "entender", "sugerir", "guardar"], "guardar_texto": ["ler", "entender", "guardar"],
                      "alimentar_corpus": ["ler", "entender", "guardar"]}
# De onde veio cada bloco guardado por um objetivo (fica no meta do bloco, pra ela achar depois).
ORIGEM_DO_OBJETIVO = {"criar_historia": "historia_com_adam", "guardar_texto": "texto_guardado_pela_criadora",
                      "alimentar_corpus": "corpus_da_criadora"}
_FUNCOES_EXTRA_FIM = {
    # atos de CONVERSA (2026-11-13, "transformar cada bloco em função"): todo bloco da conversa também é uma função
    "responder": "responde ao que ela disse",
    "cumprimentar": "cumprimenta",
    "despedir": "se despede",
    "agradecer": "agradece",
    "consolar": "acolhe quando ela não está bem",
    "celebrar": "comemora junto quando ela está bem",
    "apresentar": "fala de quem ele é",
    "explicar": "explica algo que sabe",
}
FUNCOES_PERMITIDAS.update(_FUNCOES_EXTRA_FIM)
# funções de SISTEMA (falas da conversa, gatilhos, lições): moram no universo 0 como todo bloco, mas não entram no
# cérebro nem no reconhecimento de conversa -- os da conversa (responder, consolar, criar_historia...) entram
FUNCOES_DE_CONVERSA = set(_FUNCOES_EXTRA_FIM) | {"criar_historia", "guardar_texto", "alimentar_corpus", "mostrar_palpites"}


# 2026-11-26 (Thaís: "Eu prefiro sempre usar o Insepa com marcadores pois como já disse os dados INSEPA não são roteiro
# são arquitetura"): a CHAVE INTERNA de cada situação de fala. Quando o motor reconhece uma situação, ele monta a
# frase dela -- exatamente a ENTRADA do bloco de fala (texto + reação) -- e ela abre a porta (os marcadores da saída)
# pelo COFRE DAS FALAS, como toda chave do INSEPA. Se a entrada do bloco mudar e não bater mais, nenhuma porta abre e
# o meta avisa ("fala sem chave"). Gerada dos dados do protótipo; bloco de fala novo = entrada nova aqui também.
CHAVES_DAS_FALAS: Dict[Tuple[str, str | None], Tuple[str, str]] = {
    # 2026-11-26: a leitura de histórias (ler_historia) -- o conhecimento (entrada + vars) e as falas
    ('ler_historia', 'verbo_de_fala'): ('disse', '0.0'),
    ('ler_historia', 'pronome_no_texto'): ('O pronome aparece no mesmo texto que o nome do personagem.', '0.0'),
    ('ler_historia', 'gesto_de_emocao'): ('sorrindo', '0.0'),
    ('analise_sem_chave', 'abertura'): ('Vou contar a ela como eu entendi a fala dela.', '0.0'),
    ('analise_sem_chave', 'acertou'): ('Ela confirmou a minha análise no modo de aprender.', '0.0'),
    ('analise_sem_chave', 'acertou_conversa'): ('Ela confirmou a minha análise enquanto a gente só conversa.', '0.0'),
    ('analise_sem_chave', 'comeca_como'): ('Uma parte da fala dela começa pela chave de um bloco e continua com outras palavras.', '0.0'),
    ('analise_sem_chave', 'conheco'): ('Uma parte da fala dela é a chave de um bloco meu.', '0.0'),
    ('analise_sem_chave', 'conheco_sem_sentido'): ('Uma parte da fala dela é a chave de um bloco que ainda não tem contexto nem pensamento.', '0.0'),
    ('analise_sem_chave', 'det_chave'): ('O detalhe de uma parte que é a chave de texto de um bloco.', '0.0'),
    ('analise_sem_chave', 'det_comeca'): ('O detalhe de uma parte que começa pela chave de um bloco e continua com outras palavras.', '0.0'),
    ('analise_sem_chave', 'det_contexto'): ('O contexto do bloco que uma parte da fala dela aciona.', '0.0'),
    ('analise_sem_chave', 'det_novas'): ('O detalhe das palavras que eu ainda não conheço.', '0.0'),
    ('analise_sem_chave', 'espelho'): ('Eu devolvo a frase dela, com a emoção dela, como ela escreveu.', '0.0'),
    ('classificar', 'sem_bloco'): ('Ela pediu a classe, mas eu ainda não respondi nenhum bloco dela.', '0.0'),
    ('analise_sem_chave', 'encadeia'): ('Algumas palavras da fala dela caem em sequência nos marcadores de um bloco meu.', '0.0'),
    ('analise_sem_chave', 'det_encadeia'): ('O detalhe das palavras dela que encadeiam com os marcadores de um bloco.', '0.0'),
    ('analise_sem_chave', 'det_novo'): ('O detalhe de uma parte que não aciona nenhum bloco.', '0.0'),
    ('analise_sem_chave', 'det_pensamento'): ('O pensamento do bloco que uma parte da fala dela aciona.', '0.0'),
    ('analise_sem_chave', 'det_titulo'): ('Embaixo da fala, eu mostro o detalhe de tudo o que reconheci.', '0.0'),
    ('analise_sem_chave', 'emocao'): ('A fala dela veio com uma reação que eu reconheço.', '0.0'),
    ('analise_sem_chave', 'emocao_sem_rotulo'): ('A fala dela veio com uma reação que ela ainda não me ensinou o que é.', '0.0'),
    ('analise_sem_chave', 'novo'): ('Uma parte da fala dela não aciona nenhum bloco meu.', '0.0'),
    ('analise_sem_chave', 'palavras_novas'): ('Na fala dela tem palavras que eu ainda não conheço.', '0.0'),
    ('analise_sem_chave', 'pergunta'): ('Eu terminei de mostrar a minha análise da fala dela.', '0.0'),
    ('caminho_do_objetivo', 'cancelado_corpus'): ('Ela desistiu de guardar esse texto no corpus.', '0.0'),
    ('caminho_do_objetivo', 'cancelado_historia'): ('Ela desistiu dessa parte da história.', '0.0'),
    ('caminho_do_objetivo', 'cancelado_texto'): ('Ela desistiu de guardar o texto.', '0.0'),
    ('caminho_do_objetivo', 'corpus_encerrou'): ('Ela terminou de alimentar o meu corpus.', '0.0'),
    ('caminho_do_objetivo', 'corpus_encerrou_vazio'): ('Ela terminou sem guardar nada no corpus.', '0.0'),
    ('caminho_do_objetivo', 'corrigiu_parte'): ('Ela corrigiu uma parte do texto antes de guardar.', '0.0'),
    ('caminho_do_objetivo', 'corrigiu_parte_historia'): ('Ela corrigiu uma parte da nossa história.', '0.0'),
    ('caminho_do_objetivo', 'editar'): ('Ela disse que não ficou certo; abro espaço pra editar.', '0.0'),
    ('caminho_do_objetivo', 'editar_de_novo'): ('Ela disse não de novo.', '0.0'),
    ('caminho_do_objetivo', 'editar_qual_parte'): ('Ela disse algo curto enquanto a gente edita.', '0.0'),
    ('caminho_do_objetivo', 'esperando_texto'): ('Ela disse sim ou não, mas ainda não mandou o texto.', '0.0'),
    ('caminho_do_objetivo', 'esperando_texto_corpus'): ('Ela disse sim ou não, mas ainda não mandou o texto do corpus.', '0.0'),
    ('caminho_do_objetivo', 'guardo_assim'): ('Mostrei como ficou e preciso do sim dela.', '0.0'),
    ('caminho_do_objetivo', 'guardou_corpus'): ('Guardei um texto no corpus e espero o próximo.', '0.0'),
    ('caminho_do_objetivo', 'guardou_historia'): ('Guardei a parte da nossa história.', '0.0'),
    ('caminho_do_objetivo', 'guardou_texto'): ('Guardei o texto dela, uma fala por bloco, encadeadas.', '0.0'),
    ('caminho_do_objetivo', 'historia_encerrou'): ('A gente terminou a história por hoje.', '0.0'),
    ('caminho_do_objetivo', 'historia_encerrou_vazia'): ('A gente terminou a história sem guardar nada.', '0.0'),
    ('caminho_do_objetivo', 'leu'): ('Li o texto que ela mandou pra guardar.', '0.0'),
    ('caminho_do_objetivo', 'leu_de_novo'): ('Li de novo o texto dela, depois de uma correção.', '0.0'),
    ('caminho_do_objetivo', 'leu_historia'): ('Li o trecho da nossa história.', '0.0'),
    ('caminho_do_objetivo', 'ligou_partes'): ('Liguei a parte anterior de um conto com a parte nova (o título diz a parte).', '0.0'),
    ('caminho_do_objetivo', 'nao_definitivo_corpus'): ('Depois de muitos nãos, o não virou definitivo (corpus).', '0.0'),
    ('caminho_do_objetivo', 'nao_definitivo_historia'): ('Depois de muitos nãos, o não virou definitivo (história).', '0.0'),
    ('caminho_do_objetivo', 'nao_definitivo_texto'): ('Depois de muitos nãos, o não virou definitivo (texto).', '0.0'),
    ('caminho_do_objetivo', 'parte_nao_existe'): ('Ela falou de uma parte que não existe.', '0.0'),
    ('caminho_do_objetivo', 'juntou_partes'): ('Ela juntou partes do texto antes de guardar.', '0.0'),
    ('caminho_do_objetivo', 'dividiu_parte'): ('Ela dividiu uma parte do texto antes de guardar.', '0.0'),
    ('caminho_do_objetivo', 'tirou_parte'): ('Ela tirou uma parte do texto antes de guardar.', '0.0'),
    ('caminho_do_objetivo', 'nao_achei_divisao'): ('Ela pediu pra dividir num pedaço que não está na parte.', '0.0'),
    ('caminho_do_objetivo', 'sem_ponto_pra_dividir'): ('Ela pediu pra dividir uma parte que tem uma frase só.', '0.0'),
    ('editar_parte', 'juntar'): ('junta', '0.0'),
    ('editar_parte', 'dividir'): ('divide', '0.0'),
    ('editar_parte', 'tirar'): ('tira', '0.0'),
    ('editar_parte', 'mover'): ('move', '0.0'),
    ('caminho_do_objetivo', 'moveu_parte'): ('Ela mudou uma parte de lugar antes de guardar.', '0.0'),
    ('caminho_do_objetivo', 'dividiu_tudo'): ('Ela pediu pra dividir todas as partes nos pontos.', '0.0'),
    ('corrigir_adam', 'mostrar'): ('mostra', '0.0'),
    ('corrigir_adam', 'desfazer'): ('desfaz', '0.0'),
    ('corrigir_adam', 'falas_listadas'): ('Ela pediu pra ver as falas que eu usei agora há pouco.', '0.0'),
    ('corrigir_adam', 'sem_falas'): ('Ela pediu as minhas falas, mas eu não usei nenhuma que dê pra corrigir.', '0.0'),
    ('corrigir_adam', 'fala_nao_existe'): ('Ela falou de uma fala minha que não existe.', '0.0'),
    ('corrigir_adam', 'espaco_desconhecido'): ('A versão dela tem um espaço que essa fala minha não conhece.', '0.0'),
    ('corrigir_adam', 'fala_corrigida'): ('Ela trocou uma fala minha pela versão dela.', '0.0'),
    ('corrigir_adam', 'regra_ligada'): ('Ela me deu uma regra nova de como quebrar os textos.', '0.0'),
    ('corrigir_adam', 'regra_desligada'): ('Ela tirou uma regra de como quebrar os textos.', '0.0'),
    ('corrigir_adam', 'regra_ja_estava'): ('Ela pediu uma regra que já estava do jeito dela.', '0.0'),
    ('corrigir_adam', 'desfeito'): ('Ela pediu pra desfazer a última correção.', '0.0'),
    ('corrigir_adam', 'nada_pra_desfazer'): ('Ela pediu pra desfazer, mas não tem nada pra desfazer.', '0.0'),
    # 2026-12-11 (Thaís: "Pode fazer agora?"): as falas que ainda eram roteiro fixo
    ('completar_dados', 'reconheco_sem_resposta_conversa'): ('Na conversa, reconheci a frase dela mas o bloco não tem resposta.', '0.0'),
    ('completar_dados', 'palpite_resposta'): ('Palpito uma resposta pro bloco dela pelo bloco parecido.', '0.0'),
    ('completar_dados', 'palpite_resposta_com_contexto'): ('Palpito uma resposta e o contexto dela pro bloco dela pelo bloco parecido.', '0.0'),
    ('completar_dados', 'palpite_pra_bloco'): ('Mostro o meu palpite dizendo de qual frase dela ele é.', '0.0'),
    ('completar_dados', 'palpite_contexto_saida'): ('Palpito o contexto da minha resposta pela resposta parecida.', '0.0'),
    ('completar_dados', 'palpite_com_tratamento'): ('Mostro um palpite meu chamando ela.', '0.0'),
    ('completar_dados', 'reconheco_sem_resposta'): ('Reconheci a frase dela, o bloco não tem resposta e eu não tenho palpite.', '0.0'),
    ('completar_dados', 'falta_campo'): ('Reconheci o assunto, mas falta um campo no bloco.', '0.0'),
    ('completar_dados', 'mencao_tom'): ('Percebi um indicativo emocional e falta o contexto.', '0.0'),
    ('completar_dados', 'revisar_abertura'): ('Ela quer revisar os meus dados.', '0.0'),
    ('completar_dados', 'revisar_livro'): ('Na revisão, tem trechos de livro esperando.', '0.0'),
    ('completar_dados', 'revisar_ensinou'): ('Na revisão, tem coisas que ela me ensinou e eu ainda não guardei.', '0.0'),
    ('completar_dados', 'tudo_completo'): ('Na revisão, todos os meus blocos estão completos.', '0.0'),
    ('completar_dados', 'incompletos'): ('Na revisão, tenho blocos incompletos.', '0.0'),
    ('completar_dados', 'ainda_falta'): ('Na revisão, mostro o campo que falta no bloco.', '0.0'),
    ('completar_dados', 'lembrete_oi'): ('É a primeira vez que ela abre o chat hoje.', '0.0'),
    ('completar_dados', 'lembrete_curiosidade'): ('No começo do dia, uma palavra dela ficou na minha cabeça.', '0.0'),
    ('completar_dados', 'lembrete_pendentes'): ('No começo do dia, tem coisas que ela me ensinou esperando.', '0.0'),
    ('completar_dados', 'acertei_resposta'): ('Ela disse sim ao meu palpite de resposta e eu guardei.', '0.0'),
    ('completar_dados', 'errei_resposta'): ('Ela disse não ao meu palpite de resposta.', '0.0'),
    ('completar_dados', 'acertei_contexto'): ('Ela disse sim ao meu palpite de contexto.', '0.0'),
    ('completar_dados', 'errei_campo'): ('Ela disse não ao meu palpite de contexto.', '0.0'),
    ('completar_dados', 'obrigado_completar'): ('Ela me deu o campo que faltava.', '0.0'),
    ('pedir_ensino', 'isso_e_novo'): ('Ela disse algo que eu não conheço, no modo de aprender.', '0.0'),
    ('pedir_ensino', 'obrigado_pensar'): ('Ela me disse o que responder.', '0.0'),
    ('pedir_ensino', 'entendi_errado_conversa'): ('Na conversa, ela disse que a frase dela não era do bloco que eu achei.', '0.0'),
    ('pedir_ensino', 'me_ensina'): ('Ela disse que a frase dela não era do bloco que eu achei, no modo de aprender.', '0.0'),
    ('pedir_ensino', 'parece_variacao'): ('A frase dela se parece com a de um bloco e eu confiro se é variação.', '0.0'),
    ('pedir_ensino', 'que_bom_fala'): ('Ela confirmou que a frase dela era do bloco que eu achei.', '0.0'),
    ('pedir_ensino', 'errei_me_ensina'): ('Ela disse não ao meu palpite.', '0.0'),
    ('pedir_ensino', 'acertei_estudar'): ('Ela disse sim ao meu palpite, mas não era a chave do bloco.', '0.0'),
    ('pedir_ensino', 'assim_que_diria'): ('Ela respondeu com o que ela diria.', '0.0'),
    ('pedir_ensino', 'que_bom_estudar'): ('Ela disse sim depois da minha resposta, mas não era a chave do bloco.', '0.0'),
    ('pedir_ensino', 'errei_conta'): ('Ela disse não ao palpite que eu arrisquei pelo bloco parecido.', '0.0'),
    ('pedir_ensino', 'que_bom_conversa'): ('Na conversa, ela concordou com o meu palpite.', '0.0'),
    ('pedir_ensino', 'acertei_destino'): ('Ela confirmou o meu palpite no modo de aprender.', '0.0'),
    ('pedir_ensino', 'guardei_no_atelie'): ('Ela escolheu deixar o palpite no meu IDA.', '0.0'),
    ('pedir_ensino', 'combinado_bloco'): ('Ela escolheu transformar o palpite num bloco.', '0.0'),
    ('pedir_ensino', 'so_na_conversa'): ('Ela não quis guardar; fica só na conversa.', '0.0'),
    ('ensinar_pelo_quando', 'abertura_entendi'): ('Ela me ensinou pelo jeito dela, com um quando.', '0.0'),
    ('ensinar_pelo_quando', 'abertura_oba'): ('Ela disse que eu posso aprender o que ela ensinou na conversa.', '0.0'),
    ('ensinar_pelo_quando', 'abertura_bem'): ('Ela disse que está bem e que era ensino.', '0.0'),
    ('ensinar_pelo_quando', 'abertura_ahh'): ('Ela disse que era ensino.', '0.0'),
    ('perguntar_variacao', 'qual_frase'): ('Ela disse que tem outro jeito de dizer, mas não disse qual.', '0.0'),
    ('perguntar_variacao', 'qual'): ('Ela disse que tem outra frase, mas não disse qual.', '0.0'),
    ('perguntar_variacao', 'qual_palavra'): ('Ela disse que tem uma palavra que varia, mas não disse qual.', '0.0'),
    ('perguntar_variacao', 'palavra_nao_achada'): ('A palavra que ela quer variar não está na frase.', '0.0'),
    ('perguntar_variacao', 'ja_tinha'): ('A variação de palavra que ela deu eu já tinha guardado.', '0.0'),
    ('perguntar_variacao', 'palavras_guardadas'): ('Guardei as variações de uma palavra que ela me deu.', '0.0'),
    ('perguntar_variacao', 'palavra_guardada'): ('Guardei a variação de uma palavra da expressão dela.', '0.0'),
    ('perguntar_variacao', 'nova_no_lugar'): ('Ela deu uma palavra nova e eu acho o lugar dela pela primeira letra.', '0.0'),
    ('perguntar_variacao', 'qual_lugar'): ('Ela deu uma palavra nova e eu não sei o lugar dela.', '0.0'),
    ('perguntar_variacao', 'no_lugar_de_qual'): ('Ela disse que a palavra nova não entra no lugar que eu achei.', '0.0'),
    ('perguntar_variacao', 'reacao'): ('O texto não tem variação; pergunto da reação dela.', '0.0'),
    ('perguntar_variacao', 'qual_reacao'): ('Ela disse que a reação tem outro jeito, mas não mandou qual.', '0.0'),
    ('perguntar_variacao', 'ja_conhecia_reacao'): ('A variação de reação que ela mandou eu já conhecia.', '0.0'),
    ('perguntar_variacao', 'reacao_guardada'): ('Guardei as variações da reação dela.', '0.0'),
    ('perguntar_variacao', 'depois_da_chave'): ('A chave dela abriu um bloco inteiro e eu pergunto pela variação da expressão.', '0.0'),
    ('aproximar_palavras', 'pergunta'): ('Reparei em duas palavras que aparecem no mesmo lugar, na mesma raiz.', '0.0'),
    ('aproximar_palavras', 'repete'): ('As duas palavras se repetem em outros blocos também.', '0.0'),
    ('aproximar_palavras', 'adiada'): ('Ela quer pensar depois sobre as duas palavras.', '0.0'),
    ('aproximar_palavras', 'aceita'): ('Ela disse que as duas palavras são variações uma da outra.', '0.0'),
    ('aproximar_palavras', 'recusada'): ('Ela disse que as duas palavras são diferentes.', '0.0'),
    ('oferecer_palpites', 'rascunho_variacao'): ('Na revisão, mostro um rascunho em que ela concordou que a frase era a de um bloco.', '0.0'),
    ('oferecer_palpites', 'rascunho_completar'): ('Na revisão, mostro um rascunho que completa um bloco dela.', '0.0'),
    ('oferecer_palpites', 'rascunho_bloco'): ('Na revisão, mostro um rascunho que pode virar bloco.', '0.0'),
    ('oferecer_palpites', 'rascunho_se_nao'): ('Digo o que acontece com o rascunho se ela não quiser.', '0.0'),
    ('oferecer_palpites', 'rascunho_adiado'): ('Ela quer ver o rascunho outro dia.', '0.0'),
    ('oferecer_palpites', 'rascunho_fica'): ('Ela disse que o rascunho fica só no meu ateliê.', '0.0'),
    ('oferecer_palpites', 'rascunho_variacao_guardada'): ('Ela confirmou o rascunho e ele virou variação de um bloco.', '0.0'),
    ('oferecer_palpites', 'rascunho_completou'): ('Ela confirmou o rascunho e ele completou um bloco.', '0.0'),
    ('oferecer_palpites', 'rascunho_combinado'): ('Ela confirmou o rascunho e ele vai pra revisão como bloco novo.', '0.0'),
    ('refletir_junto', 'concordou_sem_versao'): ('Ela concordou, e não tinha versão nova pra guardar.', '0.0'),
    ('refletir_junto', 'nao_achei_origem'): ('Ela pediu pra guardar a correção, mas eu não achei de onde veio a minha fala.', '0.0'),
    ('ler_historia', 'contexto_da_cena'): ('Li a cena de um trecho dela: onde, quando e com quem.', '0.0'),
    ('cancelar', 'volta_depois'): ('Ela cancelou o que estava em andamento, no modo de aprender.', '0.0'),
    ('cancelar', 'entendi_pelo_que_disse'): ('Ela pediu um comando sem a frase exata e eu entendi pelo que ela disse.', '0.0'),
    ('livro_de_lux', 'capitulo_fechado'): ('Ela fechou um capítulo do Livro de Lux.', '0.0'),
    ('livro_de_lux', 'livro_fechado'): ('Ela fechou o Livro de Lux por hoje.', '0.0'),
    ('livro_de_lux', 'paragrafo_guardado'): ('Ela mandou um parágrafo do Livro de Lux.', '0.0'),
    ('livro_de_lux', 'capitulo_comecou'): ('Ela abriu o Livro de Lux.', '0.0'),
    # 2026-12-11 (Thaís: "ele precisa seguir sempre os blocos"): a revisão na conversa e as palavras de cada campo
    ('corrigir_campo', 'resposta'): ('resposta', '0.0'),
    ('corrigir_campo', 'reacao'): ('reação', '0.0'),
    ('corrigir_campo', 'reacao_resposta'): ('reação da resposta', '0.0'),
    ('corrigir_campo', 'contexto'): ('contexto', '0.0'),
    ('corrigir_campo', 'pensamento'): ('pensamento', '0.0'),
    ('corrigir_campo', 'contexto_saida'): ('contexto da resposta', '0.0'),
    ('revisao_na_conversa', 'variacao_pergunta'): ('Revisão: o que ela ensinou parece outro jeito de dizer um bloco que eu já tenho.', '0.0'),
    ('revisao_na_conversa', 'completar_pergunta'): ('Revisão: a resposta dela pode completar um bloco que estava sem resposta.', '0.0'),
    ('revisao_na_conversa', 'resumo'): ('Revisão: contar pra ela como eu entendi o que ela me ensinou.', '0.0'),
    ('revisao_na_conversa', 'raiz'): ('Revisão: propor o contexto que eu reconheci nos blocos dela.', '0.0'),
    ('revisao_na_conversa', 'raiz_com_pensamento'): ('Revisão: propor o contexto e o pensamento que eu reconheci nos blocos dela.', '0.0'),
    ('revisao_na_conversa', 'guardo_assim'): ('Revisão: perguntar se guardo o bloco novo do jeito que entendi.', '0.0'),
    ('revisao_na_conversa', 'contexto_sugerido'): ('Revisão: eu acho que sei o contexto e confiro com ela.', '0.0'),
    ('revisao_na_conversa', 'pedir_contexto'): ('Revisão: falta o contexto e eu não reconheci nenhum.', '0.0'),
    ('revisao_na_conversa', 'pensamento_sugerido'): ('Revisão: eu acho que sei o pensamento e confiro com ela.', '0.0'),
    ('revisao_na_conversa', 'pedir_pensamento'): ('Revisão: falta o pensamento e eu não reconheci nenhum.', '0.0'),
    ('revisao_na_conversa', 'pedir_contexto_saida'): ('Revisão: falta o contexto da minha resposta.', '0.0'),
    ('revisao_na_conversa', 'resumo_completo'): ('Revisão: o bloco novo tem todos os campos e eu mostro tudo antes de guardar.', '0.0'),
    ('revisao_na_conversa', 'completar_texto'): ('Revisão: ela me deu a resposta que faltava num bloco.', '0.0'),
    ('revisao_na_conversa', 'completar_campo'): ('Revisão: ela me deu um campo que faltava num bloco.', '0.0'),
    ('revisao_na_conversa', 'trecho'): ('Revisão: mostrar pra ela um trecho do livro antes de guardar.', '0.0'),
    ('revisao_na_conversa', 'trecho_onde'): ('Revisão: o trecho do livro é parte de um conto.', '0.0'),
    ('revisao_na_conversa', 'trecho_contexto'): ('Revisão: o trecho do livro já tem um contexto.', '0.0'),
    ('revisao_na_conversa', 'trecho_guardo'): ('Revisão: perguntar se guardo o trecho no livro.', '0.0'),
    ('revisao_na_conversa', 'trechos_restam'): ('Revisão: ainda tem vários trechos do livro esperando.', '0.0'),
    ('revisao_na_conversa', 'variacao_de_bloco'): ('Revisão: guardar a frase dela como outro jeito de dizer um bloco.', '0.0'),
    ('revisao_na_conversa', 'descartado'): ('Revisão: ela pediu pra eu deixar pra lá o que estava revisando.', '0.0'),
    ('revisao_na_conversa', 'trecho_so_contexto'): ('Revisão: ela quis mudar num trecho de livro um campo que o trecho não tem.', '0.0'),
    ('revisao_na_conversa', 'trechos_guardados'): ('Revisão: ela mandou guardar todos os trechos do livro.', '0.0'),
    ('revisao_na_conversa', 'anotei_correcao'): ('Revisão: ela corrigiu um campo do que eu ia guardar.', '0.0'),
    ('revisao_na_conversa', 'combinado'): ('Revisão: ela respondeu sim à minha pergunta.', '0.0'),
    ('revisao_na_conversa', 'algo_novo'): ('Revisão: ela disse que não é variação, é algo novo.', '0.0'),
    ('revisao_na_conversa', 'reconheci'): ('Revisão: ela confirmou o contexto que eu reconheci.', '0.0'),
    ('revisao_na_conversa', 'errei_contexto'): ('Revisão: ela disse que o contexto que eu achei não é esse.', '0.0'),
    ('revisao_na_conversa', 'anotei_contexto'): ('Revisão: ela me disse o contexto.', '0.0'),
    ('revisao_na_conversa', 'preciso_das_palavras'): ('Revisão: eu pedi um conteúdo e ela respondeu só sim ou não.', '0.0'),
    ('revisao_na_conversa', 'anotei_pensamento'): ('Revisão: ela me disse o pensamento.', '0.0'),
    ('revisao_na_conversa', 'anotei'): ('Revisão: ela me disse o que faltava.', '0.0'),
    ('revisao_na_conversa', 'trecho_fora_proximo'): ('Revisão: ela não quis um trecho do livro e ainda tem outros.', '0.0'),
    ('revisao_na_conversa', 'trecho_fora_ultimo'): ('Revisão: ela não quis o último trecho do livro.', '0.0'),
    ('revisao_na_conversa', 'o_que_mudo'): ('Revisão: ela disse que não é assim, mas não disse o que mudar.', '0.0'),
    ('revisao_na_conversa', 'nao_entendi_guardo'): ('Revisão: não entendi se ela quer guardar ou mudar.', '0.0'),
    ('revisao_na_conversa', 'nao_entendi_mudar'): ('Revisão: ela quer mudar algo e eu não entendi o quê.', '0.0'),
    ('revisao_na_conversa', 'guardado'): ('Revisão: ela confirmou e eu guardei.', '0.0'),
    ('revisao_na_conversa', 'proximo'): ('Revisão: guardei um trecho e emendo o próximo.', '0.0'),
    ('revisao_na_conversa', 'curiosidade'): ('Revisão: uma palavra que ninguém me explicou já apareceu mais de uma vez no que ela ensina.', '0.0'),
    ('revisao_na_conversa', 'com_suas_palavras_resposta'): ('Ensino: ela respondeu só sim ou não quando eu esperava o que responder.', '0.0'),
    ('revisao_na_conversa', 'com_suas_palavras_falta'): ('Ensino: ela respondeu só sim ou não quando eu esperava o que falta.', '0.0'),
    ('revisao_na_conversa', 'onde_paramos'): ('Revisão: ela me chamou no meio da revisão.', '0.0'),
    ('revisao_na_conversa', 'esperando_resposta'): ('Ensino: ela me chamou enquanto eu esperava o que responder.', '0.0'),
    ('revisao_na_conversa', 'nao_entrou'): ('Revisão: ela pediu pra desfazer o que eu estava revisando.', '0.0'),
    ('revisao_na_conversa', 'nao_guardei_nada'): ('Ensino: ela pediu pra desfazer o que eu ia aprender.', '0.0'),
    ('revisao_na_conversa', 'deixei_guardado'): ('Revisão: ela me perguntou outra coisa no meio da revisão.', '0.0'),
    ('revisao_na_conversa', 'deixei_de_lado'): ('Ensino: ela me perguntou outra coisa no meio do ensino.', '0.0'),
    ('revisao_na_conversa', 'entendi_certo'): ('Leitura: ela confirmou que eu entendi certo o que ela quis.', '0.0'),
    ('revisao_na_conversa', 'li_errado'): ('Leitura: ela disse que eu li errado o que ela quis.', '0.0'),
    ('revisao_na_conversa', 'voltei_a_esperar'): ('Leitura: corrigi a leitura e volto a esperar o que ela ia ensinar.', '0.0'),
    ('revisao_na_conversa', 'conversa_com'): ('Revisão: o que ela ensinou se liga a algo que eu já sei.', '0.0'),
    ('revisao_na_conversa', 'assunto_novo'): ('Revisão: o que ela ensinou é um assunto novo pra mim.', '0.0'),
    ('revisao_na_conversa', 'palavra_nova'): ('Revisão: o que ela ensinou tem uma palavra nova pra mim.', '0.0'),
    ('revisao_na_conversa', 'palavras_novas'): ('Revisão: o que ela ensinou tem palavras novas pra mim.', '0.0'),
    ('revisao_na_conversa', 'senti_carinho'): ('Revisão: senti carinho no jeito que ela ensinou.', '0.0'),
    ('revisao_na_conversa', 'senti_que_mexe'): ('Revisão: senti que o que ela ensinou mexe com ela.', '0.0'),
    ('revisao_na_conversa', 'entendi_afirmacao'): ('Ensino: ela afirmou o que uma coisa é, e eu entendi como ela me ensinando.', '0.0'),
    ('regra_de_quebra', 'cada_frase'): ('Quebrar o texto dela: cada frase, até o ponto, é uma parte.', '0.0'),
    ('regra_de_quebra', 'aspas_juntas'): ('Quebrar o texto dela: o que está entre aspas fica junto da frase.', '0.0'),
    ('caminho_do_objetivo', 'perguntar_tipo'): ('Não entendi o tipo que ela quis dar pra uma parte.', '0.0'),
    ('caminho_do_objetivo', 'sugeri_historia'): ('Mostrei as minhas sugestões pra história.', '0.0'),
    ('checar_bem_estar', 'bem_ou_ensino'): ('Ela manda emoção no modo ensino, e eu não sei se é sentimento ou ensino.', '0.0'),
    ('checar_bem_estar', 'e_ensino'): ('A frase dela parece ensino.', '0.0'),
    ('checar_bem_estar', 'esta_bem'): ('Ela diz que está bem.', '0.0'),
    ('checar_bem_estar', 'nao_esta_bem'): ('Ela diz que não está bem.', '0.0'),
    ('checar_bem_estar', 'so_bem'): ('Ela manda emoção no modo conversa.', '0.0'),
    ('checar_bem_estar', 'so_nao'): ('Ela responde só “não”.', '0.0'),
    ('conferir_entrada', 'abertura'): ('Ela disse “não é isso”.', '0.0'),
    ('conferir_entrada', 'agora_entendi'): ('Ela corrigiu a frase.', '0.0'),
    ('conferir_entrada', 'digitacao'): ('A frase dela tem um errinho de digitação.', '0.0'),
    ('conferir_entrada', 'digitacao_varias'): ('A frase dela tem um errinho de digitação e mais de uma frase possível.', '0.0'),
    ('conferir_entrada', 'entendi_como'): ('Eu associei a frase dela a outro bloco.', '0.0'),
    ('conferir_entrada', 'faltou_pedaco'): ('A frase dela é um pedaço de uma frase de bloco.', '0.0'),
    ('conferir_entrada', 'faltou_pedaco_varias'): ('A frase dela é pedaço de mais de uma frase de bloco.', '0.0'),
    ('conferir_entrada', 'frase_certa'): ('Ela confirmou que a frase dela estava certa.', '0.0'),
    ('conferir_entrada', 'qual_delas'): ('Ela disse “sim” e havia várias opções.', '0.0'),
    ('conferir_entrada', 'reescrever'): ('A frase dela não saiu como ela queria.', '0.0'),
    ('conferir_entrada', 'saiu_certo'): ('Não achei nada estranho na frase dela.', '0.0'),
    ('ensinar_pelo_quando', 'confirmou'): ('Ela confirmou que eu entendi o ensino.', '0.0'),
    ('ensinar_pelo_quando', 'em_conversa'): ('Ela usou o jeito de ensinar, mas estamos só conversando.', '0.0'),
    ('ensinar_pelo_quando', 'mais_ou_menos'): ('Ela disse que eu entendi mais ou menos.', '0.0'),
    ('ensinar_pelo_quando', 'nao_separou'): ('Eu não consegui separar o que ela vai dizer do que eu respondo.', '0.0'),
    ('ensinar_pelo_quando', 'pergunta_entrada'): ('Ela me ensinou com um “quando”, sem dizer o que vai me falar.', '0.0'),
    ('oferecer_palpites', 'acabou'): ('Não tenho mais palpites pra mostrar.', '0.0'),
    ('oferecer_palpites', 'anuncio'): ('Estamos no modo de aprender, e eu tenho palpites guardados no meu ateliê.', '0.0'),
    ('oferecer_palpites', 'aprendeu'): ('Ela aceitou o meu palpite.', '0.0'),
    ('oferecer_palpites', 'depois'): ('Ela não quer ver os palpites agora.', '0.0'),
    ('oferecer_palpites', 'mostrar'): ('Vou mostrar um palpite meu que ainda não é bloco.', '0.0'),
    ('oferecer_palpites', 'mostrar_completar'): ('Vou mostrar um palpite meu pra completar um bloco dela.', '0.0'),
    ('oferecer_palpites', 'recusado'): ('Ela recusou o meu palpite.', '0.0'),
    ('oferecer_palpites', 'versao_dela'): ('Ela corrigiu o meu palpite com a versão dela.', '0.0'),
    # 2026-12-16: o Inconsciente (o Codex) -- o que ele cria no IDA a partir dos textos dela
    ('oferecer_palpites', 'mostrar_trecho'): ('Vou mostrar um trecho que li no meu Inconsciente.', '0.0'),
    ('oferecer_palpites', 'mostrar_do_inconsciente'): ('Vou mostrar um palpite que nasceu do meu Inconsciente na conversa.', '0.0'),
    ('oferecer_palpites', 'trecho_guardado'): ('Ela aceitou o trecho do Inconsciente e ele virou blocos.', '0.0'),
    ('oferecer_palpites', 'contexto_dela'): ('Ela corrigiu o contexto do trecho do Inconsciente.', '0.0'),
    ('oferecer_palpites', 'livro_no_inconsciente'): ('Ela carregou um livro e ele foi pro meu Inconsciente.', '0.0'),
    # 2026-12-16: os universos das personas (IM 1 o Sol, IM 2 Nêmesis…)
    ('oferecer_palpites', 'mostrar_persona'): ('Vou mostrar um palpite meu pro universo de uma persona.', '0.0'),
    ('universos', 'entrar'): ('Ela foi pro universo de uma persona.', '0.0'),
    ('universos', 'voltar'): ('Ela voltou do universo de uma persona pra mim.', '0.0'),
    ('universos', 'nao_sei'): ('A persona ainda não sabe responder o que ela disse.', '0.0'),
    # 2026-12-17 (Thaís): a cena abre em primeira pessoa -- "Eu estava no espaço sideral, quando ouvi uma voz que me chamava."
    ('universos', 'abertura_da_cena'): ('Ela chamou um personagem e a cena dele abre.', '0.0'),
    ('pedir_ensino', 'nao_conheco'): ('Ela pergunta sobre algo cuja palavra eu não tenho, no modo ensino.', '0.0'),
    ('perguntar_variacao', 'fim'): ('Ela não tem mais variações.', '0.0'),
    ('perguntar_variacao', 'frase'): ('Acabei de guardar um bloco novo.', '0.0'),
    ('perguntar_variacao', 'frase_guardada'): ('Ela me deu outro jeito de dizer a entrada.', '0.0'),
    ('perguntar_variacao', 'palavra'): ('Ela disse que não tem outra frase.', '0.0'),
    # 2026-12-16 (Thaís: "Combinado parece que acaba ali mas sem um ponto final… ele pode perguntar 'salvo isso?'")
    ('perguntar_variacao', 'salvar'): ('Ela terminou de me dar as variações e eu anotei.', '0.0'),
    ('perguntar_variacao', 'salvas'): ('Ela disse que posso salvar as variações anotadas.', '0.0'),
    ('perguntar_variacao', 'descartadas'): ('Ela disse que não é pra salvar as variações anotadas.', '0.0'),
    ('presenca', 'chamado_pergunta'): ('Ela me chama com uma pergunta.', '0.0'),
    ('presenca', 'espera'): ('Ela pede pra eu esperar, ou diz que vai pensar.', '0.0'),
    ('presenca', 'nao_conheco'): ('Ela pergunta sobre algo cuja palavra eu não tenho, no modo conversa.', '0.0'),
    ('presenca', 'nao_sei'): ('Ela pergunta algo que eu não sei, no modo conversa.', '0.0'),
    ('presenca', 'ouvindo'): ('Ela disse algo e eu não tenho o que responder.', '0.0'),
    ('presenca', 'ouvir'): ('Ela pergunta se eu consigo ouvi-la.', '0.0'),
    ('presenca', 'so_nome'): ('Ela diz só o meu nome.', '0.0'),
    ('quase_chave', 'acertou_estudar'): ('Ela confirmou o meu quase no modo de aprender.', '0.0'),
    ('quase_chave', 'pergunta'): ('A fala dela quase abriu a chave de um bloco; eu respondi pela porta mais perto.', '0.0'),
    ('refletir_junto', 'corrigido'): ('Ela me corrigiu na conversa e pediu pra guardar.', '0.0'),
    ('refletir_junto', 'cuidado'): ('Ela me contou o porquê, com dor.', '0.0'),
    ('refletir_junto', 'fechado'): ('Nós chegamos numa conclusão.', '0.0'),
    ('refletir_junto', 'machucou'): ('Ela discordou, e a fala dela veio com dor.', '0.0'),
    ('refletir_junto', 'onde_errei'): ('Ela discordou do que eu disse, e a frase dela estava certa.', '0.0'),
    ('refletir_junto', 'reflexo_com_ideia'): ('Ela me contou por que não concordou, e eu tenho outra ideia nos dados dela.', '0.0'),
    ('refletir_junto', 'reflexo_sem_ideia'): ('Ela me contou por que não concordou, e eu não tenho outra ideia.', '0.0'),
    ('refletir_junto', 'sem_conclusao'): ('Ela pediu pra guardar antes de uma conclusão.', '0.0'),
    ('refletir_junto', 'versao_dela'): ('Ela me deu a versão dela.', '0.0'),
    ('refletir_junto', 'vida_que_segue'): ('Ela pediu pra deixar pra lá.', '0.0'),
    # 2026-12-11: analisar a frase semelhante (a chave do pedido é a frase dela; estas são as falas)
    ('analisar_semelhante', 'achei'): ('Achei nos meus blocos a frase mais parecida com a dela.', '0.0'),
    ('analisar_semelhante', 'muda_palavra'): ('Na frase parecida, uma palavra dela está no lugar de uma palavra minha.', '0.0'),
    ('analisar_semelhante', 'sua_tem_a_mais'): ('A frase dela tem palavras que a frase parecida não tem.', '0.0'),
    ('analisar_semelhante', 'minha_tem_a_mais'): ('A frase parecida tem palavras que a frase dela não tem.', '0.0'),
    ('analisar_semelhante', 'mesmas_palavras'): ('A frase dela e a parecida têm as mesmas palavras.', '0.0'),
    ('analisar_semelhante', 'mesma_emocao'): ('A emoção dela é a mesma da frase parecida.', '0.0'),
    ('analisar_semelhante', 'emocao_diferente'): ('A emoção dela é diferente da emoção da frase parecida.', '0.0'),
    ('analisar_semelhante', 'sentido'): ('Conto a ela o sentido da frase parecida, pelo contexto do bloco.', '0.0'),
    ('analisar_semelhante', 'pergunta'): ('Pergunto se a frase dela quer dizer o mesmo que a parecida.', '0.0'),
    ('analisar_semelhante', 'nao_achei'): ('Procurei e não achei nenhuma frase parecida com a dela, no modo de aprender.', '0.0'),
    ('analisar_semelhante', 'nao_achei_conversa'): ('Procurei e não achei nenhuma frase parecida com a dela, enquanto a gente só conversa.', '0.0'),
    ('analisar_semelhante', 'qual_frase'): ('Ela pediu pra eu analisar, mas não há frase dela em aberto.', '0.0'),
    ('analisar_semelhante', 'acertou'): ('Ela disse que a frase dela quer dizer o mesmo que a parecida, no modo de aprender.', '0.0'),
    ('analisar_semelhante', 'acertou_conversa'): ('Ela disse que a frase dela quer dizer o mesmo que a parecida, enquanto a gente só conversa.', '0.0'),
    ('analisar_semelhante', 'errou'): ('Ela disse que a frase dela não quer dizer o mesmo que a parecida, no modo de aprender.', '0.0'),
    ('analisar_semelhante', 'errou_conversa'): ('Ela disse que a frase dela não quer dizer o mesmo que a parecida, enquanto a gente só conversa.', '0.0'),
}


def eh_bloco_de_sistema(b: dict) -> bool:
    nome = (b.get("funcao") or {}).get("nome")
    return bool(nome) and nome not in FUNCOES_DE_CONVERSA
# a função de um bloco da conversa que ainda não tem o campo, lida pela própria entrada dele
FUNCAO_POR_ATO = {"saudacao": "cumprimentar", "despedida": "despedir", "agradecimento": "agradecer", "saber": "explicar"}

# HUMOR DO ADAM (2026-11-13: "que as emoções do Adam estejam devidamente registradas em código"): um estado interno,
# na mesma escala da temperatura INSEPA (0-100, zonas e equilíbrio). Cada bloco que ele usa o puxa pra temperatura da
# SAÍDA daquele bloco; sem bloco, ele volta devagar pro Morno. Não é enfeite: escolhe entre falas da mesma situação.
HUMOR_INICIAL = 50
PESO_DO_BLOCO_NO_HUMOR = 0.4   # quanto um bloco usado puxa o humor
VOLTA_AO_MORNO = 0.15          # quanto ele volta pro Morno numa fala sem bloco


def mongo_config(chave: str, padrao: str, persona: Persona | None = None) -> str:
    """Variável de ambiente sempre vence (pra nunca surpreender quem testa
    local); senão st.secrets, se existir; senão o padrão -- opcionalmente
    o da própria Persona."""
    if _os.environ.get(chave):
        return _os.environ[chave]
    try:
        import streamlit as st
        if chave in st.secrets:
            return st.secrets[chave]
    except Exception:
        pass
    return padrao


_CLIENTES_MONGO: Dict[str, object] = {}  # uma conexão por endereço, reaproveitada entre cliques


class MongoINSEPA:
    """Conexão Mongo de UMA persona: um doc por universo (sem os blocos
    dentro) + um doc por BLOCO -- se um quebrar, quebra só ele. 2026-09-28,
    pedido da Thaís: organizado como os JSONs, nunca um documento gigante.
    Se o Mongo não estiver disponível, tudo cai pro arquivo local -- nunca
    trava o app."""

    def __init__(self, persona: Persona):
        self.persona = persona
        self.enabled = False
        self.erro = None
        if not persona.usar_mongo:
            self.erro = "Mongo desligado nesta persona"
            return
        try:
            from pymongo import MongoClient
            uri = mongo_config("MONGO_URI", persona.mongo_uri_padrao, persona)
            # 2026-10-28: o banco é SEMPRE o que a persona diz. Antes, um MONGO_DB
            # nos Secrets vencia -- e uma persona de teste (o protótipo) podia
            # acabar escrevendo no banco do Adam real. Quem quiser ler o
            # MONGO_DB dos Secrets faz isso ao criar a Persona (o persona_adam
            # do Adam real já faz).
            db_nome = persona.mongo_db
            # 2026-11-04: a conexão com a nuvem custava ~3,6 s e era aberta de
            # novo a CADA clique na tela. Agora abre uma vez por endereço e é
            # reaproveitada (o próprio MongoClient é feito pra ser compartilhado).
            client = _CLIENTES_MONGO.get(uri)
            if client is None:
                client = MongoClient(uri, serverSelectionTimeoutMS=8000)
                client.admin.command("ping")
                _CLIENTES_MONGO[uri] = client
            db = client[db_nome]
            self.col_universos = db["universos"]
            self.col_blocos = db["blocos"]
            self.col_motor_emocional = db["motor_emocional"]
            self.col_comandos = db["comandos"]
            # IDA -- coleções PRÓPRIAS, nunca as mesmas do IM: mesmo se
            # alguém esquecer de filtrar depois, carregar_memoria() (que
            # monta vocabulário e treina o cérebro) estruturalmente não
            # tem como ver rascunho do IDA -- não é a mesma coleção.
            self.col_ida_universos = db["ida_universos"]
            self.col_ida_blocos = db["ida_blocos"]
            # 2026-11-07: o que a criadora ensina pela conversa espera aqui a
            # revisão dela antes de entrar no IM -- nem IM, nem IDA.
            self.col_revisao = db["revisao"]
            # o que as sinapses aprenderam com ela (nunca o IM: as ligações que
            # vêm dos blocos são lidas na hora, só a experiência fica aqui)
            self.col_sinapses = db["sinapses"]
            # 2026-12-16 (Thaís: "No inconsciente eu quero guardar meus textos e deixar ele processar tudo via IDA... já
            # encadeado... Toda palavra e marcador associados"): os textos dela, sem classificar -- nem IM, nem IDA
            self.col_inconsciente = db["inconsciente"]
            # 2026-12-16: os universos das personas (IM 1 o Sol, IM 2 Nêmesis…) -- fora do IM 0, o cérebro não treina neles
            self.col_personas = db["personas"]
            self.enabled = True
        except ImportError:
            self.erro = "pymongo não instalado"
        except Exception as e:
            self.erro = str(e)

    def salvar_universo(self, dominio: str, universo: dict) -> None:
        if not self.enabled:
            return
        self.col_universos.update_one(
            {"_id": dominio},
            {"$set": {"nome": universo.get("nome"), "ultimo_child": universo.get("ultimo_child")}},
            upsert=True,
        )

    def salvar_bloco(self, dominio: str, bloco: dict) -> None:
        if not self.enabled:
            return
        doc = dict(bloco)
        doc["_id"] = f"{dominio}_{bloco['bloco_id']}"
        doc["dominio"] = dominio
        self.col_blocos.replace_one({"_id": doc["_id"]}, doc, upsert=True)

    def apagar_bloco(self, dominio: str, bloco_id: int) -> None:
        """salvar_memoria só acrescenta/atualiza -- sem isto, um bloco
        apagado do arquivo voltaria do Mongo na próxima carga."""
        if not self.enabled:
            return
        self.col_blocos.delete_one({"_id": f"{dominio}_{bloco_id}"})

    def apagar_universo(self, dominio: str) -> None:
        """Um universo que deixou de existir (ex.: o antigo "funcoes", que passou pro 0) -- senão ele volta na próxima carga."""
        if not self.enabled:
            return
        self.col_blocos.delete_many({"dominio": dominio})
        self.col_universos.delete_one({"_id": dominio})

    def salvar_memoria(self, memoria: dict) -> None:
        if not self.enabled:
            return
        for dominio, universo in memoria.get("IM", {}).items():
            self.salvar_universo(dominio, universo)
            for bloco in universo.get("blocos", []):
                self.salvar_bloco(dominio, bloco)

    def carregar_memoria(self) -> dict | None:
        if not self.enabled:
            return None
        universos = list(self.col_universos.find())
        if not universos:
            return None
        memoria: dict = {"IM": {}}
        for u in universos:
            dominio = u["_id"]
            blocos = list(self.col_blocos.find({"dominio": dominio}).sort("bloco_id", 1))
            for b in blocos:
                b.pop("_id", None)
                b.pop("dominio", None)
            memoria["IM"][dominio] = {"nome": u.get("nome"), "ultimo_child": u.get("ultimo_child"), "blocos": blocos}
        return memoria

    def salvar_registro_emocional(self, registro: dict) -> None:
        if not self.enabled:
            return
        self.col_motor_emocional.update_one({"_id": "registro"}, {"$set": {"dados": registro}}, upsert=True)

    def carregar_registro_emocional(self) -> dict | None:
        if not self.enabled:
            return None
        doc = self.col_motor_emocional.find_one({"_id": "registro"})
        return doc["dados"] if doc else None

    def salvar_ida_bloco(self, bloco: dict) -> None:
        if not self.enabled:
            return
        doc = dict(bloco)
        doc["_id"] = f"ida_{bloco['bloco_id']}"
        self.col_ida_blocos.replace_one({"_id": doc["_id"]}, doc, upsert=True)

    def salvar_ida_universo(self, ida: dict) -> None:
        """Universo-espelho inteiro -- mesmo formato de um universo do IM
        (nome/ultimo_child/blocos), só que em coleção própria. 2026-12-16: com os palpites do Codex o IDA cresceu
        (centenas de blocos) -- só vai pro Mongo o bloco que mudou desde a última vez, numa ida só (app leve)."""
        if not self.enabled:
            return
        self.col_ida_universos.update_one(
            {"_id": "ida"},
            {"$set": {"nome": ida.get("nome"), "ultimo_child": ida.get("ultimo_child")}},
            upsert=True,
        )
        from pymongo import ReplaceOne
        vistos = self.__dict__.setdefault("_ida_assinaturas", {})
        mudou = []
        for bloco in ida.get("blocos", []):
            assin = hashlib.sha256(json.dumps(bloco, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
            if vistos.get(bloco["bloco_id"]) != assin:
                doc = dict(bloco)
                doc["_id"] = f"ida_{bloco['bloco_id']}"
                mudou.append((ReplaceOne({"_id": doc["_id"]}, doc, upsert=True), bloco["bloco_id"], assin))
        if mudou:
            self.col_ida_blocos.bulk_write([m[0] for m in mudou], ordered=False)
            for _, bid, assin in mudou:
                vistos[bid] = assin

    def salvar_inconsciente(self, inconsciente: dict) -> None:
        if not self.enabled:
            return
        self.col_inconsciente.update_one({"_id": "textos"}, {"$set": {"dados": inconsciente}}, upsert=True)

    def carregar_inconsciente(self) -> dict | None:
        if not self.enabled:
            return None
        doc = self.col_inconsciente.find_one({"_id": "textos"})
        return doc["dados"] if doc else None

    def salvar_personas(self, personas: dict) -> None:
        if not self.enabled:
            return
        self.col_personas.update_one({"_id": "universos"}, {"$set": {"dados": personas}}, upsert=True)

    def carregar_personas(self) -> dict | None:
        if not self.enabled:
            return None
        doc = self.col_personas.find_one({"_id": "universos"})
        return doc["dados"] if doc else None

    def carregar_ida(self) -> dict | None:
        if not self.enabled:
            return None
        u = self.col_ida_universos.find_one({"_id": "ida"})
        if u is None:
            return None
        blocos = list(self.col_ida_blocos.find().sort("bloco_id", 1))
        vistos = self.__dict__.setdefault("_ida_assinaturas", {})
        for b in blocos:
            b.pop("_id", None)
            vistos[b["bloco_id"]] = hashlib.sha256(json.dumps(b, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        return {"nome": u.get("nome"), "ultimo_child": u.get("ultimo_child"), "blocos": blocos}

    def salvar_revisao(self, fila: dict) -> None:
        if not self.enabled:
            return
        self.col_revisao.update_one({"_id": "fila"}, {"$set": {"dados": fila}}, upsert=True)

    def carregar_revisao(self) -> dict | None:
        if not self.enabled:
            return None
        doc = self.col_revisao.find_one({"_id": "fila"})
        return doc["dados"] if doc else None

    def salvar_sinapses(self, sinapses: dict) -> None:
        if not self.enabled:
            return
        self.col_sinapses.update_one({"_id": "aprendidas"}, {"$set": {"dados": sinapses}}, upsert=True)

    def carregar_sinapses(self) -> dict | None:
        if not self.enabled:
            return None
        doc = self.col_sinapses.find_one({"_id": "aprendidas"})
        return doc["dados"] if doc else None

    def salvar_rede_intencao(self, dados: bytes, assinatura: str, data: str = "") -> None:
        if not self.enabled:
            return
        self.col_sinapses.update_one({"_id": "rede_intencao"},
                                     {"$set": {"pesos": dados, "assinatura": assinatura, "data": data}}, upsert=True)

    def carregar_rede_intencao(self) -> Tuple[bytes, str, str] | None:
        if not self.enabled:
            return None
        doc = self.col_sinapses.find_one({"_id": "rede_intencao"})
        return (bytes(doc["pesos"]), doc.get("assinatura", ""), doc.get("data", "")) if doc else None

    # 2026-11-24 (Thaís: "os dados concretos devem ser salvos no mongo, uma vez no mongo, sem retreino"): o CÉREBRO treinado
    # também mora no Mongo -- no Streamlit Cloud o disco some a cada reinício, e sem isto ele retreinaria o que já aprendeu.
    def salvar_cerebro(self, dados: bytes, assinatura: str, salvo_em: str) -> None:
        if not self.enabled:
            return
        self.col_sinapses.update_one({"_id": "cerebro"}, {"$set": {"pesos": dados, "assinatura": assinatura, "salvo_em": salvo_em}},
                                     upsert=True)

    def carregar_cerebro(self) -> Tuple[bytes, str, str] | None:
        if not self.enabled:
            return None
        doc = self.col_sinapses.find_one({"_id": "cerebro"})
        return (bytes(doc["pesos"]), doc.get("assinatura", ""), doc.get("salvo_em", "")) if doc else None

    def salvar_comandos(self, comandos: dict) -> None:
        if not self.enabled:
            return
        self.col_comandos.update_one({"_id": "registro"}, {"$set": {"dados": comandos}}, upsert=True)

    def carregar_comandos(self) -> dict | None:
        if not self.enabled:
            return None
        doc = self.col_comandos.find_one({"_id": "registro"})
        return doc["dados"] if doc else None


# ────────────────────────────────────────────────────────────────────────
# INSEPA mínimo -- ALNULU e marcadores. Nunca importa nada de fora, pra
# poder evoluir sem arrastar bagagem de nenhum modelo antigo.
# ────────────────────────────────────────────────────────────────────────
_ALNULU_MAPA = {
    'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7, 'H': 8, 'I': 9,
    'J': -10, 'K': 11, 'L': 12, 'M': -13, 'N': 14, 'O': 15, 'P': 16, 'Q': 17,
    'R': 18, 'S': 19, 'T': 20, 'U': 21, 'V': -22, 'W': 23, 'X': 24, 'Y': -25, 'Z': 26,
}
# Letra acentuada tem o número da letra base -- a MESMA tabela do ALNULU
# original da Thaís (lovely_test.py, alnulu_encode): Á/À/Â/Ã/Ä = A, Ç = C...
# Antes, aqui, toda acentuada virava 0: "é", "à" e o "0" do placeholder
# "0.0" eram a mesma forma (2026-10-19).
_ALNULU_EQUIV = {
    'Á': 'A', 'À': 'A', 'Â': 'A', 'Ã': 'A', 'Ä': 'A', 'È': 'E', 'Ê': 'E', 'É': 'E',
    'Ì': 'I', 'Î': 'I', 'Í': 'I', 'Ó': 'O', 'Ò': 'O', 'Ô': 'O', 'Õ': 'O', 'Ö': 'O',
    'Ú': 'U', 'Ù': 'U', 'Û': 'U', 'Ü': 'U', 'Ç': 'C', 'Ñ': 'N',
}


def _valor_letra(c: str) -> int | None:
    """Número ALNULU de uma letra (acentuada vale a base); None se não for letra do alfabeto."""
    cu = c.upper()
    return _ALNULU_MAPA.get(_ALNULU_EQUIV.get(cu, cu))


def tokenizar(texto: str) -> List[str]:
    return re.findall(r"\w+|[^\w\s]", texto or "", re.UNICODE)


def alnulu_string(palavra: str) -> str:
    """Forma canônica ALNULU de uma palavra -- a 'semente universal' (Camada 1)."""
    letras = [c for c in palavra if c.isalpha()]
    valores = [str(v if (v := _valor_letra(c)) is not None else 0) for c in letras]
    return "-".join(valores) if valores else palavra.lower()


def forma_a_um_errinho(a: str, b: str) -> bool:
    """Duas palavras cuja FORMA ALNULU fica a um errinho de digitação uma da outra: uma letra trocada, sobrando,
    faltando, ou duas vizinhas invertidas. Comparação EXATA dos números ALNULU, sem nota de semelhança
    (2026-11-13, Thaís: "similaridades só existem para o reconhecimento da forma das palavras"). Só o começo
    igual ("gosta"/"gostar") é flexão, não errinho."""
    x, y = alnulu_string(a).split("-"), alnulu_string(b).split("-")
    if x == y or min(len(x), len(y)) < 3 or x[:len(y)] == y or y[:len(x)] == x:
        return False
    if len(x) == len(y):
        dif = [i for i in range(len(x)) if x[i] != y[i]]
        return len(dif) == 1 or (len(dif) == 2 and dif[1] == dif[0] + 1 and x[dif[0]] == y[dif[1]] and x[dif[1]] == y[dif[0]])
    if abs(len(x) - len(y)) != 1:
        return False
    longa, curta = (x, y) if len(x) > len(y) else (y, x)
    return any(longa[:i] + longa[i + 1:] == curta for i in range(len(longa)))


LETRAS_ALNULU = 12                      # letras da palavra que entram na rede
TAM_ALNULU = LETRAS_ALNULU + 2          # forma da palavra: números ALNULU + tamanho + reservado
TAM_LOCAL = 2 * TAM_ALNULU + 1          # localização do bloco: contexto (CE) + pensamento interno (PIDE) + id do tijolo


def alnulu_vetor(palavra: str, tam: int = TAM_ALNULU) -> List[float]:
    """A FORMA da palavra como entrada da rede: os próprios NÚMEROS DO ALNULU,
    letra por letra e na ordem (A=1 ... Z=26, J/M/V/Y negativos, acentuada =
    letra base), divididos por 26. Sem hash, sem sorteio, sem tabela por
    palavra -- é o ALNULU da Camada 1 mesmo. Caractere que não é letra do
    alfabeto (símbolo, dígito, emoji) ganha uma faixa à parte acima de 1.5. Regra da Thaís (2026-10-07): "esse Olá nunca
    pode ser o mesmo que o outro -- as similaridades só existem pro
    reconhecimento da forma"; a identidade do token vem do marcador + rótulo
    + localização do bloco, não da palavra."""
    v: List[float] = []
    for c in palavra[:LETRAS_ALNULU]:
        valor = _valor_letra(c)
        if valor is not None:
            v.append(valor / 26.0)
        else:
            v.append(1.5 + (ord(c.upper()) % 251) / 251.0)
    v += [0.0] * (LETRAS_ALNULU - len(v))
    return v + [min(len(palavra), 16) / 16.0, 0.0]


def assinatura_contexto(seq, com_tijolo: bool = True) -> List[float]:
    """Onde o bloco fica no muro (2026-10-07, alegoria da Thaís): cada bloco
    é um TIJOLO com limite próprio; o CONTEXTO (CE) é o cimento -- blocos de
    mesmo contexto ficam na mesma região, ligados, mas nunca fundidos; o
    PENSAMENTO INTERNO (PIDE) marca o limite do tijolo dentro da região
    ("festa" + aniversário e "festa" + fúnebre são vizinhos, não o mesmo
    tijolo); e a identidade do bloco no índice mãe garante que cada tijolo é
    um só. Bloco sem contexto/pensamento ainda: sem cimento, tijolo
    reservado no lugar dele -- nunca empilhado com os outros vazios.
    Devolve [CE | PIDE | id do tijolo] -- tudo determinístico, nunca aprendido."""
    raiz = seq[0].raiz if seq else None

    def media(rotulo: str) -> List[float]:
        if raiz is not None:  # o dado inteiro, não só os marcadores do PIDE
            toks = tokenizar(raiz.contexto if rotulo == "CE" else raiz.pensamento)
        else:
            toks = [t.palavra for t in seq if t.rotulo == rotulo and t.palavra]
        if _vazio("".join(toks)):  # "0.0" = ainda não explicado
            return [0.0] * TAM_ALNULU
        return np.mean([alnulu_vetor(p) for p in toks], axis=0).tolist()
    tijolo = float(seq[0].bloco_id) if (com_tijolo and seq) else -1.0
    return media("CE") + media("PIDE") + [tijolo]

def dividir_travessao(texto: str) -> Tuple[str, str, str]:
    partes = (texto or "").split("—")
    if len(partes) < 3:
        return texto or "", "", ""
    antes = partes[0]
    fala = partes[1]
    depois = "—".join(partes[2:])
    return antes, fala, depois


def _normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", t).split())


def _vazio(valor) -> bool:
    v = str(valor or "").strip()
    return not v or re.fullmatch(r"\d+\.0", v) is not None


def _e_palavra(p: str) -> bool:
    return bool(p) and any(c.isalnum() for c in p)


# Rótulos de campo -- pequeno conjunto FECHADO e SABIDO (nunca adivinhado),
# a própria estrutura do INSEPA, igual pra qualquer persona.
ROTULOS_ENTRADA = ["TEXE", "FADEN", "TEFE", "RE", "CE", "PIDE"]
# PIDS (2026-10-19, pedido da Thaís): o pensamento da SAÍDA, no espaço de
# saída junto com os outros campos. Quem cria é o Adam (no IDA); só vira
# fato no IM depois do filtro dela. Nunca aparece na fala.
ROTULOS_SAIDA = ["TEDSA", "FADES", "TEFSA", "RS", "CS", "PIDS"]
TODOS_ROTULOS = ROTULOS_ENTRADA + ROTULOS_SAIDA
ROTULO_PARA_IDX = {r: i for i, r in enumerate(TODOS_ROTULOS)}
FIM_ROTULO_IDX = len(TODOS_ROTULOS)  # rótulo especial: "acabou a fala" (cabeça de rótulo)
# Contexto (CE/CS) NUNCA aparece pro usuário -- é insumo interno pra
# calcular intenção/sentimento. O que o usuário vê é texto de saída + reação.
ROTULOS_VISIVEIS_AO_USUARIO = ["TEDSA", "FADES", "TEFSA", "RS"]
_TEXTO_ENTRADA = ("TEXE", "FADEN", "TEFE")
_TEXTO_SAIDA = ("TEDSA", "FADES", "TEFSA")
_FAMS_ENTRADA = ["TEXE", "FADEN", "TEFE", "RE", "CE", "PIDE"]
_FAMS_SAIDA = ["TEDSA", "FADES", "TEFSA", "RS", "CS", "PIDS"]
FRIEZA = "0.0"  # ausência de reação E de indicativo emocional é frieza de verdade


class TokenDoBloco:
    """Um token real dentro de UMA sequência única entrada+saída -- nunca
    dois sistemas separados. Carrega tudo que já é sabido (rótulo, posição
    do marcador, bloco) -- nada disso é adivinhado pela rede."""
    __slots__ = ("palavra", "rotulo", "marker_idx", "bloco_id", "raiz")

    def __init__(self, palavra: str, rotulo: str, marker_idx: int, bloco_id: int, raiz: "RaizDoBloco | None" = None):
        self.palavra = palavra
        self.rotulo = rotulo
        self.marker_idx = marker_idx
        self.bloco_id = bloco_id
        self.raiz = raiz


class RaizDoBloco:
    """A raiz de onde cada palavra (semente) do bloco pende: reação, contexto
    e pensamento interno INTEIROS. O PIDE guarda só os 3 primeiros marcadores
    do pensamento de propósito (pro bloco não ficar gigante) -- mas a rede
    não pode deixar de ver o dado (Thaís, 2026-10-11): por isso o pensamento
    completo chega por aqui, sem virar marcador."""
    __slots__ = ("reacao", "contexto", "pensamento")

    def __init__(self, reacao: str, contexto: str, pensamento: str):
        self.reacao = reacao or ""
        self.contexto = contexto or ""
        self.pensamento = pensamento or ""


def sequencia_do_bloco(bloco: dict) -> List[TokenDoBloco]:
    """Monta a sequência ÚNICA (entrada seguida de saída, mesma ordem dos
    marcadores reais) -- X=Y, E=S: é UMA sequência, nunca duas. Cada
    marcador carrega a própria palavra junto: {"marcador": "0.1", "palavra":
    "Olá"} -- nunca só o número separado pra decifrar depois."""
    bloco_id = bloco["bloco_id"]
    entrada = bloco["entrada"]
    saida = bloco["saidas"][0]
    seq: List[TokenDoBloco] = []
    raiz = RaizDoBloco(entrada.get("reacao", ""), entrada.get("contexto", ""), entrada.get("pensamento_interno", ""))

    def filho(marcador: str) -> int:
        return int(marcador.split(".", 1)[1])

    for rotulo in ("TEXE", "FADEN", "TEFE", "RE", "CE", "PIDE"):
        for item in entrada["tokens"].get(rotulo, []):
            seq.append(TokenDoBloco(item["palavra"], rotulo, filho(item["marcador"]), bloco_id, raiz))
    for rotulo in ("TEDSA", "FADES", "TEFSA", "RS", "CS", "PIDS"):
        for item in saida["tokens"].get(rotulo, []):
            seq.append(TokenDoBloco(item["palavra"], rotulo, filho(item["marcador"]), bloco_id, raiz))

    seq.sort(key=lambda t: t.marker_idx)
    return seq


# Arquivos de texto que ela pode mandar pelo chat (guardar texto, alimentar o corpus, carregar livro).
TIPOS_DE_ARQUIVO_DE_TEXTO = ["txt", "md", "docx", "pdf", "odt"]


def ler_arquivo_de_texto(nome: str, dados: bytes, ao_avancar=None) -> str:
    """O TEXTO de um arquivo dela (.txt, .md, .docx do Word, .pdf, .odt), parágrafo por parágrafo -- só lê, nunca
    altera o arquivo. PDF escaneado (imagem) não tem texto pra ler: volta vazio. `ao_avancar(i, n)`: a barra de
    carregamento, página por página (no PDF, que é o que demora)."""
    import io
    ext = str(nome or "").rsplit(".", 1)[-1].lower()
    if ext in ("txt", "md"):
        for cod in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                return dados.decode(cod)
            except UnicodeDecodeError:
                continue
    if ext == "docx":
        import docx  # python-docx
        doc = docx.Document(io.BytesIO(dados))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if ext == "pdf":
        from pypdf import PdfReader
        todas = PdfReader(io.BytesIO(dados)).pages
        paginas = []
        for i, pg in enumerate(todas, 1):
            paginas.append((pg.extract_text() or "").strip())
            if ao_avancar:
                ao_avancar(i, len(todas))
        return "\n\n".join(p for p in paginas if p)
    if ext == "odt":
        import zipfile
        import xml.etree.ElementTree as ET
        with zipfile.ZipFile(io.BytesIO(dados)) as z:
            raiz = ET.fromstring(z.read("content.xml"))
        ns_texto = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
        pars = ["".join(el.itertext()).strip() for el in raiz.iter() if el.tag in (f"{ns_texto}p", f"{ns_texto}h")]
        return "\n\n".join(p for p in pars if p)
    raise ValueError(f"não sei ler arquivos .{ext} ainda (aceito: {', '.join(TIPOS_DE_ARQUIVO_DE_TEXTO)})")


# ────────────────────────────────────────────────────────────────────────
# CAMADA 4 -- HASHRIZAÇÃO (o Cofre da Thaís, insepa_hash.py): chave e cadeado.
# "Toda sequência de marcador tem entrada e saída… Se o Adam recebe a chave
# '0.1…0.25', essa chave destranca a porta pra mostrar o arquivo '0.26…0.37'.
# Só a chave exata destranca -- nada de adivinhação."
# 2026-11-14 (Thaís): a chave é PALAVRA E MARCADOR -- cada palavra no seu
# lugar, em ordem, com TODA a pontuação ("toda pontuação é válida no INSEPA,
# nada fica de fora"), mais a emoção (reação). Var troca a palavra naquele
# marcador; multivar é outra chave inteira que abre a mesma porta.
# Chave que não bate NÃO é "não sei": é onde ele raciocina por que não abriu,
# vai pro probabilístico e pergunta "acertei?" -- o reforço humano.
# ────────────────────────────────────────────────────────────────────────
def chave_de_palavras(palavras: List[str]) -> Tuple[str, ...]:
    """Cada token no seu lugar: palavra pela forma ALNULU (a semente da Camada 1), pontuação exata.
    REGRA DE OURO (Thaís, 2026-11-16, recado glo7bvyepby1wm37stl3): "Pontuação conta sempre. Mesmo que o sentido não seja
    afetado e a pontuação sirva para identificação, ela conta, então em vez dele ignorar pontuações, o Adam deve
    aceitá-las, e criar uma variação… sem pontuação, e como se trata de uma frase, seria uma multivar." -- a versão sem
    pontuação de cada frase vira MULTIVAR guardada no bloco (garantir_multivars_sem_pontuacao), nunca um "ignorar"."""
    return tuple(alnulu_string(p) if _e_palavra(p) else p for p in palavras if p and p.strip())


def texto_sem_pontuacao(texto: str) -> str:
    """A frase só com as palavras, na mesma ordem (o travessão e toda a pontuação saem)."""
    return " ".join(t for parte in dividir_travessao(texto or "") for t in tokenizar(parte) if _e_palavra(t))


def garantir_multivars_sem_pontuacao(universo: dict) -> int:
    """Pra cada entrada de bloco da conversa (a frase e as multivars dela) que tem pontuação, o Adam guarda a versão SEM
    pontuação como multivar daquele bloco -- dado de verdade, não um atalho na comparação. Devolve quantas criou."""
    criadas = 0
    # 2026-11-26: os blocos de função com GATILHO também (Thaís: "função, principalmente função, deve ser ativa apenas por
    # chave e cadeado") -- a chave deles segue a mesma regra de ouro da pontuação
    conversa = [b for b in universo.get("blocos", []) if not eh_bloco_de_sistema(b) or (b.get("funcao") or {}).get("gatilho")]
    # a chave (texto + reação) de cada bloco: uma multivar sem pontuação NUNCA pode ser a chave de OUTRO bloco
    dono = {}
    for b in conversa:
        e = b["entrada"]
        for t in [e.get("texto", "")] + list(e.get("Multivars_Texto_Entrada", []) or []):
            dono.setdefault((chave_do_texto(t), chave_da_reacao(e.get("reacao", ""))), b["bloco_id"])
    for b in conversa:
        e = b["entrada"]
        multis = e.setdefault("Multivars_Texto_Entrada", [])
        ja = {chave_do_texto(t) for t in [e.get("texto", "")] + list(multis)}
        auto = set(b.get("meta", {}).get("multivars_sem_pontuacao", []))
        for m in [m for m in multis if m in auto]:  # tira as geradas sozinhas que viraram chave de outro bloco
            if dono.get((chave_do_texto(m), chave_da_reacao(e.get("reacao", ""))), b["bloco_id"]) != b["bloco_id"]:
                multis.remove(m)
                b["meta"]["multivars_sem_pontuacao"].remove(m)
                ja = {chave_do_texto(t) for t in [e.get("texto", "")] + list(multis)}
        for frase in [e.get("texto", "")] + list(multis):
            if _vazio(frase):
                continue
            sem = texto_sem_pontuacao(frase)
            outro = dono.get((chave_do_texto(sem), chave_da_reacao(e.get("reacao", ""))))
            if sem and chave_do_texto(sem) not in ja and outro in (None, b["bloco_id"]):
                multis.append(sem)
                ja.add(chave_do_texto(sem))
                dono.setdefault((chave_do_texto(sem), chave_da_reacao(e.get("reacao", ""))), b["bloco_id"])
                b.setdefault("meta", {}).setdefault("multivars_sem_pontuacao", []).append(sem)
                criadas += 1
    return criadas


def chave_do_texto(texto: str) -> Tuple[str, ...]:
    """A fala dela marcada como o INSEPA marca uma entrada: o travessão separa TEXE/FADEN/TEFE, cada parte em tokens."""
    return chave_de_palavras([t for parte in dividir_travessao(texto or "") for t in tokenizar(parte)])


def chave_da_reacao(reacao: str) -> str:
    """A emoção da chave (sem os pedaços invisíveis do emoji); sem emoção = frieza (0.0).
    Emoção ESCRITA: os asteriscos só marcam que aquilo é emoção -- o valor é o que está dentro deles, então
    "*Rosto sorridente*" (como ela escreve) e "Rosto sorridente" (como está guardado como var/multivar da reação) são a
    mesma emoção (Thaís, 2026-11-17: "*Sorri oferecendo uma alegria gentil* para a reação original ^^, cuja var pode ser o
    emoji ou vice-versa")."""
    r = "".join(c for c in str(reacao or "") if c not in _COLA_NO_EMOJI).strip()
    m = re.fullmatch(r"\*{1,2}(?=[^\s*])(.+?)(?<=[^\s*])\*{1,2}", r)
    if m:
        r = m.group(1).strip()
    return FRIEZA if _vazio(r) else r


def separar_sinais_de_emocao(mensagem: str) -> Tuple[str, List[str]]:
    """Os sinais de emoção da mensagem EM QUALQUER POSIÇÃO -- começo, meio ou fim (Thaís, 2026-11-16: "O único problema
    é ele não reconhecer uma chave com os dados idênticos que carrega os mesmos valores, por causa da posição do emoji,
    html ou emoção escrita em uma frase ou parágrafo"). A emoção tem o marcador DELA (RE) no bloco; onde ela foi digitada
    não muda o índice. Devolve (o texto sem os sinais, os sinais na ordem em que apareceram). A pontuação do texto fica."""
    msg = remover_ruido(mensagem)
    achados: List[Tuple[int, int, str]] = []
    for rx in (_EMOCAO_ESCRITA, _MARCACAO_HTML, _EMOTICONS):
        for m in rx.finditer(msg):
            if not any(a <= m.start() < b or a < m.end() <= b for a, b, _ in achados):
                achados.append((m.start(), m.end(), m.group(0)))
    i = 0
    while i < len(msg):  # emoji: um ou mais símbolos seguidos, com os pedaços invisíveis colados (❤ + U+FE0F, 👩‍💻)
        if unicodedata.category(msg[i]) == "So" and not any(a <= i < b for a, b, _ in achados):
            j = i + 1
            while j < len(msg) and (msg[j] in _COLA_NO_EMOJI or (unicodedata.category(msg[j]) == "So" and msg[j - 1] == "‍")):
                j += 1
            achados.append((i, j, msg[i:j]))
            i = j
        else:
            i += 1
    achados.sort()
    limpo, cursor = [], 0
    for a, b, _ in achados:
        limpo.append(msg[cursor:a])
        cursor = b
    limpo.append(msg[cursor:])
    return " ".join("".join(limpo).split()), [s for _, _, s in achados]


class CofreINSEPA:
    """Portas: chave (hash dos marcadores da entrada) -> marcadores da saída. Fechaduras: (palavras no lugar, emoção) -> chave."""

    def __init__(self) -> None:
        self._portas: Dict[str, Tuple[List[str], List[str], int]] = {}
        self._fechaduras: Dict[Tuple[Tuple[str, ...], str], str] = {}
        # 2026-11-26 (Thaís: "cuidado com liberar blocos sem rumo. X existe para ser encadeado com Y sempre. e mesmo que as
        # palavras sejam idênticas, o contexto, a emoção, e todos os campos devem ser considerados justamente para saber que
        # bloco abrir"): TODAS as portas de uma mesma fechadura (antes só a primeira ficava, e a outra nunca abria)
        self._todas: Dict[Tuple[Tuple[str, ...], str], List[str]] = {}
        self._so_texto: Dict[Tuple[str, ...], Tuple[str, str]] = {}     # pra raciocinar: o texto é a chave, a emoção não
        self._so_palavras: Dict[Tuple[str, ...], Tuple[str, str]] = {}  # as palavras são as da chave, a ordem/pontuação não
        self.reacoes_da_porta: Dict[str, List[str]] = {}

    def trancar(self, idx: int, marc_e: List[str], marc_s: List[str], textos: List[Tuple[Tuple[str, ...], str]],
                reacoes: List[str]) -> None:
        """`textos`: (chave das palavras, a frase legível daquela chave -- a entrada, uma multivar, uma var)."""
        ch = ",".join(marc_e)
        self._portas[ch] = (marc_e, marc_s, idx)
        self.reacoes_da_porta[ch] = reacoes
        for t, legivel in textos:
            self._so_texto.setdefault(t, (ch, legivel))
            self._so_palavras.setdefault(tuple(sorted(p for p in t if "-" in p or p.isalnum())), (ch, legivel))
            for r in reacoes:
                self._fechaduras.setdefault((t, r), ch)
                if ch not in self._todas.setdefault((t, r), []):
                    self._todas[(t, r)].append(ch)

    def destrancar(self, texto: Tuple[str, ...], reacao: str) -> Tuple[List[str], List[str], int] | None:
        """Só a chave EXATA abre -- e abre só a porta dela. Se a mesma chave (texto + emoção) estiver em MAIS de um bloco,
        a chave sozinha não sabe qual abrir: nada abre (nunca um bloco sem rumo) -- quem decide é o contexto (`portas`)."""
        chs = self._todas.get((texto, reacao)) or []
        return self._portas[chs[0]] if len(chs) == 1 else None

    def portas(self, texto: Tuple[str, ...], reacao: str) -> List[Tuple[List[str], List[str], int]]:
        """Todas as portas que essa chave encaixa (pra o contexto da conversa escolher a certa)."""
        return [self._portas[ch] for ch in self._todas.get((texto, reacao)) or []]

    def por_que_nao_abriu(self, texto: Tuple[str, ...], reacao: str) -> dict | None:
        """A chave não bateu: o que faltou? (o texto é igual e a emoção não; ou as palavras são as mesmas fora de ordem /
        com outra pontuação). Devolve a porta mais perto e o motivo -- é daqui que ele raciocina e pergunta."""
        achado = self._so_texto.get(texto)
        motivo = "emocao"
        if not achado:
            achado = self._so_palavras.get(tuple(sorted(p for p in texto if "-" in p or p.isalnum())))
            motivo = "ordem_ou_pontuacao"
        if not achado:
            return None
        ch, legivel = achado
        return {"idx": self._portas[ch][2], "motivo": motivo, "chave_legivel": legivel, "esperadas": self.reacoes_da_porta[ch],
                "emocao_bate": reacao in self.reacoes_da_porta[ch]}


def renumerar_universo(universo: dict, indice: str = "0") -> None:
    """Quando um bloco já criado é editado, a forma correta é renumerar a
    sequência do universo INTEIRO em ordem, do zero -- nunca deixar
    marcador órfão/gapado no meio. (2026-12-16: os universos das personas têm o próprio índice mãe -- "1." o Sol,
    "2." Nêmesis… -- o 0 continua o padrão.)"""
    cursor = 0

    def prox(palavras: List[str]) -> List[dict]:
        nonlocal cursor
        pares = [{"marcador": f"{indice}.{cursor + i + 1}", "palavra": p} for i, p in enumerate(palavras)]
        cursor += len(palavras)
        return pares

    for bloco in sorted(universo["blocos"], key=lambda b: b["bloco_id"]):
        e, s = bloco["entrada"], bloco["saidas"][0]
        texe, faden, tefe = (tokenizar(p) for p in dividir_travessao(e.get("texto", "")))
        palavras_e = {"TEXE": texe, "FADEN": faden, "TEFE": tefe, "RE": [e.get("reacao", "")],
                      "CE": tokenizar(e.get("contexto", "")), "PIDE": tokenizar(e.get("pensamento_interno", ""))[:3]}
        ent_total = []
        for fam in _FAMS_ENTRADA:
            pares = prox(palavras_e[fam])
            e["tokens"][fam] = pares
            ent_total += [p["marcador"] for p in pares]
        e["tokens"]["TOTAL"] = ent_total
        e["fim"] = ent_total[-1] if ent_total else e.get("fim", "")

        texto_saida = (s.get("textos") or [""])[0]
        tedsa, fades, tefsa = (tokenizar(p) for p in dividir_travessao(texto_saida))
        palavras_s = {"TEDSA": tedsa, "FADES": fades, "TEFSA": tefsa, "RS": [s.get("reacao", "")],
                      "CS": tokenizar(s.get("contexto", "")),
                      "PIDS": tokenizar(s.get("pensamento_interno", ""))[:3]}  # mesmo corte do PIDE: o bloco não fica gigante
        sai_total = []
        for fam in _FAMS_SAIDA:
            pares = prox(palavras_s[fam])
            s["tokens"][fam] = pares
            sai_total += [p["marcador"] for p in pares]
        s["tokens"]["TOTAL"] = sai_total
        s["fim"] = sai_total[-1] if sai_total else s.get("fim", "")

    universo["ultimo_child"] = f"{indice}.{cursor}"


# ────────────────────────────────────────────────────────────────────────
# A rede neural -- INSEPA puro, sem nada de nenhuma persona dentro.
# ────────────────────────────────────────────────────────────────────────
class PosicaoPorMarcador(nn.Module):
    """Seno/cosseno indexado pelo índice REAL do marcador -- índice mãe
    ordenado. Determinístico, nunca aprendido do zero, nunca perde ordem."""

    def __init__(self, dim: int, max_len: int, base: float = 10000.0, passo: float = 1.0):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        posicao = passo * torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(base) / dim))
        pe[:, 0::2] = torch.sin(posicao * div)
        pe[:, 1::2] = torch.cos(posicao * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # 2026-10-19: antes havia um clamp aqui -- passou do teto, todo token
        # caía em silêncio na MESMA posição. Agora o teto acompanha o universo
        # (AppINSEPA.recarregar) e, se mesmo assim algo passar, é erro.
        if idx.numel() and int(idx.max()) >= self.pe.size(0):
            raise ValueError(f"marcador {int(idx.max())} passou do teto de posições ({self.pe.size(0)})")
        return self.pe[idx]


MAX_IDENTIDADE_IDA = 20000  # teto generoso pra origem_bloco_id * MULT_IDA_ORIGEM + copia_numero
MAX_TIJOLOS = 2000
# Identidade de tijolo (IM e IDA): seno/cosseno determinístico, com base e
# passo escolhidos pra que DOIS TIJOLOS QUAISQUER fiquem sempre longe um do
# outro -- medido: distância mínima 3.39 entre quaisquer dois de 20000 (a
# posição de marcador comum, base 10000, daria só 1.17 entre vizinhos). É o
# que deixa a trava fechar sem precisar de uma escala alta, que atrasa o treino.
BASE_IDENTIDADE, PASSO_IDENTIDADE = 6.0, 2.0


# 2026-12-17: como o cérebro lê o marcador. Um cérebro salvo que lia o número global não serve pra quem lê o endereço
# (nem dá pra acoplar nele) -- por isso entra na assinatura e no cérebro salvo.
LEITURA_CEREBRO = "endereco-v1"

MULT_IDA_ORIGEM = 37  # primo -- espalha as identidades, evita colisão entre origens diferentes


def identidade_ida_numero(origem_bloco_id: int, copia_numero: int) -> int:
    """Converte {origem}.{cópia} (a identidade que a criadora vê, tipo
    "1.1") num único número -- pra alimentar o campo de identidade
    determinístico do IDA (pos_ida), nunca pra exibir."""
    return min(origem_bloco_id * MULT_IDA_ORIGEM + copia_numero, MAX_IDENTIDADE_IDA - 1)


class RedeINSEPA(nn.Module):
    """Uma sequência só (E=S), integração de campos por rótulo+posição+
    bloco -- nunca campos globais soltos. Pequena de propósito. Nenhuma
    persona é mencionada aqui: o mesmo desenho serve pra qualquer uma."""

    def __init__(self, vocab_size: int, persona: Persona):
        super().__init__()
        self.persona = persona
        d = persona.embed_dim
        # A palavra entra SÓ pela forma (letras/ALNULU) -- nenhuma linha
        # aprendida por palavra, nada compartilhado entre tokens. Cada
        # token é único (marcador + rótulo + bloco); a semelhança entre
        # palavras existe apenas pra reconhecer a forma, e nada mais.
        self.projetor_alnulu = nn.Linear(TAM_ALNULU, d)
        self.pos_marcador = PosicaoPorMarcador(d, persona.max_marker_idx)
        self.embed_rotulo = nn.Embedding(len(TODOS_ROTULOS), d)  # já sabido, nunca adivinhado
        # O muro (ver assinatura_contexto): cimento = contexto, limite do
        # tijolo = pensamento interno + identidade do bloco no índice mãe
        # (seno/cosseno do bloco_id, determinístico, nunca uma linha aprendida).
        self.projetor_cimento = nn.Linear(TAM_ALNULU, d)
        self.projetor_pensamento = nn.Linear(TAM_ALNULU, d)
        self.pos_tijolo = PosicaoPorMarcador(d, MAX_TIJOLOS, base=BASE_IDENTIDADE, passo=PASSO_IDENTIDADE)
        # 2026-10-05: o IDA tem CAMPO DE IDENTIDADE PRÓPRIO -- nunca
        # emprestado do bloco do IM que inspirou. Determinístico igual à
        # posição do marcador (seno/cosseno), nunca uma nn.Embedding
        # treinada -- rascunho do IDA nunca é dado de treino, então nunca
        # teria sinal legítimo pra aprender um embedding de verdade.
        self.pos_ida = PosicaoPorMarcador(d, MAX_IDENTIDADE_IDA, base=BASE_IDENTIDADE, passo=PASSO_IDENTIDADE)

        # sem dropout: a rede existe pra memorizar EXATO (100% pelo molde) --
        # medido em 2026-10-07, o dropout de 10% só atrasava isso.
        camada = nn.TransformerEncoderLayer(d_model=d, nhead=persona.n_heads, dim_feedforward=d * 4, dropout=0.0)
        self.transformer = nn.TransformerEncoder(camada, num_layers=persona.n_camadas)
        # Saída: reconhece/produz a FORMA da próxima palavra (classe de
        # forma ALNULU) -- sem peso amarrado a nenhum embedding de palavra,
        # porque não existe mais embedding de palavra.
        self.saida = nn.Linear(d, vocab_size, bias=False)
        # 2026-10-05, degrau 3: prevê o PRÓXIMO RÓTULO (e quando parar -- FIM)
        # -- o cérebro decidindo a própria estrutura da fala, não só
        # preenchendo um molde que já existe. Cabeçote À PARTE, nunca usado
        # pelo forward() de sempre -- a geração por molde continua idêntica.
        self.cabeca_rotulo = nn.Linear(d, len(TODOS_ROTULOS) + 1)  # +1 = FIM
        # 2026-12-17, PEDACINHOS POR TIJOLO (ideia da Thaís: "rastreamento de dados por marcador e palavra automático
        # para ajudar o cérebro a encontrar os dados melhor"): cada bloco editado/novo ganha uma correção SÓ DELE, uma
        # linha por marcador, achada pelo endereço (número do bloco + posição do marcador dentro dele). O resto do
        # cérebro fica parado -- uma edição aprende em ~1 s e nenhum outro tijolo muda nem um número. Começa vazio.
        self.pecas = nn.ParameterDict()
        # ...e uma segunda linha por marcador, logo antes da escolha da palavra (medido: uma fala longa que o cérebro nunca
        # viu -- semente aprovada -- não cabia só na linha de entrada, que fica dentro da trava do tijolo)
        self.pecas_saida = nn.ParameterDict()

    def criar_peca(self, bloco_id: int, tamanho: int) -> None:
        self.pecas[str(bloco_id)] = nn.Parameter(torch.zeros(tamanho, self.persona.embed_dim))
        self.pecas_saida[str(bloco_id)] = nn.Parameter(torch.zeros(tamanho, self.persona.embed_dim))

    def preparar_pecas(self, state_dict: dict) -> None:
        """Antes de carregar um cérebro salvo: abre o lugar dos pedacinhos que ele tem."""
        for k, v in state_dict.items():
            if k.startswith("pecas."):
                self.criar_peca(int(k[len("pecas."):]), v.shape[0])

    def peca_de(self, local, T: int, onde: str = "entrada"):
        """O pedacinho de cada tijolo, pelo número do bloco que já vem na localização (sem pedacinho = zeros)."""
        pecas = self.pecas if onde == "entrada" else self.pecas_saida
        tid = local[..., 0, 2 * TAM_ALNULU]
        d = self.persona.embed_dim
        linhas = []
        for b in (tid.reshape(-1).tolist()):
            P = pecas[str(int(b))] if b >= 0 and str(int(b)) in pecas else None
            if P is None:
                linhas.append(torch.zeros(T, d))
            else:
                linhas.append(P[:T] if P.size(0) >= T else torch.cat([P, torch.zeros(T - P.size(0), d)]))
        return torch.stack(linhas) if tid.dim() else linhas[0]

    def localizacao(self, local, ident_ida=None):
        """CENTRO do tijolo no muro: região pelo cimento (contexto), limite pelo
        tijolo (pensamento + identidade). No IM a identidade é a do bloco no
        índice mãe; no IDA (`ident_ida` = número de {origem}.{cópia}) é a
        PRÓPRIA do rascunho -- o espelho tem os tijolos dele, nunca os do IM."""
        n = TAM_ALNULU
        cimento = self.projetor_cimento(local[..., :n])
        pensamento = self.projetor_pensamento(local[..., n:2 * n])
        if ident_ida is not None:
            ident = self.pos_ida(ident_ida)
        else:
            tid = local[..., 2 * n]
            ident = self.pos_tijolo(tid.clamp(min=0).long()) * (tid >= 0).unsqueeze(-1).float()
        p = self.persona
        return p.escala_cimento * cimento + p.escala_tijolo * (pensamento + ident)

    def dentro_do_tijolo(self, deslocamento):
        """TRAVA DE SEGURANÇA (Thaís, 2026-10-11): "cada bloco é um espaço com
        conhecimentos específicos" -- os tijolos nunca podem se misturar por
        aproximação. Nenhuma palavra se afasta do centro do próprio tijolo
        mais que `raio_tijolo`: passou do limite, é trazida de volta pra
        borda (mesma direção). Junto com `verificar_trava`, garante que dois
        tijolos nunca se tocam."""
        r = self.persona.raio_tijolo
        norma = deslocamento.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return deslocamento * (r / norma).clamp(max=1.0)

    def compor(self, alnulu, marker_idx, rotulo_idx, local, ident_ida=None):
        """O ponto de cada palavra: centro do tijolo + o lugar dela lá dentro
        (forma + marcador + rótulo), sempre dentro do limite."""
        # 2026-12-17, ENDEREÇO (Thaís): o marcador entra pela posição DENTRO do bloco (o primeiro marcador do bloco = 0).
        # O número global continua nos dados, sem buraco -- mas quando um bloco anterior muda de tamanho e os de depois
        # são renumerados, o endereço deles não muda (medido: lendo o número global, encolher o bloco 31 quebrava os 80
        # blocos renumerados, mesmo com o cérebro parado; lendo o endereço, nenhum). O bloco já vem na identidade do tijolo.
        endereco = marker_idx - marker_idx[..., :1]
        base = self.embed_palavra(alnulu) + self.pos_marcador(endereco) + self.embed_rotulo(rotulo_idx)
        if ident_ida is None and len(self.pecas):
            base = base + self.peca_de(local, base.shape[-2])
        dentro = self.dentro_do_tijolo(base)  # o pedacinho também fica dentro da trava do tijolo
        return self.localizacao(local, ident_ida) + dentro

    def embed_palavra(self, alnulu):
        """A palavra é só a sua FORMA projetada -- vista ou nunca vista, é
        a mesma regra, sem distinção."""
        return self.projetor_alnulu(alnulu)

    def ocultos(self, alnulu, marker_idx, rotulo_idx, local):
        """O que a rede "pensa" em cada posição, logo antes de escolher a palavra."""
        x = self.compor(alnulu, marker_idx, rotulo_idx, local)
        x = x.permute(1, 0, 2)
        seq_len = x.size(0)
        mascara_causal = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        x = self.transformer(x, mask=mascara_causal).permute(1, 0, 2)
        if len(self.pecas_saida):
            x = x + self.peca_de(local, x.shape[-2], "saida")
        return x

    def forward(self, alnulu, marker_idx, rotulo_idx, local):
        return self.saida(self.ocultos(alnulu, marker_idx, rotulo_idx, local))

    def forward_com_rotulo(self, alnulu, marker_idx, rotulo_idx, local, vies_ida=None):
        """Mesma rede, com (1) a semente ALNULU no lugar do embedding pra
        palavra nunca vista e (2) o cabeçote de rótulo -- usado só pelo
        treino conjunto e pela geração livre, nunca pela geração por
        molde de sempre. `vies_ida`, quando dado, soma a identidade
        PRÓPRIA do rascunho do IDA (nunca usado no treino -- só a geração
        livre passa isso)."""
        x = self.compor(alnulu, marker_idx, rotulo_idx, local)
        if vies_ida is not None:
            x = x + vies_ida
        x = x.permute(1, 0, 2)
        seq_len = x.size(0)
        mascara_causal = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
        x = self.transformer(x, mask=mascara_causal)
        x = x.permute(1, 0, 2)
        xs = x + self.peca_de(local, x.shape[-2], "saida") if len(self.pecas_saida) else x  # o pedacinho do bloco, na palavra
        return self.saida(xs), self.cabeca_rotulo(x)


# ────────────────────────────────────────────────────────────────────────
# Dataset e treino.
# ────────────────────────────────────────────────────────────────────────
def montar_vocabulario(sequencias: List[List[TokenDoBloco]]) -> Dict[str, int]:
    formas = sorted({alnulu_string(t.palavra) for seq in sequencias for t in seq if t.palavra})
    return {forma: i for i, forma in enumerate(formas)}


def montar_forma_para_palavra(sequencias: List[List[TokenDoBloco]]) -> Dict[str, str]:
    """A forma ALNULU é a semente universal -- várias palavras reais podem
    colapsar na mesma forma. Pra EXIBIR, guarda uma palavra de verdade
    representando cada forma (a mais usada no corpus)."""
    from collections import Counter
    contagem: Dict[str, Counter] = {}
    for seq in sequencias:
        for t in seq:
            if not t.palavra:
                continue
            forma = alnulu_string(t.palavra)
            contagem.setdefault(forma, Counter())[t.palavra] += 1
    return {forma: c.most_common(1)[0][0] for forma, c in contagem.items()}


def montar_rotulo_para_formas(sequencias: List[List[TokenDoBloco]]) -> Dict[str, set]:
    """Pra cada rótulo, quais formas ALNULU já apareceram confirmadas ali
    no IM -- isolamento de campo de verdade na geração livre: a palavra
    sorteada só pode vir do que já foi visto NAQUELE campo específico,
    nunca vazar de um campo pro outro (ex.: uma palavra de TEDSA nunca
    pode ser sorteada pro RS)."""
    mapa: Dict[str, set] = {r: set() for r in TODOS_ROTULOS}
    for seq in sequencias:
        for t in seq:
            if t.palavra:
                mapa[t.rotulo].add(alnulu_string(t.palavra))
    return mapa


def montar_tensores(seq: List[TokenDoBloco], vocab: Dict[str, int]) -> Dict[str, torch.Tensor]:
    ids = [vocab[alnulu_string(t.palavra)] for t in seq]
    marker_idx = [t.marker_idx for t in seq]
    rotulo_idx = [ROTULO_PARA_IDX[t.rotulo] for t in seq]
    local = [assinatura_contexto(seq)] * len(seq)
    # sempre conhecida aqui (vem do vocabulário treinado) -- as duas só
    # importam de verdade na geração livre, com palavra nunca vista.
    conhecida = [1.0] * len(seq)
    alnulu = [alnulu_vetor(t.palavra) for t in seq]
    return {
        "ids": torch.tensor(ids, dtype=torch.long),
        "marker_idx": torch.tensor(marker_idx, dtype=torch.long),
        "rotulo_idx": torch.tensor(rotulo_idx, dtype=torch.long),
        "local": torch.tensor(local, dtype=torch.float),
        "conhecida": torch.tensor(conhecida, dtype=torch.float),
        "alnulu": torch.tensor(alnulu, dtype=torch.float),
    }


def _acerta_tudo(model: RedeINSEPA, blocos_tensores: List[Dict[str, torch.Tensor]]) -> bool:
    """Teacher forcing: em todo bloco, a próxima palavra em cada posição sai
    certa? (Com isso a geração a partir do molde real sai idêntica.)"""
    model.eval()
    ok = True
    with torch.no_grad():
        for t in blocos_tensores:
            ids = t["ids"].unsqueeze(0)
            lg = model(t["alnulu"].unsqueeze(0), t["marker_idx"].unsqueeze(0), t["rotulo_idx"].unsqueeze(0), t["local"].unsqueeze(0))
            if not bool((lg[0, :-1].argmax(-1) == ids[0, 1:]).all()):
                ok = False
                break
    model.train()
    return ok


def treinar(model: RedeINSEPA, blocos_tensores: List[Dict[str, torch.Tensor]], epocas: int, lr: float = 3e-3,
            parar_ao_acertar_tudo: bool = True, epocas_estrutura: int = 300, ao_avancar=None, decai: bool = False):
    """`epocas` é o TETO da Fase 1. Medido em 5 sementes (corpus do Adam):
    100% chega com 325-575 épocas -- então, por padrão, confere a cada 25
    e PARA quando acerta tudo duas vezes seguidas.

    DUAS FASES, nunca competindo pelos mesmos pesos:
    Fase 1 -- exatamente como sempre foi, só a palavra pelo molde. É o que
    toda conversa do dia a dia depende; não muda em nada.
    Fase 2 -- só DEPOIS da palavra já estar sólida, SÓ a cabeça de rótulo
    aprende (campo seguinte e fim da fala, usados pelo rascunho do IDA), com
    todo o resto da rede TRAVADO (requires_grad=False) -- nunca arrisca
    desfazer o que a Fase 1 já conquistou."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # 2026-12-16/17 (recado dela, "salada de frutas"): com o corpus de hoje (110 blocos) o passo fixo oscila e às vezes
    # desanda; com o passo DIMINUINDO em linha reta até 1% no teto, ele chega a repetir tudo dentro das 500 épocas (medido:
    # do zero, 475 épocas, 0 errados; editando um bloco com os outros repassados, 325 épocas, 0 errados)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: max(0.01, 1 - e / max(epocas, 1))) if decai else None
    historico = []
    model.train()
    seguidas = 0
    for ep in range(epocas):
        perda_total = 0.0
        for t in blocos_tensores:
            opt.zero_grad()
            ids = t["ids"].unsqueeze(0)
            logits = model(t["alnulu"].unsqueeze(0), t["marker_idx"].unsqueeze(0), t["rotulo_idx"].unsqueeze(0), t["local"].unsqueeze(0))
            alvo = ids[:, 1:].reshape(-1)
            pred = logits[:, :-1, :].reshape(-1, logits.size(-1))
            perda = F.cross_entropy(pred, alvo)
            perda.backward()
            opt.step()
            perda_total += perda.item()
        historico.append(perda_total / len(blocos_tensores))
        if sched is not None:
            sched.step()
        if ao_avancar and (ep + 1) % 5 == 0:  # a barra de carregamento da tela (2026-11-24); a Fase 1 é ~70% do caminho
            ao_avancar(0.7 * (ep + 1) / epocas, f"aprendendo as palavras · época {ep + 1} (no máximo {epocas})")
        if parar_ao_acertar_tudo and (ep + 1) % 25 == 0:
            seguidas = seguidas + 1 if _acerta_tudo(model, blocos_tensores) else 0
            if seguidas >= 2:
                break

    for p in model.parameters():
        p.requires_grad = False
    for p in model.cabeca_rotulo.parameters():
        p.requires_grad = True
    opt2 = torch.optim.Adam(list(model.cabeca_rotulo.parameters()), lr=lr)
    # FIM só acontece 1 vez por bloco, contra dezenas de outros rótulos --
    # sem compensar isso ele nunca aprende essa classe rara direito (visto
    # na prática: ficava repetindo o último campo pra sempre, sem parar).
    pesos_rotulo = torch.ones(len(TODOS_ROTULOS) + 1)
    pesos_rotulo[FIM_ROTULO_IDX] = 4.0
    for k_estr in range(epocas_estrutura):
        if ao_avancar and (k_estr + 1) % 5 == 0:
            ao_avancar(0.7 + 0.3 * (k_estr + 1) / max(epocas_estrutura, 1),
                       f"aprendendo onde cada campo começa e termina · {k_estr + 1} de {epocas_estrutura}")
        for t in blocos_tensores:
            opt2.zero_grad()
            ids = t["ids"].unsqueeze(0)
            marker_idx, rotulo_idx, local = t["marker_idx"].unsqueeze(0), t["rotulo_idx"].unsqueeze(0), t["local"].unsqueeze(0)
            alnulu = t["alnulu"].unsqueeze(0)
            # identidade do IDA sorteada a cada passo -- nenhum bloco de
            # treino é do IDA de verdade, mas a cabeça precisa aprender a
            # conviver com esse sinal extra, senão ele vira ruído puro na
            # hora da geração livre (visto na prática: sem isso, a
            # geração quebrava por completo assim que o viés entrava).
            num_ida_treino = int(torch.randint(0, MAX_IDENTIDADE_IDA, (1,)).item())
            vies_ida_treino = model.pos_ida(torch.tensor([[num_ida_treino]]))
            logits_palavra, logits_rotulo = model.forward_com_rotulo(alnulu, marker_idx, rotulo_idx, local, vies_ida=vies_ida_treino)
            alvo_palavra = ids[:, 1:].reshape(-1)
            pred_palavra = logits_palavra[:, :-1, :].reshape(-1, logits_palavra.size(-1))
            perda_palavra = F.cross_entropy(pred_palavra, alvo_palavra)
            alvo_rotulo = torch.cat([rotulo_idx[:, 1:], torch.tensor([[FIM_ROTULO_IDX]])], dim=1).reshape(-1)
            pred_rotulo = logits_rotulo.reshape(-1, logits_rotulo.size(-1))
            perda_rotulo = F.cross_entropy(pred_rotulo, alvo_rotulo, weight=pesos_rotulo)
            (perda_palavra + perda_rotulo).backward()
            opt2.step()
    for p in model.parameters():
        p.requires_grad = True
    return historico


def gerar_continuacao(model: RedeINSEPA, seq_entrada: List[TokenDoBloco], seq_saida_molde: List[TokenDoBloco],
                       vocab: Dict[str, int], idx_para_palavra: Dict[int, str]) -> List[str]:
    """Gera a PALAVRA em cada posição da saída -- mas o RÓTULO e o ÍNDICE DE
    MARCADOR de cada posição vêm do MOLDE estrutural, nunca inventados. A
    palavra em cada posição é livre (gerada de verdade); o rótulo/posição
    nunca é (informação já sabida não é chute). A localização do bloco vem
    do contexto + pensamento da própria entrada."""
    model.eval()
    t = montar_tensores(seq_entrada, vocab)
    alnulu = t["alnulu"].unsqueeze(0)
    marker_idx = t["marker_idx"].unsqueeze(0)
    rotulo_idx = t["rotulo_idx"].unsqueeze(0)
    local = t["local"].unsqueeze(0)
    gerados = []
    with torch.no_grad():
        for tok_molde in seq_saida_molde:
            logits = model(alnulu, marker_idx, rotulo_idx, local)
            proximo = logits[0, -1].argmax().item()
            palavra_gerada = idx_para_palavra.get(proximo, "?")
            # o cérebro decide a FORMA; se ela é a do próprio marcador, quem
            # escreve é a palavra exata guardada nele ("é" e "e" dividem a
            # forma no ALNULU, mas o marcador sabe qual das duas é a dele).
            if tok_molde.palavra and vocab.get(alnulu_string(tok_molde.palavra)) == proximo:
                palavra_gerada = tok_molde.palavra
            gerados.append(palavra_gerada)
            novo_rotulo = ROTULO_PARA_IDX[tok_molde.rotulo]
            alnulu = torch.cat([alnulu, torch.tensor([[alnulu_vetor(palavra_gerada)]])], dim=1)
            marker_idx = torch.cat([marker_idx, torch.tensor([[tok_molde.marker_idx]])], dim=1)
            rotulo_idx = torch.cat([rotulo_idx, torch.tensor([[novo_rotulo]])], dim=1)
            local = torch.cat([local, local[:, :1, :]], dim=1)
    return gerados


_FECHA_FRASE = set(".!?…")  # só o que fecha uma frase de verdade -- vírgula, hífen e travessão não fecham


def frases_do_molde(molde: List[TokenDoBloco]) -> List[List[TokenDoBloco]]:
    """Divide a saída de um bloco em FRASES INTEIRAS, na ordem dos marcadores:
    cada frase vai até a pontuação que a fecha e nunca atravessa de um campo
    pro outro; a reação (RS) é uma frase de um marcador só. Regra da Thaís:
    a frase inteira carrega o contexto junto e é segura de reaproveitar --
    palavra solta recombinada é "caos de I.A. comum"."""
    frases: List[List[TokenDoBloco]] = []
    atual: List[TokenDoBloco] = []
    for tok in molde:
        if not tok.palavra or tok.rotulo not in ROTULOS_VISIVEIS_AO_USUARIO:
            continue
        if atual and atual[-1].rotulo != tok.rotulo:
            frases.append(atual)
            atual = []
        atual.append(tok)
        if tok.rotulo == "RS" or set(tok.palavra) <= _FECHA_FRASE:
            frases.append(atual)
            atual = []
    if atual:
        frases.append(atual)
    return frases


def gerar_livre(model: RedeINSEPA, seq_ancora: List[TokenDoBloco], vocab: Dict[str, int],
                 origem_bloco_id: int, copia_numero: int,
                 vizinhos: List[List[TokenDoBloco]] | None = None, formas_do_assunto: set | None = None) -> List[Tuple[str, str]]:
    """O rascunho do Adam no IDA. Decisão da Thaís (2026-10-11): só no IDA, o
    Adam pode divergir do IM em cinco pontos -- estrutura da resposta,
    contexto e intenção, o que fazer quando não sabe, de onde aprende e
    decisão por probabilidade. TODO O RESTO continua INSEPA aqui dentro.

    O que é LIVRE neste rascunho (pontos 1 e 5): a ESTRUTURA -- quais frases
    do bloco de origem entram e onde a fala termina -- decidida por
    PROBABILIDADE, com as probabilidades que o próprio cérebro calcula
    (campo + palavra seguinte + fim). Dois rascunhos do mesmo bloco podem
    sair diferentes.

    O que é FIXO (INSEPA, mesmo no IDA):
      - a matéria vem de UM tijolo só (o bloco de origem) -- nunca mistura blocos;
      - cada token é único e preso ao seu marcador: entra no máximo uma vez,
        com a palavra exata da origem (sem repetição, sem "saco de palavras");
      - a ordem é a dos marcadores reais: nunca volta, nunca embaralha;
      - a unidade é a frase inteira: nunca corta no meio;
      - rascunho nunca sai vazio.
    A identidade própria do rascunho ({origem}.{cópia}) entra pelo pos_ida."""
    model.eval()
    frases = frases_do_molde([t for t in seq_ancora if t.rotulo in ROTULOS_SAIDA])
    if not frases:
        return []
    # 2026-11-07, "criando a partir do que já tem": além das frases do bloco de
    # origem, o rascunho pode usar frases INTEIRAS de blocos vizinhos de
    # cimento (o MESMO contexto) -- só quando a origem fala sem travessão, e
    # sempre antes da reação, pra ordem dos campos nunca voltar.
    if vizinhos and all(f[0].rotulo in ("TEDSA", "RS") for f in frases):
        texto_origem = [f for f in frases if f[0].rotulo == "TEDSA"]
        reacao_origem = [f for f in frases if f[0].rotulo == "RS"]
        # só frase COMPLETA (termina em . ! ? …, nunca um pedaço antes da fala)
        # e que fale do MESMO assunto da pergunta -- mesmo contexto sozinho não basta
        extras = [f for seq in vizinhos for f in frases_do_molde([t for t in seq if t.rotulo in ROTULOS_SAIDA])
                  if f[0].rotulo == "TEDSA" and set(f[-1].palavra) <= _FECHA_FRASE
                  and formas_do_assunto and any(alnulu_string(t.palavra) in formas_do_assunto for t in f)]
        frases = texto_origem + extras + reacao_origem
    local_ancora = assinatura_contexto(seq_ancora)
    entrada = [t for t in seq_ancora if t.rotulo in ROTULOS_ENTRADA]
    alnulu = [alnulu_vetor(t.palavra) for t in entrada]
    marker_idx = [t.marker_idx for t in entrada]
    rotulo_idx = [ROTULO_PARA_IDX[t.rotulo] for t in entrada]
    gerado: List[Tuple[str, str]] = []
    proxima = 0
    with torch.no_grad():
        vies_ida = model.pos_ida(torch.tensor([[identidade_ida_numero(origem_bloco_id, copia_numero)]]))
        while proxima < len(frases):
            n = len(alnulu)
            logits_palavra, logits_rotulo = model.forward_com_rotulo(
                torch.tensor([alnulu]), torch.tensor([marker_idx]), torch.tensor([rotulo_idx]),
                torch.tensor([[local_ancora] * n], dtype=torch.float), vies_ida=vies_ida)
            lp_rotulo = F.log_softmax(logits_rotulo[0, -1], dim=-1)
            lp_palavra = F.log_softmax(logits_palavra[0, -1], dim=-1)
            # candidatas: cada frase que ainda está à frente (pular é permitido,
            # voltar não) -- e parar, se já existe texto.
            candidatas = list(range(proxima, len(frases)))
            notas = [lp_rotulo[ROTULO_PARA_IDX[frases[j][0].rotulo]] + lp_palavra[vocab[alnulu_string(frases[j][0].palavra)]]
                     for j in candidatas]
            tem_texto = any(r in _TEXTO_SAIDA for _, r in gerado)
            if tem_texto:
                candidatas.append(-1)
                notas.append(lp_rotulo[FIM_ROTULO_IDX])
            escolha = candidatas[torch.multinomial(F.softmax(torch.stack(notas), dim=-1), 1).item()]
            if escolha == -1:
                break
            for tok in frases[escolha]:
                gerado.append((tok.palavra, tok.rotulo))
                alnulu.append(alnulu_vetor(tok.palavra))
                marker_idx.append(tok.marker_idx)  # o marcador real do token, nunca inventado
                rotulo_idx.append(ROTULO_PARA_IDX[tok.rotulo])
            proxima = escolha + 1
    return gerado


# ────────────────────────────────────────────────────────────────────────
# Mapa 3D -- puramente visual (SVD), nunca participa de nenhuma decisão.
# ────────────────────────────────────────────────────────────────────────
def _projetar_3d(matriz: np.ndarray) -> np.ndarray:
    n = matriz.shape[0]
    if n == 0:
        return np.zeros((0, 3))
    centrada = matriz - matriz.mean(axis=0, keepdims=True)
    if n == 1:
        return np.zeros((1, 3))
    _, _, vt = np.linalg.svd(centrada, full_matrices=False)
    k = min(3, vt.shape[0])
    componentes = vt[:k]
    projetado = centrada @ componentes.T
    if k < 3:
        projetado = np.hstack([projetado, np.zeros((n, 3 - k))])
    return projetado


def _paleta_distinta(n: int) -> List[str]:
    """Uma cor DIFERENTE por bloco, quantos blocos houver -- com paleta
    fixa de 5 cores os blocos 1 e 6, 2 e 7, 3 e 8... saíam iguais e o mapa
    parecia misturado sem estar (2026-10-07). Tons espaçados pelo número
    áureo pra vizinhos nunca ficarem parecidos."""
    import colorsys
    cores = []
    for i in range(max(n, 1)):
        h = (i * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.62 + 0.18 * (i % 2), 0.95 - 0.12 * (i % 3))
        cores.append("#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255)))
    return cores


def _projetar_3d_por_blocos(matriz: np.ndarray, blocos_id: List[int]) -> np.ndarray:
    """Projeção feita pra MOSTRAR a separação entre blocos: os 3 eixos são as
    direções em que os CENTROS dos blocos mais se afastam entre si (e não as
    de maior variação entre tokens soltos, que misturavam os blocos). Só
    desenho -- nunca decide nada."""
    n = matriz.shape[0]
    if n < 2:
        return np.zeros((n, 3))
    ids = np.array(blocos_id)
    media = matriz.mean(axis=0, keepdims=True)
    centrada = matriz - media
    centros = np.array([centrada[ids == b].mean(axis=0) for b in sorted(set(blocos_id))])
    eixos = []
    if centros.shape[0] >= 2:
        _, s, vt = np.linalg.svd(centros - centros.mean(axis=0, keepdims=True), full_matrices=False)
        eixos = [v for v, sv in zip(vt, s) if sv > 1e-6][:3]
    if len(eixos) < 3:  # poucos blocos: completa com as direções gerais dos tokens
        _, _, vt = np.linalg.svd(centrada, full_matrices=False)
        for v in vt:
            if len(eixos) == 3:
                break
            if all(abs(float(np.dot(v, e))) < 0.99 for e in eixos):
                eixos.append(v)
    projetado = centrada @ np.array(eixos).T
    if projetado.shape[1] < 3:
        projetado = np.hstack([projetado, np.zeros((n, 3 - projetado.shape[1]))])
    return projetado


def vetores_por_token(model: RedeINSEPA, sequencias: List[List[TokenDoBloco]], vocab: Dict[str, int]
                       ) -> Tuple[np.ndarray, List[str], List[int], List[str]]:
    model.eval()
    vetores, palavras, blocos_id, rotulos = [], [], [], []
    with torch.no_grad():
        for seq in sequencias:
            t = montar_tensores(seq, vocab)
            x = model.compor(t["alnulu"], t["marker_idx"], t["rotulo_idx"], t["local"])
            for i, tok in enumerate(seq):
                vetores.append(x[i].numpy())
                palavras.append(tok.palavra)
                blocos_id.append(tok.bloco_id)
                rotulos.append(tok.rotulo)
    return np.array(vetores), palavras, blocos_id, rotulos


def grafico_cerebro_3d(model: RedeINSEPA, sequencias: List[List[TokenDoBloco]], vocab: Dict[str, int],
                        mostrar_palavras: bool = False) -> go.Figure:
    vetores, palavras, blocos_id, rotulos = vetores_por_token(model, sequencias, vocab)
    coords = _projetar_3d_por_blocos(vetores, blocos_id)
    ids_ordenados = sorted(set(blocos_id))
    cores_por_bloco = _paleta_distinta(len(ids_ordenados))
    fig = go.Figure()
    for pos_cor, bid in enumerate(ids_ordenados):
        idxs = [i for i, b in enumerate(blocos_id) if b == bid]
        cor = cores_por_bloco[pos_cor]
        fig.add_trace(go.Scatter3d(
            x=coords[idxs, 0], y=coords[idxs, 1], z=coords[idxs, 2],
            mode="markers+text" if mostrar_palavras else "markers",
            text=[palavras[i] for i in idxs],
            textposition="top center",
            marker=dict(size=5, color=cor),
            hovertext=[f"{palavras[i]} ({rotulos[i]}, bloco {blocos_id[i]})" for i in idxs],
            name=f"bloco {bid}",
        ))
    fig.update_layout(
        scene=dict(xaxis_title="componente 1", yaxis_title="componente 2", zaxis_title="componente 3"),
        margin=dict(l=0, r=0, b=0, t=10),
        height=600,
        legend=dict(title="bloco"),
    )
    return fig


# ────────────────────────────────────────────────────────────────────────
# Mapa 3D do IDA -- os rascunhos do Adam no MESMO espaço do cérebro
# treinado, pra ver se "a mente que sonha ressoa com o cérebro
# estruturado" (2026-10-05, pedido da Thaís). Sem identidade de bloco
# emprestada: o cérebro nunca treinou com essas identidades, fingir uma
# seria inventar dado que não existe.
# ────────────────────────────────────────────────────────────────────────
def _vetor_bloco_ida(model: RedeINSEPA, seq: List[TokenDoBloco], vocab: Dict[str, int],
                      origem_bloco_id: int | None = None, copia_numero: int | None = None
                      ) -> Tuple[np.ndarray, List[str], List[bool]]:
    """Toda palavra entra pela própria FORMA (conhecida ou nova, mesma regra).
    O ponto é: forma + marcador + rótulo + localização (contexto + pensamento
    do rascunho). Carrega também o
    CAMPO DE IDENTIDADE PRÓPRIO do IDA (pos_ida) quando origem/cópia são
    dados -- cada proposta ocupa seu próprio canto do mapa, não só o do
    bloco do IM que inspirou."""
    if not seq:
        return np.zeros((0, model.persona.embed_dim)), [], []
    marker_idx = torch.tensor([t.marker_idx for t in seq], dtype=torch.long)
    rotulo_idx = torch.tensor([ROTULO_PARA_IDX[t.rotulo] for t in seq], dtype=torch.long)
    alnulu = torch.tensor([alnulu_vetor(t.palavra) for t in seq], dtype=torch.float)
    # 2026-10-11, Thaís: "o IDA não parece um espelho... cadê os blocos dele?"
    # -- o rascunho é um TIJOLO do IDA, igual a um bloco do IM: mesmo muro,
    # mesma trava, só que a identidade do tijolo é a própria do rascunho
    # ({origem}.{cópia}), nunca a do bloco do IM que inspirou.
    local = torch.tensor([assinatura_contexto(seq, com_tijolo=False)] * len(seq), dtype=torch.float)
    ident_ida = None
    if origem_bloco_id is not None and copia_numero is not None:
        ident_ida = torch.tensor([identidade_ida_numero(origem_bloco_id, copia_numero)] * len(seq), dtype=torch.long)
    x = model.compor(alnulu, marker_idx, rotulo_idx, local, ident_ida=ident_ida)
    palavras = [t.palavra for t in seq]
    exatos = [alnulu_string(t.palavra) in vocab for t in seq]
    return x.numpy(), palavras, exatos


def grafico_ida_3d_solo(model: RedeINSEPA, blocos_ida: List[dict], vocab: Dict[str, int], identidade_fn,
                         mostrar_palavras: bool = False) -> go.Figure:
    """Mapa SÓ do IDA -- espaço próprio, projeção própria (SVD calculado
    só com os pontos do IDA, nunca junto com o IM). 2026-10-05, pedido da
    Thaís: separar de vez os dois mapas, nunca compartilhar eixo --
    "IDA 0.0" como grupo, cada proposta (1.1, 8.1...) um item dentro."""
    model.eval()
    com_dados = []  # (identidade, vetores, palavras, exatos)
    with torch.no_grad():
        for b in blocos_ida:
            seq = sequencia_do_bloco(b)
            meta = b.get("meta", {})
            vetores_b, palavras_b, exatos_b = _vetor_bloco_ida(
                model, seq, vocab,
                origem_bloco_id=meta.get("origem_bloco_id"), copia_numero=meta.get("copia_numero"),
            )
            com_dados.append((identidade_fn(b), vetores_b, palavras_b, exatos_b))

    partes = [v for _, v, _, _ in com_dados if v.shape[0]]
    todos = np.vstack(partes) if partes else np.zeros((0, model.persona.embed_dim))
    ids_prop = [i for i, (_, v, _, _) in enumerate(com_dados) for _ in range(v.shape[0])]
    coords = _projetar_3d_por_blocos(todos, ids_prop)

    fig = go.Figure()
    cursor = 0
    cores = _paleta_distinta(len(com_dados))  # uma cor por tijolo do IDA, igual ao mapa do IM
    for pos_cor, (identidade, vetores_b, palavras_b, exatos_b) in enumerate(com_dados):
        n = vetores_b.shape[0]
        if n == 0:
            continue
        coords_b = coords[cursor:cursor + n]
        cursor += n
        fig.add_trace(go.Scatter3d(
            x=coords_b[:, 0], y=coords_b[:, 1], z=coords_b[:, 2],
            mode="markers+text" if mostrar_palavras else "markers", text=palavras_b, textposition="top center",
            marker=dict(size=6, color=cores[pos_cor], symbol="diamond"),
            hovertext=[f"{palavras_b[i]} · {identidade}" + ("" if exatos_b[i] else " (palavra nova, aproximada)") for i in range(n)],
            name=identidade, legendgroup="ida", legendgrouptitle_text="IDA 0.0",
        ))
    fig.update_layout(
        scene=dict(xaxis_title="componente 1", yaxis_title="componente 2", zaxis_title="componente 3"),
        margin=dict(l=0, r=0, b=0, t=10), height=560, legend=dict(title=""),
    )
    return fig


# ────────────────────────────────────────────────────────────────────────
# Trava de segurança dos tijolos -- conferida no espaço REAL do cérebro
# (todas as dimensões), nunca na sombra 3D do mapa.
# ────────────────────────────────────────────────────────────────────────
def _folga_dos_tijolos(centros: Dict[str, np.ndarray], raio: float) -> Dict[str, object]:
    """Folga = distância entre os centros de dois tijolos menos os dois raios.
    Folga > 0: nem a palavra mais afastada de um alcança a do outro."""
    nomes = list(centros)
    menor, par = None, None
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            folga = float(np.linalg.norm(centros[a] - centros[b])) - 2 * raio
            if menor is None or folga < menor:
                menor, par = folga, (a, b)
    return {"ok": menor is None or menor > 0, "menor_folga": menor, "par": par, "tijolos": len(nomes), "raio": raio}


def verificar_trava(model: RedeINSEPA, sequencias: List[List[TokenDoBloco]]) -> Dict[str, object]:
    """Trava do IM: nenhum par de blocos pode se tocar."""
    model.eval()
    centros = {}
    with torch.no_grad():
        for seq in sequencias:
            if seq:
                local = torch.tensor(assinatura_contexto(seq), dtype=torch.float)
                centros[f"bloco {seq[0].bloco_id}"] = model.localizacao(local).numpy()
    return _folga_dos_tijolos(centros, model.persona.raio_tijolo)


def verificar_trava_ida(model: RedeINSEPA, blocos_ida: List[dict], identidade_fn) -> Dict[str, object]:
    """Mesma trava, no espaço próprio do IDA: nenhum par de rascunhos pode se tocar."""
    model.eval()
    centros = {}
    with torch.no_grad():
        for b in blocos_ida:
            seq = sequencia_do_bloco(b)
            meta = b.get("meta", {})
            if not seq or meta.get("origem_bloco_id") is None or meta.get("copia_numero") is None:
                continue
            local = torch.tensor(assinatura_contexto(seq, com_tijolo=False), dtype=torch.float)
            num = torch.tensor(identidade_ida_numero(meta["origem_bloco_id"], meta["copia_numero"]), dtype=torch.long)
            centros[str(identidade_fn(b))] = model.localizacao(local, ident_ida=num).numpy()
    return _folga_dos_tijolos(centros, model.persona.raio_tijolo)


# ────────────────────────────────────────────────────────────────────────
# Funções de apoio ao diálogo -- puras, tomam `blocos`/`sequencias` como
# parâmetro explícito (nunca globais de módulo), pra servir qualquer
# persona rodando em cima do framework.
# ────────────────────────────────────────────────────────────────────────
_PONTUACAO_SOZINHA = set(".,!?;:…-—")
ROTULOS_VISIVEIS = ROTULOS_VISIVEIS_AO_USUARIO
_PRIORIDADE_CAMPOS = ["texto da saída", "contexto", "pensamento", "reação da saída", "contexto da saída", "texto", "reação"]
_SIM = ("sim", "isso", "exato", "exatamente", "claro", "acertou", "era", "aham", "uhum", "s")
_NAO = ("nao", "errado", "negativo", "n")
FRASES_SEM_TAREFA = ("nao tenho o que fazer", "nao tenho nada pra fazer", "nao tenho nada para fazer",
                     "sem nada pra fazer", "sem nada para fazer", "estou entediada", "to entediada", "vamos revisar")
FRASES_CANCELAR = ("deixa pra la", "deixa para la", "cancelar", "cancela", "esquece", "agora nao")

# 2026-09-29, degrau 1 da autonomia pedida pela Thaís: comandos deixam de
# depender só de bater a frase exata. Mesmo motor dos blocos de conteúdo --
# cosseno ACHA o comando mais parecido; quem chama ainda cruza isso com o
# estado da conversa antes de agir (nunca decide sozinho por um número).
# LIMIAR_ALTA só age quando a leitura é bem confiável -- abaixo disso, cai
# como conversa normal, nunca um "meio-cancelamento" arriscado.
LIMIAR_COMANDO_ALTA_CONFIANCA = 0.85
LIMIAR_COMANDO_MINIMO = 0.55


def _cosseno_normalizado(texto_a: str, texto_b: str) -> float:
    """Cosseno de verdade, mas sobre as duas formas JÁ normalizadas (sem
    acento/pontuação) -- as frases canônicas de comando já vivem
    normalizadas (mesma convenção de sempre), então comparar contra o
    texto cru do usuário sem normalizar os dois lados por igual sub-
    contava qualquer acentuação (“lá” x “la”), fazendo o cosseno parecer
    mais baixo do que realmente é."""
    tokens_a = _Counter(_normalizar(texto_a).split())
    tokens_b = _Counter(_normalizar(texto_b).split())
    vocabulario = set(tokens_a) | set(tokens_b)
    if not vocabulario:
        return 0.0
    produto = sum(tokens_a.get(t, 0) * tokens_b.get(t, 0) for t in vocabulario)
    norma_a = sum(v * v for v in tokens_a.values()) ** 0.5
    norma_b = sum(v * v for v in tokens_b.values()) ** 0.5
    if norma_a == 0.0 or norma_b == 0.0:
        return 0.0
    return produto / (norma_a * norma_b)


def reconhecer_comando(texto: str, candidatos: Dict[str, List[str]]) -> Tuple[str | None, float, bool]:
    """Devolve (nome do comando, score, exato). Exato quando a mensagem
    inteira OU só a primeira palavra bate ao pé da letra com alguma frase
    canônica/variante já aprendida daquele comando (cobre tanto "cancelar"
    quanto "sim, é isso mesmo"). Sem bate exato, cosseno rankeia -- só
    devolve um nome se algum score passar do piso mínimo; nunca inventa
    candidato de score zero."""
    texto_norm = _normalizar(texto)
    primeira_palavra = texto_norm.split()[0] if texto_norm else ""
    melhor_nome, melhor_score = None, 0.0
    for nome, frases in candidatos.items():
        frases_norm = {_normalizar(f) for f in frases}
        if texto_norm in frases_norm or primeira_palavra in frases_norm:
            return nome, 1.0, True
        score = max((_cosseno_normalizado(texto, f) for f in frases), default=0.0)
        if score > melhor_score:
            melhor_nome, melhor_score = nome, score
    if melhor_nome is None or melhor_score < LIMIAR_COMANDO_MINIMO:
        return None, melhor_score, False
    return melhor_nome, melhor_score, False


def formas_do_texto(texto: str) -> set:
    return {alnulu_string(p) for p in tokenizar(texto) if _e_palavra(p)}


def saida_e_placeholder(seq: List[TokenDoBloco]) -> bool:
    """'0.0' = 'esse lugar está vazio'. Não é lixo a esconder: a persona
    entende que o bloco ainda não tem resposta e diz isso."""
    texto = "".join(t.palavra for t in seq if t.rotulo in _TEXTO_SAIDA)
    return re.fullmatch(r"\d+\.0", texto.strip()) is not None


def separar_reacao(texto: str, reacoes_conhecidas: set) -> Tuple[str, str]:
    """Entrada crua = texto + reação. A reação é o último 'pedaço' da
    mensagem quando ele é uma reação já conhecida (exata) ou um emoji/
    símbolo sem letra nem número. Sem reação, devolve '' (vira 0.0). O ruído ("****") nunca é reação: é ignorado."""
    texto = remover_ruido(texto)
    t = texto.strip()
    # 2026-12-11 (Thaís: "Tem como ele já detectar o emoji após as frases?"): a emoção no FIM da frase vira a reação
    # sozinha -- emoji, emoticon (:3, :P, XD, o.o, mesmo que ainda não conhecido) ou emoção escrita (*Alegria gentil*)
    escrita = [m for m in _EMOCAO_ESCRITA.finditer(t) if m.end() == len(t) and t[:m.start()].strip()]
    if escrita:
        return t[:escrita[-1].start()].strip(), escrita[-1].group(0)
    partes = t.rsplit(None, 1)
    if len(partes) == 2:
        ultimo = partes[1]
        sem_alnum = not any(c.isalnum() for c in ultimo)
        if (ultimo in reacoes_conhecidas or (sem_alnum and not set(ultimo) <= _PONTUACAO_SOZINHA)
                or _EMOTICONS.fullmatch(ultimo)):
            return partes[0].strip(), ultimo
    return t, ""


def campos_faltando(bloco: dict) -> List[str]:
    """Bloco 100% completo = entrada (texto, reação, contexto, pensamento) +
    saída (texto, reação, contexto) todos preenchidos. Só então ele conta
    como dado concreto."""
    e, s = bloco["entrada"], bloco["saidas"][0]
    campos = [("texto", e.get("texto")), ("reação", e.get("reacao")), ("contexto", e.get("contexto")),
              ("pensamento", e.get("pensamento_interno")), ("texto da saída", (s.get("textos") or [""])[0]),
              ("reação da saída", s.get("reacao")), ("contexto da saída", s.get("contexto"))]
    return [nome for nome, v in campos if _vazio(v)]


def reacao_efetiva(reacao: str) -> str:
    return FRIEZA if _vazio(reacao) else reacao


_SEM_ESPACO_ANTES = set(",.!?;:…)]}»”’")
_SEM_ESPACO_DEPOIS = set("([{«“‘")
# Pedaços invisíveis de emoji (seletor de variação, junção, tom de pele) -- colam no anterior.
_COLA_NO_EMOJI = {"️", "︎", "‍"} | {chr(c) for c in range(0x1F3FB, 0x1F400)}


def _juntar_ptbr(palavras: List[str]) -> str:
    """Junta os tokens de UM campo pela norma do português do Brasil: nada de
    espaço antes de vírgula/ponto/fecha-parêntese, aspas coladas no texto que
    elas envolvem (a primeira abre, a segunda fecha), hífen entre duas
    palavras sem espaço nenhum ("vê-la", "bem-vinda")."""
    saida, aspas_abertas, cola = "", False, False
    for i, p in enumerate(palavras):
        if not p:
            continue
        if p == '"':
            if aspas_abertas:
                saida += p  # fecha: cola na palavra de antes
            else:
                saida += (" " if saida else "") + p  # abre: cola na palavra seguinte
                cola = True
            aspas_abertas = not aspas_abertas
            continue
        if (p == "-" and saida and saida[-1].isalnum() and i + 1 < len(palavras)
                and palavras[i + 1][:1].isalnum()):
            saida += p
            cola = True
            continue
        if saida and set(p) <= _COLA_NO_EMOJI:
            saida += p  # pedaço invisível do emoji (❤ + U+FE0F = ❤️): nunca separa
            cola = "‍" in p
            continue
        if not saida or cola or set(p) <= _SEM_ESPACO_ANTES:
            saida += p
        else:
            saida += " " + p
        cola = set(p) <= _SEM_ESPACO_DEPOIS
    return saida


def montar_texto_ptbr(pares: List[Tuple[str, str]], campos: Tuple[str, str, str] = None, para_exibir: bool = False) -> str:
    """Monta o texto de um lado do bloco a partir de (rótulo, palavra), na
    norma do português do Brasil. Fala (FADEN/FADES) SEMPRE entre
    travessões -- é ela que separa narração de fala (Thaís, 2026-10-19: "numa
    FADEN ou FADSA o '—' é imprescindível").
      para_exibir=False -> formato de guardar no bloco: "antes — fala — depois",
                           sempre com os dois travessões (é assim que o INSEPA
                           reconhece os três campos);
      para_exibir=True  -> o que a pessoa lê: travessão que ficaria pendurado
                           (sem nada depois dele) não aparece."""
    campos = campos or _TEXTO_SAIDA
    antes, fala, depois = (_juntar_ptbr([p for r, p in pares if r == c]) for c in campos)
    if not fala and not depois:
        return antes
    if not para_exibir:
        return f"{antes} — {fala} — {depois}".strip()
    texto = antes
    if fala:
        texto = f"{texto} — {fala}" if texto else f"— {fala}"
    if depois:
        texto = f"{texto} — {depois}" if texto else depois
    return texto


def _arrumar_espacos(texto: str) -> str:
    return re.sub(r"\s+([,.!?;:])", r"\1", texto).strip()


def achar_bloco_parecido(texto: str, reacao: str, blocos: List[dict], seqs: List[List[TokenDoBloco]],
                          reacoes_aceitas_por_idx: Dict[int, List[str]]) -> Tuple[int, float, bool]:
    """Correspondência EXATA de forma ALNULU (sem embedding, sem distância
    vetorial): quantas sementes o que você disse divide com o texto de
    entrada de cada bloco (canônico ou Multivar registrado), e se a reação
    é exatamente uma das aceitas. Em empate de texto: reação igual ganha,
    depois bloco com resposta ganha de bloco vazio."""
    formas_user = formas_do_texto(texto)
    if not formas_user:
        return -1, 0.0, False
    melhor, melhor_chave, melhor_reacao = -1, (0.0,), False
    for i, seq in enumerate(seqs):
        variantes = [{alnulu_string(t.palavra) for t in seq if t.rotulo in _TEXTO_ENTRADA and _e_palavra(t.palavra)}]
        variantes += [formas_do_texto(v) for v in blocos[i]["entrada"].get("Multivars_Texto_Entrada", [])]
        scores = [len(formas_user & f) / len(formas_user | f) for f in variantes if f]
        if not scores:
            continue
        score = max(scores)
        aceitas = reacoes_aceitas_por_idx.get(i, [])
        reacao_igual = bool(reacao) and reacao in aceitas
        chave = (score, reacao_igual, not saida_e_placeholder(seq), not campos_faltando(blocos[i]))
        if score > 0 and chave > melhor_chave:
            melhor, melhor_chave, melhor_reacao = i, chave, reacao_igual
    return melhor, (melhor_chave[0] if melhor >= 0 else 0.0), melhor_reacao


def tom_da_entrada(texto: str, reacao: str) -> Tuple[str, str]:
    """Devolve (valor pra comparar, rótulo pra mostrar). Sem reação: '.' ou
    nenhuma pontuação = frieza de verdade. '!', '?' e '...' são cada um um
    indicativo emocional PRÓPRIO -- ainda não se sabe qual dos lados de
    cada um é, então o valor fica '' (desconhecido pro Báskara) até haver
    contexto suficiente pra triangular (texto + contexto + emoção juntos)."""
    if not _vazio(reacao):
        return reacao, reacao
    t = texto.rstrip()
    if t.endswith("..."):
        return "", "indicativo emocional (... -- algo mais a dizer)"
    if t.endswith("!"):
        return "", "indicativo emocional (! -- entusiasmo ou pânico)"
    if t.endswith("?"):
        return "", "indicativo emocional (? -- expressão interrogativa)"
    return FRIEZA, "frieza (sem indicativo emocional)"


# ────────────────────────────────────────────────────────────────────────
# Motor de temperatura emocional -- quanto de emoção (e quanto de razão) há
# em cada lado do bloco, 0 a 100%; o rótulo dominante (positivo, negativo,
# neutro) diz QUAL emoção é. Ver ZONAS_TEMP.
# ────────────────────────────────────────────────────────────────────────
# 2026-10-11, correção da Thaís: o contexto carregava peso demais (40) e o
# pensamento interno nem entrava. É pelo pensamento que o Adam recebe a
# noção aprofundada de cada assunto -- então ele pesa 30 e o contexto 10;
# texto e reação continuam em 15 "pra não desbalancear o que já funciona".
# 2026-10-19: a saída segue o mesmo equilíbrio -- contexto 10 e o
# pensamento da saída (PIDS, criado pelo Adam) 30. Entrada e saída têm
# temperaturas ISOLADAS uma da outra (cada lado só soma os próprios campos),
# pra cada parte do bloco ser lida por si e as respostas ficarem coerentes.
PESOS_TEMP_ENTRADA = {"TEXE": 15, "FADEN": 15, "TEFE": 15, "RE": 15, "CE": 10, "PIDE": 30}
PESOS_TEMP_SAIDA = {"TEDSA": 15, "FADES": 15, "TEFSA": 15, "RS": 15, "CS": 10, "PIDS": 30}
FAMS_TEXTO_TEMP_ENTRADA = ("TEXE", "FADEN", "TEFE")
FAMS_TEXTO_TEMP_SAIDA = ("TEDSA", "FADES", "TEFSA")
FAM_REACAO_TEMP = {"entrada": "RE", "saida": "RS"}
ESTADOS_TEMP = ["positivo", "negativo", "neutro"]
SINAL_TEMP = {"positivo": 1, "negativo": -1, "neutro": 0}
COR_TEMP = {"positivo": "#4fc9a8", "negativo": "#e2607a", "neutro": "#8a8fa3"}
APLICAR_BONUS_FRASE_REACAO = True
BONUS_NEUTRO_COM_REACAO = 5
# lado com frase mas sem NENHUMA emoção = 100% razão = GELO (Thaís, 2026-11-10: "Gelo é 100% razão… não há
# rastro do contraste"). Antes era 30 (Esfriando) -- mas Esfriando agora é equilíbrio (razão com entusiasmo).
FRIEZA_TEXTO = 15

# EQUILÍBRIO do lado, pela ZONA (Thaís, 2026-11-10): as pontas perdem o contraste entre emoção e razão
# (perigo); as pontes têm os dois (sentimento verdadeiro); o morno é o meio educado.
EQUILIBRIO_POR_ZONA = {"🧊 Congelante": "neutro", "❄️ Gelo": "negativo", "🌫️ Esfriando": "positivo",
                       "🌤️ Morno": "neutro", "☀️ Quente": "positivo", "🔥 Fervendo": "negativo"}
SENTIDO_DA_ZONA = {"🧊 Congelante": "nada pra medir", "❄️ Gelo": "100% razão -- sem rastro de emoção",
                   "🌫️ Esfriando": "razão com entusiasmo (equilíbrio)", "🌤️ Morno": "educado, contido",
                   "☀️ Quente": "emoção com a voz da consciência (equilíbrio)", "🔥 Fervendo": "100% emoção -- sem rastro de razão"}

# 2026-10-28, Thaís: a temperatura NÃO é sentimento bom x ruim -- é a
# PROPORÇÃO ENTRE EMOÇÃO E RAZÃO de cada lado do bloco, de 0 a 100%:
# entrada = a emoção do usuário, saída = a emoção do Adam, nunca misturadas.
# SE a emoção é viva ou frieza racional, quem diz são os rótulos (positivo,
# negativo, neutro). Sem dado emocional nenhum, o Adam opera na lógica fria
# de máquina: Congelante -- não "esfriando" nem "pendente".
#      0      -> Congelante: razão pura, nenhum traço emotivo
#    1 a 15   -> Gelo: a razão cresce acima da emoção
#   16 a 35   -> Esfriando: ainda há emoção, mas a razão aumenta
#   36 a 65   -> Morno: emoção e razão coexistindo
#   66 a 85   -> Quente: a emoção cresce acima da razão
#   86 a 100  -> Fervendo: descarrilhou, a emoção fala mais alto
ZONAS_TEMP = [
    (86, "🔥 Fervendo", "#e2607a"),
    (66, "☀️ Quente", "#f0a35a"),
    (36, "🌤️ Morno", "#4fc9a8"),
    (16, "🌫️ Esfriando", "#7c93f5"),
    (1, "❄️ Gelo", "#5a6fd6"),
    (0, "🧊 Congelante", "#2f3fa0"),
]


def classificar_zona_temp(temperatura: float) -> Tuple[str, str]:
    for minimo, nome, cor in ZONAS_TEMP:
        if temperatura >= minimo:
            return nome, cor
    return ZONAS_TEMP[-1][1], ZONAS_TEMP[-1][2]


_EMOTICONS = re.compile(r"(?<!\w)(?:>?[:;=xX8B][-']?[)(DPpOo3*\]\[|/\\]+|\^[-_.oO~]?\^|[<>][._][<>]|[oOuUTt-][._][oOuUTt-]|<3|T_T|;_;|[xX]D|D:|\\o/|o/)(?!\w)")
_MARCACAO_HTML = re.compile(r"</?[a-zA-Z][^<>]*>|<3")
# Emoção escrita: só com CONTEÚDO entre os asteriscos (*Sorriso*, **abraça**) -- colado neles, sem espaço na borda.
_EMOCAO_ESCRITA = re.compile(r"\*{1,2}(?=[^\s*])[^*\n]+?(?<=[^\s*])\*{1,2}")
# RUÍDO (Thaís, 2026-11-16): "**** já não entra porque não forma nenhum rosto, não é html, nem tem significado, logo
# seria o primeiro ruído que o INSEPA ignora". Asteriscos que não envolvem uma reação escrita não são emoção nem texto.
_RUIDO = re.compile(r"\*+")


def remover_ruido(texto: str) -> str:
    """Tira o ruído (asteriscos soltos, sem uma reação escrita dentro). Sem ruído, devolve o texto exatamente igual."""
    t = str(texto or "")
    escritas = [(m.start(), m.end()) for m in _EMOCAO_ESCRITA.finditer(t)]
    ruidos = [m for m in _RUIDO.finditer(t) if not any(a <= m.start() < b for a, b in escritas)]
    if not ruidos:
        return t
    partes, cur = [], 0
    for m in ruidos:
        partes.append(t[cur:m.start()])
        cur = m.end()
    partes.append(t[cur:])
    return " ".join("".join(partes).split())


def portadores_de_emocao(valor: str) -> List[str]:
    """Os sinais de emoção que um campo CARREGA por si só (Thaís, 2026-10-28):
    emoji, emoticon (:D, ^^, :3, B), <3...), marcação HTML (<b>...</b>, <i>,
    <3) e emoção escrita entre asteriscos (*sorri*, **abraça**). "Olá"
    sozinho não carrega nada -- é frio. Só detecta a PRESENÇA da emoção;
    se ela é positiva ou negativa, quem diz é o rótulo que a criadora marca."""
    valor = str(valor or "")
    achados = [c for c in valor if unicodedata.category(c) == "So"]
    achados += _EMOTICONS.findall(valor) + _MARCACAO_HTML.findall(valor) + _EMOCAO_ESCRITA.findall(valor)
    return achados


def chave_temp(rotulo: str, valor: str) -> str:
    return f"{rotulo}:{valor.strip()}"


def chave_temp_bloco(bloco_id, rotulo: str, valor: str) -> str:
    """O rótulo é DO BLOCO (Thaís, 2026-11-09): o 😳 do bloco 5 é decidido junto com o
    texto e o contexto do bloco 5 -- outro bloco com 😳 decide o dele. "Não existe
    Palavra 1 = positivo e Palavra 2 = negativo. É algo mais atômico." """
    return f"{bloco_id}|{rotulo}:{valor.strip()}"


def valores_avaliados_temp(bloco: dict, lado: str) -> Tuple[Dict[str, str], bool]:
    """Os valores de cada campo do lado, com a reação escrita DENTRO do texto (emoji,
    emoticon, HTML, **reação**) virando a reação do lado quando o campo de reação está vazio."""
    valores = valores_do_lado_temp(bloco, lado)
    fam_reacao = FAM_REACAO_TEMP[lado]
    fams_texto = FAMS_TEXTO_TEMP_ENTRADA if lado == "entrada" else FAMS_TEXTO_TEMP_SAIDA
    sinais_no_texto = [p for fam in fams_texto for p in portadores_de_emocao(valores.get(fam, ""))]
    escrita = _vazio(valores.get(fam_reacao, "")) and bool(sinais_no_texto)
    if escrita:
        valores[fam_reacao] = " ".join(dict.fromkeys(sinais_no_texto))
    return valores, escrita


def migrar_registro_por_bloco(blocos: List[dict], registro: Dict[str, str]) -> int:
    """Uma vez só: cada rótulo antigo (que valia pra todos os blocos) vira o ponto de
    partida de CADA bloco onde aparece hoje. Os antigos ficam (só pras mensagens soltas)."""
    novos = 0
    for b in blocos:
        for lado in ("entrada", "saida"):
            valores, _ = valores_avaliados_temp(b, lado)
            for fam, valor in valores.items():
                if _vazio(valor):
                    continue
                antigo = registro.get(chave_temp(fam, valor))
                k = chave_temp_bloco(b["bloco_id"], fam, valor)
                if antigo and k not in registro:
                    registro[k] = antigo
                    novos += 1
    registro["_versao"] = "por_bloco"
    return novos


def valores_do_lado_temp(bloco: dict, lado: str) -> Dict[str, str]:
    if lado == "entrada":
        e = bloco["entrada"]
        texe, faden, tefe = dividir_travessao(e.get("texto", ""))
        return {"TEXE": texe, "FADEN": faden, "TEFE": tefe, "RE": e.get("reacao", ""), "CE": e.get("contexto", ""),
                "PIDE": e.get("pensamento_interno", "")}
    s = bloco["saidas"][0]
    texto_saida = (s.get("textos") or [""])[0]
    tedsa, fades, tefsa = dividir_travessao(texto_saida)
    return {"TEDSA": tedsa, "FADES": fades, "TEFSA": tefsa, "RS": s.get("reacao", ""), "CS": s.get("contexto", ""),
            "PIDS": s.get("pensamento_interno", "")}


def avaliar_lado_temp(bloco: dict, lado: str, registro: Dict[str, str], contexto_palpite: dict | None = None) -> Dict[str, object]:
    pesos = PESOS_TEMP_ENTRADA if lado == "entrada" else PESOS_TEMP_SAIDA
    fam_reacao = FAM_REACAO_TEMP[lado]
    fams_texto = FAMS_TEXTO_TEMP_ENTRADA if lado == "entrada" else FAMS_TEXTO_TEMP_SAIDA
    # Emoji, emoticon, HTML e **reação escrita** dentro do texto são REAÇÕES
    # escritas de outro jeito ("Olá *sorri*" vale o mesmo que "Olá :D"). Se o
    # campo de reação estiver vazio, eles viram a reação desse lado.
    valores, reacao_escrita_no_texto = valores_avaliados_temp(bloco, lado)
    bloco_id = bloco.get("bloco_id")
    detalhe = []
    pendentes = []
    for fam, peso in pesos.items():
        valor = valores.get(fam, "")
        if _vazio(valor) or _normalizar(str(valor)) == "confirmado pela criadora":  # o selo não é dado (nunca conta)
            detalhe.append({"fam": fam, "valor": "", "peso": peso, "estado": "vazio", "contribuicao": 0})
            continue
        # o rótulo é DO BLOCO. 2026-11-26 (Thaís: "Tire todos"): o rótulo SOLTO (um ":3" sem o texto e o contexto dele) saiu --
        # um bloco de mentira, sem id (a revisão), fica com o campo a definir até virar bloco
        k = chave_temp_bloco(bloco_id, fam, valor) if bloco_id is not None else chave_temp(fam, valor)
        estado = registro.get(k) if bloco_id is not None else None
        if estado is None:
            if not (fam == fam_reacao and reacao_escrita_no_texto):
                pendentes.append((fam, valor))
            # sem rótulo ainda: a reação sempre CARREGA emoção (só falta dizer
            # qual); contexto/pensamento com emoji, *emoção escrita* etc.
            # também. Texto puro ("Olá" sozinho) não carrega nada -- é frio, e
            # os sinais dentro dele já contam como reação.
            carrega = fam == fam_reacao or (fam not in fams_texto and bool(portadores_de_emocao(valor)))
            detalhe.append({"fam": fam, "valor": valor, "peso": peso, "contribuicao": 0, "chave": k,
                            "estado": "emoção a definir" if carrega else "pendente",
                            **({"nota": "reação escrita dentro do texto"} if fam == fam_reacao and reacao_escrita_no_texto else {})})
            continue
        detalhe.append({"fam": fam, "valor": valor, "peso": peso, "estado": estado, "contribuicao": 0, "chave": k})

    # quanto de EMOÇÃO tem esse lado: campo com emoção (positivo, negativo ou
    # ainda a definir) soma o peso dele; neutro é razão; sem nada = frio.
    # O TEXTO soma o peso dele só por estar ali (Thaís, 2026-10-28: "é 15 do
    # texto pois ele é TEXE") -- mesmo sem fala nem parágrafo depois.
    # 2026-11-11 (Thaís): "o emoji SEMPRE conta como emoção, o que ela significa é que temos que definir -- e não é
    # só o emoji, é a emoção descrita ** e o html tipo :D". Então um sinal de emoção rotulado "neutro" continua
    # sendo EMOÇÃO (pesa na temperatura); o "neutro" só diz o SENTIMENTO dele. Neutro sem sinal nenhum = razão.
    for item in detalhe:
        if item["estado"] == "neutro" and item["fam"] not in fams_texto and (
                item["fam"] == fam_reacao or portadores_de_emocao(item["valor"])):
            item["sinal_neutro"] = True
    emotivo_ = lambda item: item["estado"] in ("positivo", "negativo", "emoção a definir") or item.get("sinal_neutro", False)
    # 2026-11-17 (Thaís, recado dckc7hotkt1uvpex0rhp): "o texto é 15, a reação é 15, o contexto MESMO NEUTRO é 10, o
    # pensamento 30. Logo não tem como tudo ficar em 30% mesmo quando há fatores de neutralidade." -> TODO campo preenchido
    # soma o peso dele (neutro é dado, não ausência); só o campo vazio soma 0. Continua só somando, nunca dividindo.
    for item in detalhe:
        item["contribuicao"] = item["peso"] if item["estado"] != "vazio" else 0
    emocao_no_lado = any(emotivo_(item) for item in detalhe)
    estado_por_fam = {item["fam"]: item["estado"] for item in detalhe}
    estado_reacao = estado_por_fam.get(fam_reacao)
    bonus = []
    peso_por_rotulo = {"positivo": 0, "negativo": 0}
    if APLICAR_BONUS_FRASE_REACAO and estado_reacao in ("positivo", "negativo", "emoção a definir"):
        # texto sem emoção própria + reação emotiva: a reação empresta o tom (+5)
        for item in detalhe:
            if item["fam"] in fams_texto and item["estado"] in ("neutro", "pendente"):
                item["contribuicao"] += BONUS_NEUTRO_COM_REACAO
                if estado_reacao in peso_por_rotulo:
                    peso_por_rotulo[estado_reacao] += BONUS_NEUTRO_COM_REACAO
                bonus.append({"fam": item["fam"], "para": estado_reacao, "pontos": BONUS_NEUTRO_COM_REACAO})
    for item in detalhe:
        if item["estado"] in ("positivo", "negativo"):
            peso_por_rotulo[item["estado"]] += item["peso"]

    # SÓ SOMA, NUNCA DIVIDE (Thaís, 2026-10-28): os pesos de cada lado já
    # somam 100, então a soma direta dos pontos É a porcentagem. Neutro soma
    # 0, vazio soma 0. Ex. (dela): "Olá" 😊 + pensamento com emoção =
    # 15 (texto) + 15 (reação) + 5 (bônus) + 30 (pensamento) = 65.
    trajetoria, acumulado = [], 0
    for item in detalhe:
        acumulado += item["contribuicao"]
        trajetoria.append({"fam": item["fam"], "contribuicao": item["contribuicao"], "cumulativo": acumulado})
    temperatura = min(100, acumulado)
    # Texto FRIO: tem frase, mas nenhuma emoção no lado inteiro (nem emoji,
    # marcação, emoção escrita, nem reação) -- "cortou a vibe": FRIEZA_TEXTO
    # (30 = Esfriando). Pontuação não soma: só mostra que aquilo é um texto.
    # Sem frase nenhuma pra medir, fica 0 (Congelante).
    tem_texto = any(item["fam"] in fams_texto and item["estado"] != "vazio" for item in detalhe)
    frieza = tem_texto and not emocao_no_lado
    if frieza:
        temperatura = FRIEZA_TEXTO
        for item in detalhe:
            if item["fam"] in fams_texto and item["estado"] != "vazio":
                item["nota"] = "texto frio"
    zona, cor_zona = classificar_zona_temp(temperatura)
    pos, neg = peso_por_rotulo["positivo"], peso_por_rotulo["negativo"]
    if frieza:
        rotulo = "frieza"
    elif pos == neg == 0:
        # emoção que ela já disse ser neutra é neutra; só fica "a definir" o que ainda não tem rótulo
        rotulo = "a definir" if temperatura > 0 and any(i["estado"] == "emoção a definir" for i in detalhe) else "neutro"
    else:
        rotulo = "positivo" if pos > neg else "negativo" if neg > pos else "misto"
    motivo = (f"{len(pendentes)} campo(s) ainda sem rótulo -- os que carregam emoção já contam; "
              "falta você dizer qual emoção é") if pendentes else None
    # SEM CONTEXTO, NADA DE CHUTE (Thaís, 2026-09-22 / 2026-11-09): texto + emoção sem contexto
    # é NEUTRO -- o quanto de emoção existe (a temperatura) continua, mas QUAL emoção só se
    # decide quando o contexto desse lado existir. Até lá, o tom espera ela.
    # ...a não ser que ele CHUTE o contexto com o cosseno e o Báskara JUNTOS (Thaís, 2026-11-09:
    # "ele pode sim chutar contexto desde que o Báskara e o cosseno atuem juntos").
    sem_contexto = _vazio(valores.get("CE" if lado == "entrada" else "CS", "")) and not contexto_palpite
    if sem_contexto and rotulo not in ("frieza", "neutro"):
        rotulo = "neutro"
        motivo = "sem contexto ainda: o tom espera o contexto (texto + emoção sem contexto = neutro)" + (f" · {motivo}" if motivo else "")
    if contexto_palpite:
        motivo = (f"contexto por palpite: “{contexto_palpite['contexto']}” (do bloco {contexto_palpite['bloco_id']} · "
                  f"cosseno {contexto_palpite['cosseno']:.0%} + Báskara confirmou)") + (f" · {motivo}" if motivo else "")
    return {"temperatura": temperatura, "zona": zona, "cor_zona": cor_zona, "rotulo": rotulo, "motivo": motivo,
            "detalhe": detalhe, "pendentes": pendentes, "bonus": bonus, "trajetoria": trajetoria, "direcao": None,
            "sem_contexto": sem_contexto, "contexto_palpite": contexto_palpite,
            # o resultado do lado pela regra dela (a zona decide); o "rotulo" acima fica como o SENTIMENTO
            # (pelos rótulos dela em cada pedaço) -- é com ele que o Adam sabe se o 😢 é tristeza e acolhe
            "equilibrio": EQUILIBRIO_POR_ZONA.get(zona, "neutro"), "sentido_zona": SENTIDO_DA_ZONA.get(zona, "")}


# ────────────────────────────────────────────────────────────────────────
# AppINSEPA -- reúne motor neural + diálogo + Livro de Lux + temperatura
# em cima de UMA Persona. Cada réplica é uma Persona nova rodando a mesma
# classe -- nada aqui sabe o nome de nenhuma persona específica.
#
# `estado` (em todo método que recebe) é um mapeamento mutável tipo
# st.session_state -- guarda só o que é efêmero de uma sessão de
# conversa (pendências, modo Livro de Lux aberto); nunca é persistido em
# disco por si só.
# ────────────────────────────────────────────────────────────────────────
# ────────────────────────────────────────────────────────────────────────
# SINAPSES (2026-11-07). Pedido da Thaís: "mapeie todas as funções sinápticas
# necessárias pra ele aprender... faz ele entender, compreender e analisar o
# assunto". Elas funcionam como as do corpo: TODAS têm o mesmo formato (uma
# ligação de algo pra algo, com um peso) e fazem só três coisas:
#   disparar   -- o sinal passa pela ligação, na força do peso
#   fortalecer -- ligação usada (e não corrigida) ganha peso; corrigida perde
#   inibir     -- peso negativo segura um sinal errado (como a trava segura
#                 o tijolo); palavra que está em quase todo bloco não dispara
# De onde vêm as ligações:
#   * dos BLOCOS do IM, só lendo (palavra -> bloco, bloco -> contexto,
#     palavra -> emoção que ela rotulou). Mudam sozinhas quando o IM muda.
#   * da EXPERIÊNCIA com ela (ela confirma ou corrige) -- guardadas à parte,
#     no arquivo/coleção "sinapses", NUNCA dentro do IM.
#   * de SEMENTES: uma lista fechada inicial (ex.: "apaga" -> desfazer), como
#     ela quer -- primeiro a lista fechada, a liberdade vem com o aprendizado.
# Palavra entra sempre pela forma ALNULU. Tudo isto é do IDA: o IM continua
# respondendo pelo cosseno + Báskara de sempre.
# ────────────────────────────────────────────────────────────────────────
INTENCOES = ("chamado", "pergunta", "desfazer", "guardar", "saber", "saudacao", "agradecimento", "despedida", "conteudo")
NOME_INTENCAO = {"chamado": "um chamado", "pergunta": "uma pergunta", "desfazer": "um pedido pra desfazer",
                 "guardar": "um pedido pra guardar", "saber": "um pedido pra eu contar o que sei",
                 "saudacao": "uma saudação", "agradecimento": "um agradecimento", "despedida": "uma despedida",
                 "conteudo": "conteúdo pra eu aprender"}
# atos de conversa: ele responde do jeito que ELA já ensinou num bloco com o mesmo ato
ATOS_SOCIAIS = ("saudacao", "agradecimento", "despedida")
LIMIAR_INTENCAO = 1.0      # abaixo disso, nenhuma intenção dispara: é conteúdo
# quanto uma fala muda, NO TOTAL (dividido entre os traços que dispararam
# juntos -- senão uma frase longa mudaria muito mais que uma curta)
PASSO_CORRECAO = 1.0       # ela corrigiu: aquela fala passa a ser lida do jeito certo
PASSO_USO = 0.1            # leitura que ela NÃO corrigiu se fortalece um pouquinho
PASSO_ASSUNTO = 0.5        # ela disse que a fala era (ou não era) de um bloco
COBERTURA_MINIMA = 0.5     # pra dizer "entendi do que se trata", metade das palavras com assunto tem que ser conhecida
PESO_MAX_SINAPSE = 3.0
# pesos de cada campo do bloco na ligação palavra -> bloco: os pesos DELA
# (texto 15, contexto 10, pensamento 30), sobre 30
PESO_CAMPO_SINAPSE = {"texto": 15 / 30, "resposta": 15 / 30, "contexto": 10 / 30, "pensamento": 30 / 30}
_PALAVRAS_DE_PERGUNTA = ("qual", "quais", "quem", "como", "onde", "quando", "quanto", "quantos", "quantas", "porque", "porquê", "será")
_PALAVRAS_DE_PEDIDO = ("pode", "poderia", "consegue", "conseguiria", "quer", "vamos", "faz", "faça")


def _sementes_intencao() -> Dict[str, Dict[str, float]]:
    """A lista FECHADA inicial: traço da fala -> intenção, com peso. O Adam
    corrige isso com ela (as aprendidas somam por cima, nunca apagam)."""
    s: Dict[str, Dict[str, float]] = {}

    def liga(traco: str, intencao: str, peso: float) -> None:
        s.setdefault(traco, {})[intencao] = peso

    def par(a: str, b: str) -> str:
        return f"par:{alnulu_string(a)}_{alnulu_string(b)}"

    liga("so_nome", "chamado", 3.0)
    liga("tem_nome", "chamado", 0.5)
    # "consegue me ouvir?", "tá aí?", "tá me escutando?": é ver se ele está ali
    for w in ("ouvir", "ouve", "ouvindo", "escuta", "escutar", "escutando"):
        liga(f"p:{alnulu_string(w)}", "chamado", 1.5)
    for a, b in (("tá", "aí"), ("está", "aí"), ("ta", "ai"), ("cadê", "você")):
        liga(par(a, b), "chamado", 2.0)
    # saudação ("boa noite" também é saudação aqui -- é como ela cumprimenta)
    for w in ("oi", "oie", "olá", "ola", "opa", "salve", "eae", "hey"):
        liga(f"ini:{alnulu_string(w)}", "saudacao", 2.0)
    for a, b in (("e", "aí"), ("bom", "dia"), ("boa", "tarde"), ("boa", "noite")):
        liga(par(a, b), "saudacao", 2.0)
    for w in ("obrigada", "obrigado", "brigada", "brigado", "valeu", "agradeço", "grata", "grato"):
        liga(f"p:{alnulu_string(w)}", "agradecimento", 2.0)
    for w in ("tchau", "adeus", "tchauzinho"):
        liga(f"p:{alnulu_string(w)}", "despedida", 2.0)
    for a, b in (("até", "logo"), ("até", "mais"), ("até", "amanhã"), ("até", "depois")):
        liga(par(a, b), "despedida", 2.0)
    liga("fim:?", "pergunta", 1.0)
    for w in _PALAVRAS_DE_PERGUNTA:
        liga(f"ini:{alnulu_string(w)}", "pergunta", 0.8)
        liga(f"ini:{alnulu_string(w)}", "desfazer", -1.0)  # inibe: PERGUNTAR sobre apagar não é pedir pra apagar
    liga(par("o", "que"), "pergunta", 0.8)
    for w in _PALAVRAS_DE_PEDIDO:
        liga(f"ini:{alnulu_string(w)}", "pergunta", 0.6)
    for w in ("apaga", "apagar", "apague", "desfaz", "desfazer", "desfaça", "descarta", "descartar", "descarte", "errei"):
        liga(f"p:{alnulu_string(w)}", "desfazer", 2.0)
    for a, b in (("não", "era"), ("não", "guarda"), ("não", "guarde"), ("não", "salva"), ("joga", "fora"), ("tira", "isso")):
        liga(par(a, b), "desfazer", 2.0)
    for a, b in (("pode", "guardar"), ("guarda", "assim"), ("guardar", "assim"), ("pode", "salvar"), ("salva", "assim"),
                 ("pode", "aprender"), ("aprende", "assim"), ("assim", "mesmo"), ("bom", "assim"),
                 ("guarda", "todos"), ("guardar", "todos"), ("salva", "todos"), ("guarda", "tudo"), ("guardar", "tudo"),
                 ("salva", "isso"), ("salvar", "isso"), ("guarda", "isso"), ("guardar", "isso"), ("pode", "salvar")):
        liga(par(a, b), "guardar", 2.0)
    for a, b in (("você", "sabe"), ("sabe", "sobre"), ("me", "fala"), ("me", "conta"), ("fala", "sobre"), ("conta", "sobre"),
                 ("me", "explica"), ("sabe", "de"), ("fala", "de")):
        liga(par(a, b), "saber", 1.5)
    return s


SEMENTES_INTENCAO = _sementes_intencao()


def tracos_da_fala(texto: str, nomes: set) -> Tuple[List[str], Dict[str, str]]:
    """O que dispara nas sinapses de intenção: cada palavra (forma ALNULU), a
    primeira palavra, cada par de palavras vizinhas, a pergunta no fim e o
    'só o nome dele'. Devolve também a grafia de cada traço (pra mostrar)."""
    palavras = [w for w in tokenizar(texto) if _e_palavra(w)]
    formas = [alnulu_string(w) for w in palavras]
    tracos, grafia = [], {}
    for w, f in zip(palavras, formas):
        tracos.append(f"p:{f}")
        grafia[f"p:{f}"] = w.lower()
    if formas:
        tracos.append(f"ini:{formas[0]}")
        grafia[f"ini:{formas[0]}"] = f"começa com “{palavras[0].lower()}”"
    for (wa, a), (wb, b) in zip(zip(palavras, formas), list(zip(palavras, formas))[1:]):
        tracos.append(f"par:{a}_{b}")
        grafia[f"par:{a}_{b}"] = f"{wa.lower()} {wb.lower()}"
    if re.search(r"\?(?:\s+\S{1,3})?[^\w]*$", (texto or "").strip()):  # "Qual é a boa Adão? B)": o emoticon não esconde o "?"
        tracos.append("fim:?")
        grafia["fim:?"] = "termina em “?”"
    if palavras and all(_normalizar(w) in nomes for w in palavras):
        tracos.append("so_nome")
        grafia["so_nome"] = "só o meu nome"
    elif any(_normalizar(w) in nomes for w in palavras):
        tracos.append("tem_nome")
        grafia["tem_nome"] = "fala o meu nome"
    return list(dict.fromkeys(tracos)), grafia


def disparar_intencao(tracos: List[str], aprendidas: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Soma o que cada traço manda pra cada intenção (sementes + o que ele
    aprendeu com ela). Peso negativo inibe."""
    placar = {i: 0.0 for i in INTENCOES}
    for t in tracos:
        for fonte in (SEMENTES_INTENCAO.get(t, {}), aprendidas.get(t, {})):
            for intencao, w in fonte.items():
                placar[intencao] = placar.get(intencao, 0.0) + w
    return placar


def escolher_intencao(placar: Dict[str, float]) -> Tuple[str, float]:
    candidatas = {i: v for i, v in placar.items() if i != "conteudo"}
    melhor = max(candidatas, key=candidatas.get)
    forca = candidatas[melhor] - max(0.0, placar.get("conteudo", 0.0))
    if forca < LIMIAR_INTENCAO:
        return "conteudo", forca
    return melhor, forca


# ────────────────────────────────────────────────────────────────────────
# REDE DE INTENÇÃO (2026-11-08). Thaís: "transforme as funções em uma rede
# neural pra valer… pra ele poder se consertar". ENTENDER deixa de ser só a
# tabela de pesos (que continua, como REFLEXO rápido) e passa a ter uma rede
# treinada de verdade:
#   * cada token entra pelos NÚMEROS DO ALNULU (alnulu_vetor) -- letra por
#     letra; pontuação e emoji entram na faixa própria deles. Sem hash, sem
#     tabela por palavra, sem comparar blocos por embedding;
#   * a ordem importa (GRU nos dois sentidos) -- "não era" ≠ "era não";
#   * aprende com exemplos que vêm dos BLOCOS DELA e das CORREÇÕES DELA;
#   * se conserta: cada retreino é testado contra tudo o que ela já corrigiu;
#     se esquecer alguma correção, volta pra versão anterior sozinho.
# ────────────────────────────────────────────────────────────────────────
MAX_TOKENS_INTENCAO = 40
TAM_TOKEN_INTENCAO = TAM_ALNULU + 2  # forma ALNULU + "é o meu nome" + "é a primeira palavra"
CONFIANCA_REDE_INTENCAO = 0.9        # a rede só passa por cima do reflexo (quando ele está em dúvida) se tiver muita certeza
REDE_PODE_DECIDIR = ("chamado", "saudacao", "agradecimento", "despedida")  # errar aqui é inofensivo


class RedeIntencao(nn.Module):
    """Convoluções sobre a sequência de tokens (a ordem conta: cada filtro olha
    a palavra com as vizinhas -- "não era" ≠ "era não"). Pequena e rápida de
    propósito: retreina em segundos a cada correção dela."""
    def __init__(self, n_intencoes: int = len(INTENCOES), dim: int = 48):
        super().__init__()
        self.entrada = nn.Linear(TAM_TOKEN_INTENCAO, dim)
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, padding=1)
        self.saida = nn.Linear(2 * dim, n_intencoes)

    def forward(self, x: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.entrada(x)).transpose(1, 2)
        h = torch.relu(self.conv2(torch.relu(self.conv1(h)))).transpose(1, 2)
        m = mascara.unsqueeze(-1)
        media = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        maximo = (h + (m - 1.0) * 1e4).max(1).values  # o traço mais forte da fala também conta ("apagar" no meio da frase)
        return self.saida(torch.cat([media, maximo], dim=-1))


def variantes_de_digitacao(frase: str, n: int = 3, semente: int = 0) -> List[str]:
    """Jeitos reais de digitar a mesma coisa (letra repetida, letra comida,
    tudo minúsculo, sem pontuação) -- pra rede aprender a FORMA, não decorar."""
    import random
    rnd = random.Random(f"{frase}|{semente}")
    saida = {frase.lower(), re.sub(r"[^\w\s]", "", frase).strip()}
    palavras = frase.split()
    for _ in range(n):
        if not palavras:
            break
        k = rnd.randrange(len(palavras))
        w = palavras[k]
        letras = [i for i, c in enumerate(w) if c.isalpha()]
        if not letras:
            continue
        i = rnd.choice(letras)
        w2 = w[:i + 1] + w[i] + w[i + 1:] if rnd.random() < 0.5 else (w[:i] + w[i + 1:] if len(letras) > 3 else w + w[-1])
        saida.add(" ".join(palavras[:k] + [w2] + palavras[k + 1:]))
    saida.discard(frase)
    saida.discard("")
    return sorted(saida)


def tensor_da_fala(texto: str, nomes: set) -> torch.Tensor:
    tokens = [t for t in tokenizar(texto) if t.strip()][:MAX_TOKENS_INTENCAO] or ["."]
    linhas = [alnulu_vetor(t) + [1.0 if _normalizar(t) in nomes else 0.0, 1.0 if i == 0 else 0.0] for i, t in enumerate(tokens)]
    return torch.tensor(linhas, dtype=torch.float)


def _lote_intencao(textos: List[str], nomes: set) -> Tuple[torch.Tensor, torch.Tensor]:
    seqs = [tensor_da_fala(t, nomes) for t in textos]
    n = max(s.shape[0] for s in seqs)
    x = torch.zeros(len(seqs), n, TAM_TOKEN_INTENCAO)
    m = torch.zeros(len(seqs), n)
    for i, s in enumerate(seqs):
        x[i, :s.shape[0]] = s
        m[i, :s.shape[0]] = 1.0
    return x, m


def treinar_rede_intencao(exemplos: List[dict], nomes: set, base: "RedeIntencao | None" = None,
                          epocas: int = 300, semente: int = 0) -> "RedeIntencao":
    """exemplos: [{"texto", "intencao", "peso"}]. As correções dela pesam mais."""
    torch.manual_seed(semente)
    rede = RedeIntencao()
    if base is not None:
        rede.load_state_dict(base.state_dict())
    x, m = _lote_intencao([e["texto"] for e in exemplos], nomes)
    y = torch.tensor([INTENCOES.index(e["intencao"]) for e in exemplos])
    w = torch.tensor([float(e.get("peso", 1.0)) for e in exemplos])
    opt = torch.optim.Adam(rede.parameters(), lr=1e-2)
    rede.train()
    for _ in range(epocas):
        opt.zero_grad()
        perda = (F.cross_entropy(rede(x, m), y, reduction="none") * w).sum() / w.sum()
        perda.backward()
        opt.step()
    rede.eval()
    return rede


def prever_intencao(rede: "RedeIntencao", texto: str, nomes: set) -> Dict[str, float]:
    with torch.no_grad():
        x, m = _lote_intencao([texto], nomes)
        p = torch.softmax(rede(x, m), dim=-1)[0]
    return {i: float(p[k]) for k, i in enumerate(INTENCOES)}


def acertos_intencao(rede: "RedeIntencao", exemplos: List[dict], nomes: set) -> Tuple[int, List[dict]]:
    if not exemplos:
        return 0, []
    with torch.no_grad():
        x, m = _lote_intencao([e["texto"] for e in exemplos], nomes)
        pred = rede(x, m).argmax(-1).tolist()
    erros = [e for e, k in zip(exemplos, pred) if INTENCOES[k] != e["intencao"]]
    return len(exemplos) - len(erros), erros


# Frases de MECÂNICA de conversa (não são conteúdo nem visão de mundo -- só o
# jeito de chamar, pedir, desfazer, guardar, agradecer, se despedir). Conteúdo,
# perguntas e saudações vêm principalmente dos blocos DELA.
MECANICA_INTENCAO = {
    "chamado": ["Adam?", "Adam...", "Adão?", "Adam", "Tá aí?", "Você tá aí?", "Consegue me ouvir?", "Tá me ouvindo, Adam?",
                "Você me escuta?", "Cadê você?", "Adam, tá aí?", "Me ouve?"],
    "desfazer": ["Descarta", "Apaga isso", "Pode apagar", "Não era isso", "Errei", "Desfaz", "Joga fora", "Tira isso",
                 "Não guarda isso", "Apaga o que eu disse", "Desfaz o que você guardou", "Não salva"],
    "guardar": ["Pode guardar", "Guarda assim", "Pode salvar", "Pode aprender", "Assim mesmo", "Tá bom assim",
                "Pode guardar todos", "Guarda tudo", "Salva assim", "Aprende assim"],
    "saber": ["O que você sabe sobre isso?", "Me fala sobre você", "Me conta o que você sabe", "Me explica isso",
              "Fala sobre isso", "O que você sabe de mim?", "Me conta sobre o seu ateliê"],
    "agradecimento": ["Obrigada", "Obrigada, Adam", "Valeu", "Valeu Adam!", "Brigada", "Muito obrigada", "Obrigado"],
    "despedida": ["Tchau", "Tchau Adam", "Até logo", "Até amanhã", "Até mais, Adam", "Tchauzinho"],
    "saudacao": ["Oi", "Oi Adam", "Oie", "Bom dia", "Boa tarde", "Boa noite", "Boa noite, Adam", "Olá"],
    "pergunta": ["Como eu apago um bloco?", "Por que isso aconteceu?", "Qual é o próximo passo?", "Onde fica isso?"],
    "conteudo": ["Sim", "Não", "Talvez"],  # o resto do "conteúdo" vem dos blocos dela (respostas, contextos, pensamentos)
}


def _frase_inicial(texto: str) -> str:
    return re.split(r"(?<=[.!?…])\s+", (texto or "").strip())[0]


# ---- FRASES-CHAVE (Thaís: o pensamento -- e o contexto -- se leem por FRASES-CHAVE, cortadas na
# pontuação, nunca por palavras soltas: "a complexidade + o ALNULU ajuda o Adam a rastrear melhor o
# assunto"). A comparação é pela FORMA ALNULU (acentuada = letra base), não pela grafia.
MIN_COSSENO_FRASE_CHAVE = 0.70      # a frase da mensagem se parece com a frase-chave inteira
MIN_COBERTURA_FRASE_CHAVE = 0.60    # ...ou a frase-chave aparece quase inteira dentro da mensagem


def frases_chave(texto: str) -> List[str]:
    """Corta nas pontuações (cada pontuação já é um token no INSEPA); fica com os pedaços de 2+ palavras."""
    pedacos = re.split(r"[.!?…;:,—\"“”()]+", str(texto or ""))
    return [p.strip() for p in pedacos if len([w for w in tokenizar(p) if _e_palavra(w)]) >= 2]


def cosseno_alnulu(a: str, b: str) -> float:
    fa = _Counter(alnulu_string(w) for w in tokenizar(a) if _e_palavra(w))
    fb = _Counter(alnulu_string(w) for w in tokenizar(b) if _e_palavra(w))
    if not fa or not fb:
        return 0.0
    num = sum(fa[k] * fb.get(k, 0) for k in fa)
    return num / (math.sqrt(sum(v * v for v in fa.values())) * math.sqrt(sum(v * v for v in fb.values())))


class AppINSEPA:
    def __init__(self, persona: Persona, mongo: MongoINSEPA | None = None):
        self.persona = persona
        self.mongo = mongo or MongoINSEPA(persona)
        self.model: RedeINSEPA | None = None
        self.progresso = None  # a barra de carregamento da tela, se houver: progresso(fração 0..1, o que ele está fazendo)
        self.recarregar()
        self.comandos = self.carregar_comandos()
        self.ida = self.carregar_ida()

    def _avisar(self, fracao: float, texto: str) -> None:
        """2026-11-24 (Thaís: “no enviar livros pode deixar uma barra de carregamento?”): conta pra tela quanto já foi e o
        que ele está fazendo. Sem tela (testes, scripts), não faz nada; um erro na barra nunca trava o Adam."""
        if self.progresso:
            try:
                self.progresso(max(0.0, min(1.0, float(fracao))), texto)
            except Exception:
                pass

    # ---- comandos reconhecidos por julgamento (degrau 1 da autonomia) ---
    def _comandos_canonicos(self) -> Dict[str, List[str]]:
        return {
            "cancelar": list(FRASES_CANCELAR),
            "revisar": list(FRASES_SEM_TAREFA),
            "sim": list(_SIM),
            "nao": list(_NAO),
            "abrir_livro": list(self.persona.gatilhos_abrir_livro),
        }

    def _ler_variantes_comandos(self) -> Dict[str, List[str]]:
        do_mongo = self.mongo.carregar_comandos()
        if do_mongo is not None:
            return do_mongo
        if self.persona.arquivo_comandos.exists():
            return json.loads(self.persona.arquivo_comandos.read_text(encoding="utf-8"))
        return {}

    def carregar_comandos(self) -> Dict[str, List[str]]:
        canonicos = self._comandos_canonicos()
        variantes = self._ler_variantes_comandos()
        return {nome: frases + [v for v in variantes.get(nome, []) if v not in frases] for nome, frases in canonicos.items()}

    def registrar_variante_comando(self, nome_comando: str, texto: str) -> None:
        """Uma leitura de ALTA confiança vira sinônimo exato permanente do
        comando -- nunca uma leitura duvidosa. Mesmo princípio dos Multivars
        de conteúdo: o score nunca fica guardado como se fosse regra, só a
        frase exata, depois de confiança suficiente."""
        variantes = self._ler_variantes_comandos()
        lista = variantes.setdefault(nome_comando, [])
        if texto in lista or texto in self._comandos_canonicos().get(nome_comando, []):
            return
        lista.append(texto)
        self.mongo.salvar_comandos(variantes)
        arq = self.persona.arquivo_comandos
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(variantes, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)
        self.comandos = self.carregar_comandos()

    # ---- carregamento / corpus ----------------------------------------
    def carregar_memoria(self) -> dict:
        do_mongo = self.mongo.carregar_memoria()
        if do_mongo is not None:
            return do_mongo
        return json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))

    def recarregar(self) -> None:
        self.memoria = self.carregar_memoria()
        # 2026-11-14 (Thaís: "a gente não precisa de um universo à parte de funções… podemos só acrescentar blocos dentro do
        # 0"): os blocos de função moram NO UNIVERSO 0, na mesma sequência de marcadores (0.1, 0.2… -- nenhum índice se
        # repete; o IDA é o 0.0, com 0.01, 0.02…, porque deriva do 0). Aqui eles só são SEPARADOS pra leitura: os da
        # conversa (que o cérebro treina e o reconhecimento usa) e os de função de sistema (falas, gatilhos, lições).
        # (o universo "funcoes" antigo, se ainda existir antes da migração, é lido junto)
        self.universo_id = next(k for k in self.memoria["IM"] if k != UNIVERSO_FUNCOES)
        todos = self.memoria["IM"][self.universo_id]["blocos"]
        self.blocos_funcao = [b for b in todos if eh_bloco_de_sistema(b)] + \
            list((self.memoria["IM"].get(UNIVERSO_FUNCOES) or {}).get("blocos", []))
        self.blocos = [b for b in todos if not eh_bloco_de_sistema(b)]
        self.sequencias = [sequencia_do_bloco(b) for b in self.blocos]
        # teto de posição = o maior marcador real do IM e do IDA, com folga
        # pra crescer -- os marcadores contam o universo inteiro (0.1 até o
        # último), então o teto nunca pode ser um número fixo.
        maior = max([t.marker_idx for s in self.sequencias for t in s]
                    + [t.marker_idx for b in self.carregar_ida().get("blocos", []) for t in sequencia_do_bloco(b)] + [0])
        self.persona.max_marker_idx = max(self.persona.max_marker_idx, 2 * maior + 64)
        self.vocab = montar_vocabulario(self.sequencias)
        self.forma_para_palavra = montar_forma_para_palavra(self.sequencias)
        self.idx_para_palavra = {i: self.forma_para_palavra.get(f, f) for f, i in self.vocab.items()}
        self.mapa_bloco = {b["bloco_id"]: i for i, b in enumerate(self.blocos)}
        self.cofre = self._montar_cofre()
        # 2026-11-26: o COFRE DAS FUNÇÕES -- um bloco de função com gatilho só abre pela chave dele (texto + reação)
        self._blocos_gatilho = [b for b in self.blocos_funcao if (b.get("funcao") or {}).get("gatilho")]
        self.cofre_funcoes = self._montar_cofre(self._blocos_gatilho)
        # 2026-11-26: o COFRE DAS FALAS -- um bloco de fala só fala quando a CHAVE INTERNA da situação (a entrada dele, texto
        # + reação) abre a porta dele. Blocos com a mesma entrada (a mesma situação, várias falas) abrem juntos: o humor escolhe.
        self._blocos_fala = [b for b in self.blocos_funcao
                             if not (b.get("funcao") or {}).get("gatilho") and (b.get("funcao") or {}).get("nome") != "licao"]
        self.cofre_falas = self._montar_cofre(self._blocos_fala)
        _chave_b = lambda b: (chave_do_texto(b["entrada"].get("texto", "")), chave_da_reacao(b["entrada"].get("reacao", "")))
        _grupos: Dict[tuple, List[dict]] = {}
        for b in self._blocos_fala:
            _grupos.setdefault(_chave_b(b), []).append(b)
        self._portas_das_falas = [_grupos[_chave_b(b)] for b in self._blocos_fala]
        self.tensores = [montar_tensores(seq, self.vocab) for seq in self.sequencias]
        self.rotulo_para_formas = montar_rotulo_para_formas(self.sequencias)
        self._montar_indice_de_marcadores()

    def _montar_indice_de_marcadores(self) -> None:
        """2026-12-15 (Thaís: "o INDICE SEQUENCIAL DE PALAVRAS que deveria ser palavra + marcador baseado no ÍNDICE MÃE"; "é
        mais fácil buscar dentro de 468 blocos por similaridade… ou simplesmente olhar as coordenadas?"): cada marcador do
        universo aponta direto pro bloco dele -- achar um bloco é olhar a coordenada, nunca varrer nem comparar."""
        todos = self.memoria["IM"][self.universo_id]["blocos"]
        self._indice_marcadores: Dict[int, dict] = {}
        self._fim_da_saida: Dict[int, dict] = {}
        for b in todos:
            for lado in (b["entrada"], b["saidas"][0]):
                for m in (lado.get("tokens", {}).get("TOTAL") or []):
                    self._indice_marcadores[int(str(m).split(".", 1)[1])] = b
            fim = (b["saidas"][0].get("tokens", {}).get("TOTAL") or [None])[-1]
            if fim:
                self._fim_da_saida[int(str(fim).split(".", 1)[1])] = b

    def _bloco_pelo_marcador(self, marcador) -> dict | None:
        """O bloco dono daquela coordenada (0.18, 18 ou "0.18")."""
        try:
            m = int(str(marcador).split(".", 1)[1]) if "." in str(marcador) else int(marcador)
        except (TypeError, ValueError):
            return None
        return (getattr(self, "_indice_marcadores", None) or {}).get(m)

    @staticmethod
    def _inicio_do_bloco(b: dict) -> str | None:
        """A primeira coordenada da entrada do bloco (o começo da chave)."""
        return (b["entrada"].get("tokens", {}).get("TOTAL") or [None])[0]

    def _ultima_fala_bloco(self) -> dict | None:
        """O bloco da ÚLTIMA fala dele, pela coordenada onde a saída dela termina (estado["ultima_fala_adam"]["marcador"]).
        Se a coordenada não bate mais com aquele bloco (o universo foi renumerado no meio), não há fala ativa."""
        ult = (getattr(self, "_estado_atual", None) or {}).get("ultima_fala_adam") or {}
        b = (getattr(self, "_fim_da_saida", None) or {}).get(ult.get("marcador"))
        return b if b is not None and b["bloco_id"] == ult.get("bloco_id") else None

    def definir_modelo(self, model: RedeINSEPA) -> None:
        self.model = model

    def assinatura_corpus(self) -> str:
        """Uma 'impressão digital' do corpus+hiperparâmetros atuais. Serve
        tanto pra saber se o checkpoint em disco ainda vale quanto pra ser
        chave de cache (quem usa esse valor como chave nunca fica com um
        modelo velho -- muda o corpus, muda a assinatura, invalida sozinho,
        não importa se a mudança veio de dentro do app ou de um script por
        fora enquanto ele estava rodando). Entra o CONTEÚDO de cada token
        (forma + rótulo), não só o tamanho: a rede memoriza o texto exato e
        a localização do bloco vem do contexto/pensamento dele, então mudar
        uma palavra sem mudar o tamanho também precisa retreinar. A escala da
        localização entra de propósito: pesos treinados só fazem sentido
        junto da escala usada no treino."""
        p = self.persona
        conteudo = str([[(alnulu_string(t.palavra), t.rotulo) for t in seq] for seq in self.sequencias])
        conteudo += str([(s[0].raiz.contexto, s[0].raiz.pensamento) for s in self.sequencias if s and s[0].raiz])
        conteudo += "|fora_do_treino=" + str([b["bloco_id"] for b in self.blocos if self._so_vocabulario(b)])
        return hashlib.sha256(
            (str(sorted(self.vocab.items())) + conteudo + f"|cimento={p.escala_cimento}|tijolo={p.escala_tijolo}|raio={p.raio_tijolo}|v12-temperatura|{LEITURA_CEREBRO}").encode("utf-8")
        ).hexdigest()

    BLOCOS_ANTERIORES_NO_ACOPLAMENTO = 3  # Thaís, 2026-10-28: "só os 3 blocos anteriores ao novo"
    # 2026-11-24: eu tinha tirado os blocos de CONTOS e LIVROS do treino do cérebro, entendendo errado o "não podemos aumentar a
    # quantidade de dados de treinamento". Ela corrigiu: "Eles entram sim. Mas uma vez que forem treinados não precisa
    # retreinar tudo" -- ou seja, contos SÃO treinados, uma vez, quando entram (o acoplamento só treina o novo + os 3
    # anteriores; o concreto não é retreinado). A lista fica vazia (o mecanismo fica, sem excluir nada).
    ORIGENS_SO_VOCABULARIO: set = set()

    def _so_vocabulario(self, b: dict) -> bool:
        # 2026-12-17 (Thaís: "As sementes ficam de fora porque de novo você tem a voz do mundo e eu quero ouvir e expandir a
        # voz do meu ânimus"): o que eu escrevi e espera a avaliação dela não é treinado -- entra quando ela aprova ou edita
        meta = b.get("meta") or {}
        return meta.get("origem") in self.ORIGENS_SO_VOCABULARIO or bool(meta.get("aguarda_avaliacao_dela"))

    def _tensores_de_treino(self) -> list:
        return [t for t, b in zip(self.tensores, self.blocos) if not self._so_vocabulario(b)]

    def _sequencias_de_treino(self) -> list:
        return [s for s, b in zip(self.sequencias, self.blocos) if not self._so_vocabulario(b)]

    @staticmethod
    def bloco_concreto(bloco: dict) -> bool:
        """Conhecimento concreto (Thaís, 2026-10-28): o bloco está no IM com
        todos os campos completos, com dado de verdade em vez de ponto
        neutro. O que não é concreto é palpite."""
        return not campos_faltando(bloco)

    def _impressoes_dos_blocos(self) -> Dict[int, str]:
        """Uma impressão digital do CONTEÚDO de cada bloco (formas, rótulos,
        contexto e pensamento inteiros). O marcador não entra: quando um
        bloco anterior cresce, os de depois são renumerados, mas o conteúdo
        deles não mudou -- não são "dado novo"."""
        impressoes = {}
        for b, seq in zip(self.blocos, self.sequencias):
            conteudo = str([(alnulu_string(t.palavra), t.rotulo) for t in seq])
            if seq and seq[0].raiz:
                conteudo += f"|{seq[0].raiz.contexto}|{seq[0].raiz.pensamento}"
            if self._so_vocabulario(b):  # quando ela aprova, a impressão muda e o bloco entra no cérebro (no pedacinho dele)
                conteudo += "|fora_do_treino"
            impressoes[b["bloco_id"]] = hashlib.sha256(conteudo.encode("utf-8")).hexdigest()
        return impressoes

    def blocos_em_analise(self, impressoes_antigas: Dict[int, str]) -> List[int]:
        """O que o cérebro precisa analisar quando o corpus muda: o bloco novo
        ou editado (impressão diferente) e os 3 blocos ANTERIORES a ele na
        ordem do IM. O resto -- conhecimento já validado -- não é tocado."""
        atuais = self._impressoes_dos_blocos()
        ordem = [b["bloco_id"] for b in self.blocos]
        so_vocab = {b["bloco_id"] for b in self.blocos if self._so_vocabulario(b)}  # conto/livro não puxa nem os vizinhos pro treino
        mudados = [bid for bid in ordem if impressoes_antigas.get(bid) != atuais[bid] and bid not in so_vocab]
        em_analise = set()
        for bid in mudados:
            i = ordem.index(bid)
            em_analise.update(ordem[max(0, i - self.BLOCOS_ANTERIORES_NO_ACOPLAMENTO):i + 1])
        return [bid for bid in ordem if bid in em_analise]

    def _acoplar(self, ck: dict) -> RedeINSEPA | None:
        """Acopla o que mudou ao cérebro que já existe, sem demolir o muro:
          - parte dos pesos salvos; a camada de saída é refeita POR FORMA
            ALNULU (palavra nova muda a posição das antigas no vocabulário --
            sem isso a rede trocaria as palavras entre si);
          - a parte que decide ONDE fica cada tijolo (cimento e limite) fica
            TRAVADA: o tijolo novo cai no lugar dele pelo próprio contexto e
            pensamento, e nenhum outro tijolo se mexe;
          - confere os blocos em análise (o novo/editado + os 3 anteriores) e treina só o PEDACINHO de quem não
            repete o que ela escreveu (2026-12-17).
        Devolve None quando não dá pra acoplar (aí treina do zero)."""
        vocab_antigo = ck.get("vocab")
        impressoes_antigas = ck.get("blocos")
        if not vocab_antigo or impressoes_antigas is None or ck.get("leitura") != LEITURA_CEREBRO:
            return None  # cérebro que lia o número global do marcador: não dá pra acoplar, monta do começo (uma vez)
        antigas = {int(k): v for k, v in impressoes_antigas.items()}
        atuais = self._impressoes_dos_blocos()
        em_analise = self.blocos_em_analise(antigas)
        em_analise = [bid for bid in em_analise if not self._so_vocabulario(self.blocos[self.mapa_bloco[bid]])]  # conto/livro: sem treino
        m = RedeINSEPA(vocab_size=len(self.vocab), persona=self.persona)
        for k, v in ck["state_dict"].items():  # o pedacinho só continua se o bloco dele não mudou
            if k.startswith("pecas.") and antigas.get(int(k[len("pecas."):])) == atuais.get(int(k[len("pecas."):])):
                m.criar_peca(int(k[len("pecas."):]), v.shape[0])
        estado = m.state_dict()
        for k, v in ck["state_dict"].items():
            if k == "saida.weight" or k not in estado or estado[k].shape != v.shape:
                continue
            estado[k] = v
        for forma, i_novo in self.vocab.items():
            if forma in vocab_antigo:
                estado["saida.weight"][i_novo] = ck["state_dict"]["saida.weight"][vocab_antigo[forma]]
        m.load_state_dict(estado)
        self.ultimo_acoplamento = {"em_analise": em_analise, "epocas": 0, "pedacinhos": []}
        if em_analise:
            # 2026-12-17 (Thaís: "Uma edição deve retreinar aquela região do cérebro" + o rastreamento por marcador e
            # palavra): a região é o bloco novo/editado e os 3 anteriores. Lendo o marcador pelo endereço, os anteriores
            # continuam certos sozinhos; quem não repete o que ela escreveu ganha o PEDACINHO dele -- o resto do cérebro
            # fica parado (medido: ~1 s por bloco, 0 quebrados; antes, repassando todos, ~11 min).
            ruins = self._blocos_que_nao_reproduz(m, so=em_analise)
            if ruins:
                self._avisar(0.3, f"Aprendendo {len(ruins)} bloco(s) novo(s) no pedacinho de cada um…")
                self.ultimo_acoplamento["epocas"] = self._treinar_pecas(m, ruins)
                self.ultimo_acoplamento["pedacinhos"] = ruins
        trava = verificar_trava(m, self._sequencias_de_treino())
        if not trava["ok"]:
            # 2026-11-14: o cimento e o limite estão TRAVADOS -- se dois tijolos se tocam, é porque o contexto e o pensamento
            # deles caem no mesmo lugar (é dado, não treino). Retreinar o muro do zero mexeria em todos os concretos;
            # em vez disso ele aceita o acoplamento e ANOTA quais tijolos se tocam, pra ela decidir.
            self.ultimo_acoplamento["tijolos_que_se_tocam"] = {k: v for k, v in trava.items() if k != "ok"}
            try:
                s = self.carregar_sinapses()
                s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"),
                                       "o_que": "acoplei os blocos novos sem retreinar os concretos; alguns tijolos ficaram encostados "
                                                "(contexto e pensamento parecidos demais): " + str(self.ultimo_acoplamento["tijolos_que_se_tocam"])[:300]})
                self._salvar_sinapses(s)
            except Exception:
                pass
        return m

    def _salvar_cerebro(self, ck: dict) -> None:
        """O cérebro treinado vai pro arquivo local E pro Mongo (Thaís, 2026-11-24: "uma vez no mongo, sem retreino")."""
        import io
        ck = {k: v for k, v in ck.items() if k != "_de"}
        ck["salvo_em"] = ck.get("salvo_em") if ck.get("_manter_data") else time.strftime("%Y-%m-%d %H:%M:%S")
        ck.pop("_manter_data", None)
        torch.save(ck, self.persona.ckpt_path)
        try:
            buf = io.BytesIO()
            torch.save(ck, buf)
            self.mongo.salvar_cerebro(buf.getvalue(), ck.get("assinatura", ""), ck["salvo_em"])
        except Exception:
            pass  # o Mongo fora do ar nunca trava o Adam: o arquivo local já está salvo

    def _cerebros_salvos(self) -> List[dict]:
        """Os cérebros que existem (o arquivo local e o do Mongo), o mais novo primeiro."""
        import io
        achados = []
        if self.persona.ckpt_path.exists():
            try:
                achados.append({**torch.load(self.persona.ckpt_path), "_de": "local"})
            except Exception:
                pass
        try:
            do_mongo = self.mongo.carregar_cerebro()
            if do_mongo:
                achados.append({**torch.load(io.BytesIO(do_mongo[0])), "_de": "mongo"})
        except Exception:
            pass
        return sorted(achados, key=lambda c: str(c.get("salvo_em", "")), reverse=True)

    def treinar_ou_carregar(self) -> RedeINSEPA:
        """Carrega o cérebro salvo se o corpus não mudou -- do arquivo local OU do Mongo (o que bater com os dados). Se mudou,
        ACOPLA só o que mudou (ver `_acoplar`), a partir do cérebro mais novo -- o muro inteiro só é treinado do zero na
        primeira vez, ou se o acoplamento abrir a trava. Depois de treinar, salva no arquivo e no Mongo."""
        p = self.persona
        assinatura = self.assinatura_corpus()
        m = RedeINSEPA(vocab_size=len(self.vocab), persona=p)
        ck = None
        self.ultimo_acoplamento = None
        self.ultimo_conserto = None
        salvos = self._cerebros_salvos()
        pronto = next((c for c in salvos if c.get("assinatura") == assinatura), None)
        if pronto is not None:
            try:
                ck = pronto
                m.preparar_pecas(ck["state_dict"])
                m.load_state_dict(ck["state_dict"])
                # RELÓGIO (Thaís, 2026-11-08): a conferência pesada é UMA VEZ POR DIA, na primeira abertura
                certos = {c["_de"] for c in salvos if c.get("assinatura") == assinatura}
                if ck.get("conferido_em") != date.today().isoformat():
                    m = self._consertar_cerebro(m)
                    self._salvar_cerebro({**ck, "state_dict": m.state_dict(), "conferido_em": date.today().isoformat()})
                elif certos != {"local", "mongo"} and (self.mongo.enabled or "local" not in certos):
                    # o cérebro certo só está num lugar: copia pro outro (sem treinar nada)
                    self._salvar_cerebro({**ck, "_manter_data": True})
                m.eval()
                self.model = m
                return m
            except Exception:
                ck = None
        # nenhum bate: acopla só o que mudou, a partir do cérebro mais novo QUE LÊ O ENDEREÇO (um antigo, que lia o número
        # global do marcador, não serve de base -- só se não houver outro, e aí monta do começo)
        ck = next((c for c in salvos if c.get("leitura") == LEITURA_CEREBRO), salvos[0] if salvos else None)
        acoplado = self._acoplar(ck) if ck else None
        if acoplado is not None:
            m = acoplado
        else:
            # Trava de segurança: um cérebro em que dois tijolos se tocam não é
            # aceito -- treina de novo (até 3 vezes) em vez de seguir misturado.
            for tentativa in range(3):
                if tentativa:
                    m = RedeINSEPA(vocab_size=len(self.vocab), persona=p)
                treinar(m, self._tensores_de_treino(), p.epocas_padrao, lr=1e-3, decai=True,
                        ao_avancar=lambda f, t: self._avisar(0.05 + 0.75 * f, f"Montando o meu cérebro do começo · {t}"))
                if verificar_trava(m, self._sequencias_de_treino())["ok"]:
                    break
        hoje = date.today().isoformat()
        # conserta SÓ o que é novo/alterado (o que entrou no acoplamento); o concreto não é retreinado
        novos = (self.ultimo_acoplamento or {}).get("em_analise") if acoplado is not None else None
        self._avisar(0.85, "Conferindo se eu repito direitinho o que você escreveu…")
        if novos:
            m = self._consertar_cerebro(m, so_estes=novos)
        elif not (ck and ck.get("conferido_em") == hoje):  # a conferência do dia: só confere e anota
            m = self._consertar_cerebro(m)
        self._avisar(0.95, "Guardando o meu cérebro no Mongo…")
        self._salvar_cerebro({"state_dict": m.state_dict(), "assinatura": assinatura, "vocab": dict(self.vocab),
                              "blocos": self._impressoes_dos_blocos(), "conferido_em": hoje, "leitura": LEITURA_CEREBRO})
        m.eval()
        self.model = m
        return m

    def treino_das_6h(self, tentativas: int = 3) -> Dict[str, object]:
        """2026-12-17 (Thaís: "Tudo o que for aprovado será aprendido e treinado sempre no mesmo horário… Assim pesa em 16
        min que não estou testando nada"): uma vez por dia, de madrugada, o cérebro treina DO ZERO com tudo o que ela
        aprovou -- os pedacinhos do dia viram parte dele e ele fica limpo, sem acumular remendo. Só troca o cérebro se o
        novo repetir TODOS os blocos e a trava fechar; senão o de antes continua. Sem nada novo, nem treina."""
        p = self.persona
        assinatura = self.assinatura_corpus()
        atual = next((c for c in self._cerebros_salvos() if c.get("assinatura") == assinatura
                      and c.get("leitura") == LEITURA_CEREBRO), None)
        if atual is not None and not any(k.startswith("pecas.") for k in atual["state_dict"]):
            return {"feito": False, "por_que": "nada novo desde o último treino"}
        tensores = self._tensores_de_treino()
        t0 = time.time()
        ruins, historico = [], []
        for tentativa in range(1, tentativas + 1):
            m = RedeINSEPA(vocab_size=len(self.vocab), persona=p)
            historico = treinar(m, tensores, p.epocas_padrao, lr=1e-3, decai=True)
            ruins = self._blocos_que_nao_reproduz(m)
            if not ruins and verificar_trava(m, self._sequencias_de_treino())["ok"]:
                break
        else:
            o_que = (f"treino das 6h: depois de {tentativas} tentativas, os blocos {ruins} não saíram como ela escreveu -- "
                     f"continuei com o cérebro de antes")
            self._anotar_no_historico(o_que)
            return {"feito": False, "por_que": o_que}
        hoje = date.today().isoformat()
        self._salvar_cerebro({"state_dict": m.state_dict(), "assinatura": assinatura, "vocab": dict(self.vocab),
                              "blocos": self._impressoes_dos_blocos(), "conferido_em": hoje, "leitura": LEITURA_CEREBRO,
                              "treino_das_6h": time.strftime("%Y-%m-%d %H:%M")})
        m.eval()
        self.model = m
        r = {"feito": True, "blocos": len(tensores), "epocas": len(historico), "tentativas": tentativa,
             "minutos": round((time.time() - t0) / 60, 1)}
        self._anotar_no_historico(f"treino das 6h: aprendi de vez os {len(tensores)} blocos aprovados por ela "
                                  f"({r['epocas']} épocas, {r['minutos']} min); os pedacinhos do dia viraram parte do cérebro")
        return r

    def _anotar_no_historico(self, o_que: str) -> None:
        try:
            s = self.carregar_sinapses()
            s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"), "o_que": o_que})
            self._salvar_sinapses(s)
        except Exception:
            pass

    # ---- o cérebro se confere e se conserta (2026-11-08) ---------------------
    # Thaís: "pra ele poder se consertar e eu não precisar ficar te atormentando".
    # Depois de qualquer treino/acoplamento, ele confere se ainda reproduz cada
    # resposta que ELA escreveu. Se algum tijolo saiu errado, ele retreina esse
    # tijolo (com o cimento e o limite travados); se isso estragar outro, ou não
    # bastar, treina o muro inteiro de novo. Tudo fica anotado.
    def _treinar_pecas(self, m: RedeINSEPA, bids: List[int], teto: int = 2000) -> int:
        """Treina SÓ os pedacinhos desses tijolos (e as linhas de saída das palavras que nenhum OUTRO bloco treinado usa --
        palavra nova, ou que só aparecia nas sementes fora do treino: não são de ninguém ainda); todo o resto do cérebro
        fica parado. Para quando todos repetem o que ela escreveu.
        Mexer numa linha de saída pode fazer aquela palavra "ganhar" no lugar da certa em OUTRO bloco (medido: aprovar o 31
        quebrava 13). Como o resto do cérebro está parado, o que os outros blocos pensam antes da saída não muda: é guardado
        uma vez e, a cada passo, a palavra certa de cada um deles continua tendo que ganhar (só a camada de saída, barato)."""
        for prm in m.parameters():
            prm.requires_grad = False
        alvo_s = set(bids)
        outros = [t for t, b in zip(self.tensores, self.blocos) if b["bloco_id"] not in alvo_s and not self._so_vocabulario(b)]
        tensores = [self.tensores[self.mapa_bloco[bid]] for bid in bids]
        for bid, t in zip(bids, tensores):
            m.criar_peca(bid, t["ids"].size(0))
        treinaveis = [m.pecas[str(bid)] for bid in bids] + [m.pecas_saida[str(bid)] for bid in bids]
        gancho = None
        usadas_por_outros = {int(i) for t in outros for i in t["ids"].tolist()}
        novas = [i for i in range(m.saida.weight.size(0)) if i not in usadas_por_outros]
        H_outros = Y_outros = None
        if novas:
            mascara = torch.zeros_like(m.saida.weight)
            mascara[novas] = 1.0
            m.saida.weight.requires_grad = True
            gancho = m.saida.weight.register_hook(lambda g: g * mascara)
            treinaveis.append(m.saida.weight)
            m.eval()
            with torch.no_grad():
                hs = [m.ocultos(t["alnulu"][None], t["marker_idx"][None], t["rotulo_idx"][None], t["local"][None])[0, :-1] for t in outros]
            if hs:
                H_outros, Y_outros = torch.cat(hs), torch.cat([t["ids"][1:] for t in outros])

        def outros_certos() -> bool:
            if H_outros is None:
                return True
            with torch.no_grad():
                return bool((m.saida(H_outros).argmax(-1) == Y_outros).all())

        opt = torch.optim.Adam(treinaveis, lr=1e-2)
        m.train()
        ep = 0
        for ep in range(1, teto + 1):
            for t in tensores:
                opt.zero_grad()
                lg = m(t["alnulu"][None], t["marker_idx"][None], t["rotulo_idx"][None], t["local"][None])
                perda = F.cross_entropy(lg[0, :-1], t["ids"][1:])
                if H_outros is not None:
                    perda = perda + F.cross_entropy(m.saida(H_outros), Y_outros)
                perda.backward()
                opt.step()
            if ep % 25 == 0 and _acerta_tudo(m, tensores) and outros_certos():
                break
        if gancho is not None:
            gancho.remove()
        for prm in m.parameters():
            prm.requires_grad = True
        m.eval()
        return ep

    def _blocos_que_nao_reproduz(self, m: RedeINSEPA, so: List[int] | None = None) -> List[int]:
        m.eval()
        ruins = []
        for i, b in enumerate(self.blocos):
            if _vazio((b["saidas"][0].get("textos") or [""])[0]) or self._so_vocabulario(b):  # conto/livro não é treinado
                continue
            if so is not None and b["bloco_id"] not in so:
                continue
            seq = self.sequencias[i]
            corte = next((k for k, t in enumerate(seq) if t.rotulo in ROTULOS_SAIDA), len(seq))
            gerado = gerar_continuacao(m, seq[:corte], seq[corte:], self.vocab, self.idx_para_palavra)
            # compara pela FORMA (ALNULU): a mesma palavra com outra grafia não é erro
            if [alnulu_string(w) for w in gerado] != [alnulu_string(t.palavra) for t in seq[corte:]]:
                ruins.append(b["bloco_id"])
        return ruins

    def _consertar_cerebro(self, m: RedeINSEPA, so_estes: List[int] | None = None) -> RedeINSEPA:
        """2026-11-14 (Thaís: "Não deveria retreinar o que já é decidido como concreto, a menos que aquele ponto em
        específico tenha que ser alterado"): confere e conserta SÓ os blocos novos/alterados (`so_estes`); nunca treina o
        muro inteiro de novo. Um bloco concreto que a rede não reproduz não é retreinado -- ele fala as palavras que ELA
        escreveu --, só fica anotado. (Sem `so_estes` = só confere e anota, a conferência do dia.)"""
        ruins = self._blocos_que_nao_reproduz(m)
        alvo = [bid for bid in ruins if so_estes is not None and bid in so_estes]
        self.ultimo_conserto = {"quebrados": ruins, "ainda": [], "como": ""}
        if not ruins:
            return m
        if not alvo:
            como = "só anotei (são blocos concretos: eu falo as palavras que você escreveu, nada muda na conversa)"
            self.ultimo_conserto = {"quebrados": ruins, "ainda": ruins, "como": como}
            try:
                s = self.carregar_sinapses()
                s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"),
                                       "o_que": f"conferi o cérebro: os blocos {ruins} não saem pela rede como você escreveu -- {como}"})
                self._salvar_sinapses(s)
            except Exception:
                pass
            return m
        # 2026-12-17: só o PEDACINHO dos tijolos novos/alterados treina; o resto do cérebro fica parado (ver _acoplar)
        self._treinar_pecas(m, alvo)
        ainda = self._blocos_que_nao_reproduz(m, so=alvo)
        como = f"retreinei só o pedacinho dos tijolos novos/alterados {alvo}" + ("; o resto, concreto, não foi tocado" if set(ruins) - set(alvo) else "")
        self.ultimo_conserto = {"quebrados": ruins, "ainda": ainda, "como": como}
        try:
            s = self.carregar_sinapses()
            s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"),
                                   "o_que": f"me consertei: os blocos {ruins} não saíam como você escreveu -- {como}"
                                            + (f"; AINDA com problema: {ainda}" if ainda else "; agora todos saem certos")})
            self._salvar_sinapses(s)
        except Exception:
            pass
        m.eval()
        return m

    # ---- reações conhecidas / separação de reação ----------------------
    def reacoes_conhecidas(self) -> set:
        rs = set()
        for b in self.blocos:
            candidatas = [b["entrada"].get("reacao", ""), b["saidas"][0].get("reacao", "")]
            candidatas += list(b["entrada"].get("Multivars_Reacao_Entrada", []))
            for r in candidatas:
                if r and not re.fullmatch(r"\d+\.0", r):
                    rs.add(r)
        return rs

    def separar_reacao(self, texto: str) -> Tuple[str, str]:
        return separar_reacao(texto, self.reacoes_conhecidas())

    def reacoes_aceitas(self, i: int) -> List[str]:
        e = self.blocos[i]["entrada"]
        return [reacao_efetiva(e.get("reacao", ""))] + [r for r in e.get("Multivars_Reacao_Entrada", []) if not _vazio(r)]

    def _reacoes_aceitas_todas(self) -> Dict[int, List[str]]:
        return {i: self.reacoes_aceitas(i) for i in range(len(self.blocos))}

    # ---- escrita no corpus (arquivo local + Mongo) ----------------------
    def _puxar_mongo_pro_arquivo_local(self) -> None:
        """Antes de qualquer escrita: se o Mongo tiver dado, atualiza o
        arquivo local com ele primeiro -- assim um ensino feito na Cloud
        não é perdido quando se edita daqui de novo."""
        do_mongo = self.mongo.carregar_memoria()
        if do_mongo is not None:
            self.persona.arquivo_memoria.write_text(json.dumps(do_mongo, ensure_ascii=False, indent=2), encoding="utf-8")

    def _backup_memoria_uma_vez(self, estado: dict) -> None:
        if not estado.get("backup_ensino_feito"):
            carimbo = time.strftime("%Y%m%d_%H%M%S")
            arq = self.persona.arquivo_memoria
            arq.with_name(f"{arq.stem}.BACKUP_antes_do_ensino_{carimbo}.json").write_text(
                arq.read_text(encoding="utf-8"), encoding="utf-8")
            estado["backup_ensino_feito"] = True

    def _salvar_memoria_disco(self, memoria_disco: dict) -> None:
        """Chamado sempre depois de renumerar_universo, que mexe em TODOS
        os blocos do universo -- por isso sempre salva a memória inteira
        no Mongo, nunca só um bloco."""
        for u in memoria_disco.get("IM", {}).values():  # regra de ouro: a versão sem pontuação de cada chave vira multivar
            garantir_multivars_sem_pontuacao(u)
        arq = self.persona.arquivo_memoria
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(memoria_disco, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)
        self.mongo.salvar_memoria(memoria_disco)
        self.recarregar()
        self.model = None  # corpus mudou: precisa retreinar antes de falar de novo

    def _guardar_variacao_no_bloco(self, bloco_id: int, mudar, estado: dict):
        """2026-12-15 (recado dela, Melhoria 03: "Está demorando um pouco para guardar as variações… com o mapa palavra +
        marcador, deveria ser fácil encontrar o bloco que está sendo alterado"). Uma variação (var/multivar do texto ou da
        reação) muda UM bloco e não mexe em marcador nenhum -- então: acha o bloco direto pelo número (mapa_bloco), muda só
        ele, grava só ele no Mongo (um documento) e refaz só as chaves (o cofre). Antes, cada variação baixava a memória
        inteira do Mongo, regravava tudo, recarregava tudo (baixando de novo) -- e a da reação regravava os 456 blocos.
        `mudar(bloco)` faz a mudança e devolve o resultado (falso = nada mudou, nada é gravado)."""
        # na função de variações, o bloco vem da COORDENADA da chave que abriu (o mesmo dicionário que está em self.memoria)
        pelo_marcador = self._bloco_pelo_marcador(self.__dict__.get("_marcador_da_variacao"))
        if pelo_marcador is not None and pelo_marcador["bloco_id"] == bloco_id:
            bloco = pelo_marcador
        else:  # fora das variações (aprovar uma revisão, aproximar palavras): o bloco que veio pedido
            todos = self.memoria["IM"][self.universo_id]["blocos"]
            bloco = (self.blocos[self.mapa_bloco[bloco_id]] if bloco_id in self.mapa_bloco
                     else next((b for b in todos if b["bloco_id"] == bloco_id), None))
        if bloco is None:
            return None
        if self.__dict__.get("_anotando_variacoes"):
            # 2026-12-16 (Thaís: "'Combinado' parece que acaba ali mas sem um ponto final… ele pode perguntar 'salvo isso?'";
            # "É isso mesmo"): DURANTE a função das variações ele só ANOTA -- numa cópia do bloco, presa à coordenada da
            # chave dele. Nada vai pro bloco de verdade até o sim dela no "Salvo isso?" (e o não dela descarta tudo).
            marcador = self._inicio_do_bloco(bloco)
            an = estado.get("variacoes_anotadas")
            if not an or an.get("marcador") != marcador or an.get("bloco_id") != bloco["bloco_id"]:
                an = {"marcador": marcador, "bloco_id": bloco["bloco_id"], "bloco": copy.deepcopy(bloco)}
            resultado = mudar(an["bloco"])  # repetida (no bloco OU no que já foi anotado) = nada muda
            if resultado:
                estado["variacoes_anotadas"] = an
            return resultado
        if not estado.get("backup_ensino_feito"):  # o backup é do jeito de ANTES da mudança
            carimbo = time.strftime("%Y%m%d_%H%M%S")
            arq = self.persona.arquivo_memoria
            arq.with_name(f"{arq.stem}.BACKUP_antes_do_ensino_{carimbo}.json").write_text(
                json.dumps(self.memoria, ensure_ascii=False, indent=2), encoding="utf-8")
            estado["backup_ensino_feito"] = True
        resultado = mudar(bloco)
        if not resultado:
            return resultado
        universo = self.memoria["IM"][self.universo_id]
        multis = lambda b: list(b["entrada"].get("Multivars_Texto_Entrada") or [])
        antes = {id(b): multis(b) for b in universo["blocos"]}
        garantir_multivars_sem_pontuacao(universo)  # regra de ouro da pontuação, como em toda gravação
        mudados = [b for b in universo["blocos"] if b is bloco or multis(b) != antes[id(b)]]
        arq = self.persona.arquivo_memoria
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.memoria, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)
        for b in mudados:
            self.mongo.salvar_bloco(self.universo_id, b)
        if any(eh_bloco_de_sistema(b) for b in mudados):  # bloco de função (raro aqui): refaz tudo, como antes
            self.recarregar()
        else:
            self.cofre = self._montar_cofre()
        return resultado

    def adicionar_variacao_palavra(self, bloco_id: int, lado: str, palavra: str, variacao: str, estado: dict) -> bool:
        """Registra uma VARIAÇÃO DA PALAVRA (var) naquele bloco -- só com o sim dela. Não muda a
        sequência do bloco (o cérebro não precisa retreinar): vale pro reconhecimento exato e pra fala."""
        def mudar(bloco: dict) -> bool:
            alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
            vars_ = alvo.setdefault("Vars_Texto_Entrada" if lado == "entrada" else "Vars_Texto_Saida", {})
            if variacao in vars_.get(palavra, []) or _normalizar(variacao) == _normalizar(palavra):
                return False
            vars_.setdefault(palavra, []).append(variacao)
            return True
        return bool(self._guardar_variacao_no_bloco(bloco_id, mudar, estado))

    def _montar_cofre(self, blocos: List[dict] | None = None) -> CofreINSEPA:
        """Cada bloco TRANCA a sua porta: a chave são os marcadores da entrada (cada palavra no seu marcador, em ordem,
        mais a emoção); a porta, os marcadores da saída. Multivars (frase inteira) e vars (palavra trocada naquele
        marcador) são outras chaves da mesma porta; as reações aceitas (a dela + multivars/vars de reação) também.
        `blocos`: os da conversa (padrão) ou os de função com gatilho (o cofre das funções)."""
        import itertools
        cofre = CofreINSEPA()
        for i, b in enumerate(self.blocos if blocos is None else blocos):
            e, s = b["entrada"], b["saidas"][0]
            toks = sorted((t for rot in _TEXTO_ENTRADA for t in e.get("tokens", {}).get(rot, [])),
                          key=lambda t: int(str(t["marcador"]).split(".", 1)[1]))
            palavras = [t["palavra"] for t in toks]
            if not palavras:
                continue
            textos = [(chave_de_palavras(palavras), e.get("texto", ""))]
            vars_ = {_normalizar(p): vs for p, vs in (e.get("Vars_Texto_Entrada") or {}).items()}
            if vars_:  # var: a palavra trocada NAQUELE marcador
                escolhas = [[w] + list(vars_.get(_normalizar(w), [])) if _e_palavra(w) else [w] for w in palavras]
                textos += [(chave_de_palavras(list(c)), _juntar_ptbr(list(c))) for c in itertools.islice(itertools.product(*escolhas), 256)]
            textos += [(chave_do_texto(m), m) for m in e.get("Multivars_Texto_Entrada", []) if not _vazio(m)]
            # var da FRASE INTEIRA (a chave do dicionário é a entrada toda): outra forma que abre a mesma porta
            textos += [(chave_do_texto(v), v) for k, vs in (e.get("Vars_Texto_Entrada") or {}).items()
                       if _normalizar(k) == _normalizar(e.get("texto", "")) and len(_normalizar(k).split()) > 1 for v in vs]
            reacoes = [chave_da_reacao(r) for r in ([e.get("reacao", "")] + list(e.get("Multivars_Reacao_Entrada", []))
                                                    + list(e.get("Vars_Reacao_Entrada", []) or []))
                       if r is not None and (r == e.get("reacao", "") or not _vazio(r))]
            # a CHAVE são os marcadores do texto + os da reação (ex.: bloco 2 = 0.18 Olá, 0.19 Adam, 0.20 :3); contexto e
            # pensamento (0.21…) são o que está guardado dentro, não a chave
            marc_e = sorted([t["marcador"] for rot in _TEXTO_ENTRADA + ("RE",) for t in e.get("tokens", {}).get(rot, [])],
                            key=lambda m: int(str(m).split(".", 1)[1])) or [t["marcador"] for t in toks]
            marc_s = s.get("tokens", {}).get("TOTAL") or []
            unicos = list({k: (k, leg) for k, leg in reversed(textos)}.values())[::-1]  # sem chave repetida, a 1ª frase fica
            cofre.trancar(i, marc_e, marc_s, unicos, list(dict.fromkeys(reacoes)))
        return cofre

    def destrancar(self, texto: str, reacao: str) -> Tuple[int, List[str], List[str]] | None:
        """A fala dela é a CHAVE de um bloco? Devolve (índice do bloco, marcadores da chave, marcadores da porta)."""
        chave = chave_do_texto(texto)
        if not chave:  # sem nenhuma palavra não há chave
            return None
        portas = self.cofre.portas(chave, chave_da_reacao(reacao))
        if len(portas) > 1:  # 2026-11-26: a mesma chave em mais de um bloco -> o contexto e o pensamento decidem
            escolhido = self._desempatar_pelos_campos([self.blocos[p[2]] for p in portas])
            portas = [p for p in portas if escolhido is not None and self.blocos[p[2]] is escolhido]
        porta = portas[0] if len(portas) == 1 else None
        return (porta[2], porta[0], porta[1]) if porta else None

    def destrancar_em_qualquer_posicao(self, mensagem: str) -> Tuple[Tuple[int, List[str], List[str]], str, str] | None:
        """A chave com a emoção em QUALQUER posição: ":3 Olá Adam", "Olá :3 Adam" e "Olá Adam :3" são os mesmos dados
        com os mesmos valores -- o texto vai pros marcadores de texto, a emoção pro marcador dela. Primeiro a mensagem
        do jeito exato (um bloco pode ter o emoji DENTRO do texto); só depois separa os sinais. Com mais de um sinal,
        a chave tem UMA emoção (no marcador dela): dois sinais juntos (":3 Olá Adam ^^") são quebra de protocolo e não abrem
        uma chave de um sinal só (Thaís, 2026-11-16). O ruído ("****") é ignorado. Devolve (porta, texto, emoção) ou None."""
        texto, reacao = self.separar_reacao(mensagem)
        porta = self.destrancar(texto, reacao)
        if porta is not None:
            return porta, texto, reacao
        limpo, sinais = separar_sinais_de_emocao(mensagem)
        if not _normalizar(limpo):
            return None
        r = " ".join(sinais)  # todos os sinais juntos são A emoção dessa fala -- nunca um escolhido entre eles
        porta = self.destrancar(limpo, r)
        return (porta, limpo, r) if porta is not None else None

    def _bloco_por_variacao(self, texto: str) -> int | None:
        """Reconhecimento EXATO pelas variações das palavras (vars) e das frases (multivars) -- membro
        exato, sem pontuação de semelhança (regra dela: var registrada se confere por igualdade)."""
        import itertools
        alvo = _normalizar(texto)
        if not alvo:
            return None
        for i, b in enumerate(self.blocos):
            e = b["entrada"]
            vars_ = {_normalizar(p): vs for p, vs in (e.get("Vars_Texto_Entrada") or {}).items()}
            if not vars_:
                continue
            for frase in [e.get("texto", "")] + list(e.get("Multivars_Texto_Entrada", [])):
                tokens = tokenizar(frase)
                escolhas = [[w] + list(vars_.get(_normalizar(w), [])) if _e_palavra(w) else [w] for w in tokens]
                for combo in itertools.islice(itertools.product(*escolhas), 256):
                    if _normalizar(" ".join(combo)) == alvo:
                        return i
        return None

    def registrar_variacao(self, bloco_id: int, texto: str, reacao: str, estado: dict) -> bool:
        """Registra a frase (e a reação) como Multivar EXATO do bloco --
        nunca afrouxa comparação nenhuma: a partir daí ela bate por
        igualdade."""
        def mudar(bloco: dict) -> bool:
            e = bloco["entrada"]
            mudou = False
            if texto and texto != e.get("texto") and texto not in e.setdefault("Multivars_Texto_Entrada", []):
                e["Multivars_Texto_Entrada"].append(texto)
                mudou = True
            if reacao and reacao != e.get("reacao") and reacao not in e.setdefault("Multivars_Reacao_Entrada", []):
                e["Multivars_Reacao_Entrada"].append(reacao)
                mudou = True
            return mudou
        return bool(self._guardar_variacao_no_bloco(bloco_id, mudar, estado))

    def completar_campo(self, bloco_id: int, campo: str, valor_bruto: str, estado: dict) -> None:
        """Preenche um campo que faltava num bloco JÁ EXISTENTE -- nunca
        cria um bloco novo pra isso. Depois renumera o universo inteiro:
        é assim que se edita um bloco já criado, sem deixar marcador
        órfão."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][self.universo_id]
        bloco = next(b for b in universo["blocos"] if b["bloco_id"] == bloco_id)
        e, s = bloco["entrada"], bloco["saidas"][0]
        valor = valor_bruto.strip()
        self._backup_memoria_uma_vez(estado)

        if campo == "contexto":
            e["contexto"] = valor
        elif campo == "pensamento":
            e["pensamento_interno"] = valor
        elif campo == "texto da saída":
            texto_saida, reacao_saida = self.separar_reacao(valor)
            s["textos"] = [texto_saida]
            if reacao_saida and _vazio(s.get("reacao")):
                s["reacao"] = reacao_saida
        elif campo == "reação da saída":
            s["reacao"] = valor
        elif campo == "contexto da saída":
            s["contexto"] = valor
        elif campo == "pensamento da saída":
            s["pensamento_interno"] = valor
        elif campo == "texto":
            e["texto"] = valor
        elif campo == "reação":
            e["reacao"] = valor
        else:
            return

        renumerar_universo(universo)
        self._salvar_memoria_disco(memoria_disco)

    # ---- edição (2026-10-26, pedido da Thaís) -----------------------------
    # nome do campo -> (lado, chave no bloco). Vale pro IM e pro IDA.
    CAMPOS_EDITAVEIS = {
        "texto": ("entrada", "texto"), "reação": ("entrada", "reacao"),
        "contexto": ("entrada", "contexto"), "pensamento": ("entrada", "pensamento_interno"),
        "texto da saída": ("saida", "textos"), "reação da saída": ("saida", "reacao"),
        "contexto da saída": ("saida", "contexto"), "pensamento da saída": ("saida", "pensamento_interno"),
    }

    # Variações (Vars/Multivars): várias formas válidas do MESMO texto ou da
    # MESMA reação -- uma por linha na tela. Só texto e reação têm variações;
    # contexto e pensamento nunca (são a forma única, canônica).
    VARIACOES_EDITAVEIS = {
        "variações do texto": ("entrada", "Multivars_Texto_Entrada"),
        "variações da reação": ("entrada", "Multivars_Reacao_Entrada"),
        "variações do texto da saída": ("saida", "Multivars_Texto_Saida"),
        "variações da reação da saída": ("saida", "Multivars_Reacao_Saida"),
    }

    # VARIAÇÕES DAS PALAVRAS (vars) -- por bloco: {"escura": ["preta"]}. Na tela, uma palavra por linha:
    # "escura: preta, negra". Multivar é a frase inteira (acima); var é a palavra (Thaís, 2026-11-10).
    VARS_EDITAVEIS = {
        "variações das palavras": ("entrada", "Vars_Texto_Entrada"),
        "variações das palavras da saída": ("saida", "Vars_Texto_Saida"),
    }

    @staticmethod
    def _vars_para_texto(vars_: dict) -> str:
        return "\n".join(f"{p}: {', '.join(vs)}" for p, vs in (vars_ or {}).items() if vs)

    @staticmethod
    def _texto_para_vars(texto: str) -> Dict[str, List[str]]:
        saida: Dict[str, List[str]] = {}
        for linha in (texto or "").splitlines():
            if ":" not in linha:
                continue
            palavra, resto = linha.split(":", 1)
            palavra = palavra.strip()
            vs = [v.strip() for v in resto.split(",") if v.strip() and v.strip().lower() != palavra.lower()]
            if palavra and vs:
                saida[palavra] = list(dict.fromkeys(saida.get(palavra, []) + vs))
        return saida

    @classmethod
    def valor_do_campo(cls, bloco: dict, campo: str) -> str:
        if campo in cls.VARS_EDITAVEIS:
            lado, chave = cls.VARS_EDITAVEIS[campo]
            alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
            return cls._vars_para_texto(alvo.get(chave) or {})
        if campo in cls.VARIACOES_EDITAVEIS:
            lado, chave = cls.VARIACOES_EDITAVEIS[campo]
            alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
            return "\n".join(str(v) for v in (alvo.get(chave) or []))
        lado, chave = cls.CAMPOS_EDITAVEIS[campo]
        alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
        valor = alvo.get(chave, "")
        return str((valor or [""])[0] if chave == "textos" else (valor or ""))

    @classmethod
    def _aplicar_edicao(cls, bloco: dict, mudancas: Dict[str, str]) -> List[str]:
        """Aplica só o que mudou de verdade. Campo apagado vira "0.0" -- o
        jeito de sempre de dizer 'esse lugar está vazio'. Variações: uma por
        linha; linha vazia, repetida ou igual à forma principal é ignorada."""
        alterados = []
        for campo in [c for c in mudancas if c in cls.VARS_EDITAVEIS]:
            lado, chave = cls.VARS_EDITAVEIS[campo]
            alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
            novas = cls._texto_para_vars(mudancas[campo])
            if novas != (alvo.get(chave) or {}):
                alvo[chave] = novas
                alterados.append(campo)
        mudancas = {c: v for c, v in mudancas.items() if c not in cls.VARS_EDITAVEIS}
        for campo in [c for c in mudancas if c in cls.VARIACOES_EDITAVEIS]:
            lado, chave = cls.VARIACOES_EDITAVEIS[campo]
            alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
            principal = (alvo.get("textos") or [""])[0] if chave == "Multivars_Texto_Saida" else \
                alvo.get("texto" if chave == "Multivars_Texto_Entrada" else "reacao", "")
            nova_lista: List[str] = []
            for linha in (mudancas[campo] or "").splitlines():
                linha = linha.strip()
                if linha and linha != str(principal).strip() and linha not in nova_lista:
                    nova_lista.append(linha)
            if nova_lista != list(alvo.get(chave) or []):
                alvo[chave] = nova_lista
                alterados.append(campo)
        for campo, novo in mudancas.items():
            if campo in cls.VARIACOES_EDITAVEIS:
                continue
            novo = (novo or "").strip() or "0.0"
            if novo == (cls.valor_do_campo(bloco, campo).strip() or "0.0"):
                continue
            lado, chave = cls.CAMPOS_EDITAVEIS[campo]
            alvo = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
            if chave == "textos":
                alvo["textos"] = [novo] + list((alvo.get("textos") or [""])[1:])
            else:
                alvo[chave] = novo
            alterados.append(campo)
        return alterados

    def editar_bloco(self, bloco_id: int, mudancas: Dict[str, str], estado: dict, universo_id: str | None = None) -> List[str]:
        """A criadora edita um bloco do IM. Backup antes, renumera o universo
        inteiro depois (nunca deixa marcador órfão) e devolve os campos que
        mudaram. O cérebro retreina sozinho: o conteúdo mudou, a assinatura
        do corpus muda junto. `universo_id` = UNIVERSO_FUNCOES pra editar um bloco de função."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][universo_id or self.universo_id]
        bloco = next(b for b in universo["blocos"] if b["bloco_id"] == bloco_id)
        self._backup_memoria_uma_vez(estado)
        alterados = self._aplicar_edicao(bloco, mudancas)
        if not alterados:
            return []
        bloco.setdefault("meta", {})["editado_pela_criadora"] = time.strftime("%Y-%m-%d %H:%M")
        if bloco.get("funcao") or bloco["meta"].get("aguarda_avaliacao_dela"):
            # ela mexeu: agora é avaliado por ela (2026-12-17: vale também pros blocos da conversa -- entra no treino)
            bloco["meta"]["aguarda_avaliacao_dela"] = False
        renumerar_universo(universo)
        self._salvar_memoria_disco(memoria_disco)
        return alterados

    def aprovar_bloco(self, bloco_id: int, estado: dict, aprovar: bool = True) -> bool:
        """2026-12-17: ela aprova (ou desaprova, pelo "desfaz") um bloco do IM que eu escrevi, sem editar. Aprovado, ele
        entra no cérebro (no pedacinho dele, na hora; de vez no treino das 6h). Devolve False se já estava assim."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][self.universo_id]
        bloco = next((b for b in universo["blocos"] if b["bloco_id"] == bloco_id), None)
        if bloco is None:
            return False
        meta = bloco.setdefault("meta", {})
        if bool(meta.get("aguarda_avaliacao_dela")) != aprovar:
            return False
        self._backup_memoria_uma_vez(estado)
        meta["aguarda_avaliacao_dela"] = not aprovar
        if aprovar:
            meta["aprovado_pela_criadora"] = time.strftime("%Y-%m-%d %H:%M")
        else:
            meta.pop("aprovado_pela_criadora", None)
        self._salvar_memoria_disco(memoria_disco)
        return True

    def aguarda_avaliacao(self, bloco_id: int) -> bool:
        i = self.mapa_bloco.get(bloco_id)
        return i is not None and bool((self.blocos[i].get("meta") or {}).get("aguarda_avaliacao_dela"))

    def apagar_bloco(self, bloco_id: int, estado: dict, universo_id: str | None = None) -> None:
        """A criadora apaga um bloco do IM. Backup antes; o bloco sai do
        arquivo E do Mongo; o universo é renumerado inteiro (marcadores sem
        buraco). O bloco_id dos outros NÃO muda -- é a identidade deles, e os
        rascunhos do IDA apontam pra ela. Rascunhos pendentes que partiam do
        bloco apagado são arquivados (nunca viram bloco novo sem querer)."""
        uid = universo_id or self.universo_id
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][uid]
        self._backup_memoria_uma_vez(estado)
        universo["blocos"] = [b for b in universo["blocos"] if b["bloco_id"] != bloco_id]
        renumerar_universo(universo)
        self.mongo.apagar_bloco(uid, bloco_id)
        self._salvar_memoria_disco(memoria_disco)
        if any(b["bloco_id"] == bloco_id for b in self.blocos_funcao or []):
            return  # rascunhos do IDA só apontam pros blocos da conversa
        mudou_ida = False
        for p in self.ida.get("blocos", []):
            m = p.get("meta", {})
            if m.get("origem_bloco_id") == bloco_id and m.get("status") == "pendente":
                m["status"] = "origem_apagada"
                mudou_ida = True
        if mudou_ida:
            self._salvar_ida_disco(self.ida)

    def editar_proposta(self, ida_bloco_id: int, mudancas: Dict[str, str]) -> List[str]:
        """A criadora ajusta um rascunho do IDA antes de confirmar. Só mexe no
        IDA -- o IM continua intocado até ela confirmar."""
        proposta = next(b for b in self.ida["blocos"] if b["bloco_id"] == ida_bloco_id)
        alterados = self._aplicar_edicao(proposta, mudancas)
        if alterados:
            proposta["meta"]["editado_pela_criadora"] = alterados
            renumerar_universo(self.ida)
            self._salvar_ida_disco(self.ida)
        return alterados

    def ensinar_bloco(self, entrada_texto: str, entrada_reacao: str, resposta_bruta: str, estado: dict,
                      meta_extra: dict | None = None) -> int:
        """Grava um bloco novo no universo e devolve o bloco_id. Contexto e
        pensamento interno ficam no ponto neutro 0.0 (a criadora adiciona
        depois)."""
        self._puxar_mongo_pro_arquivo_local()
        saida_texto, saida_reacao = self.separar_reacao(resposta_bruta)
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][self.universo_id]
        self._backup_memoria_uma_vez(estado)

        neutro = "0.0"
        novo_id = max([b["bloco_id"] for b in universo["blocos"]] + [0]) + 1
        universo["blocos"].append({
            "bloco_id": novo_id,
            "entrada": {
                "texto": entrada_texto, "Multivars_Texto_Entrada": [], "reacao": entrada_reacao or neutro, "Multivars_Reacao_Entrada": [],
                "contexto": neutro, "pensamento_interno": neutro,
                "tokens": {}, "fim": "",
            },
            "saidas": [{
                "textos": [saida_texto], "Multivars_Texto_Saida": [], "reacao": saida_reacao or neutro, "Multivars_Reacao_Saida": [],
                "contexto": neutro, "tokens": {}, "fim": "",
            }],
            "meta": {"origem": "ensino_no_chat", **(meta_extra or {})},  # ex.: quase_chave_de = de onde esse bloco nasceu
        })
        renumerar_universo(universo)
        self._salvar_memoria_disco(memoria_disco)
        return novo_id

    # ---- Livro de Lux ----------------------------------------------------
    def escrever_paragrafo(self, texto: str, capitulo: int, estado: dict) -> int:
        """O parágrafo entra PURO -- vira bloco só com o texto da entrada,
        sem perguntar nada. Reação, contexto, pensamento e a saída inteira
        ficam em 0.0, esperando serem completados bem depois -- nunca
        interrompe a escrita, mesmo que sejam dez parágrafos seguidos."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][self.universo_id]
        self._backup_memoria_uma_vez(estado)

        neutro = "0.0"
        novo_id = max([b["bloco_id"] for b in universo["blocos"]] + [0]) + 1
        universo["blocos"].append({
            "bloco_id": novo_id,
            "entrada": {
                "texto": texto, "Multivars_Texto_Entrada": [], "reacao": neutro, "Multivars_Reacao_Entrada": [],
                "contexto": neutro, "pensamento_interno": neutro, "tokens": {}, "fim": "",
            },
            "saidas": [{
                "textos": [neutro], "Multivars_Texto_Saida": [], "reacao": neutro, "Multivars_Reacao_Saida": [],
                "contexto": neutro, "tokens": {}, "fim": "",
            }],
            "meta": {"origem": "livro_de_lux", "livro": self.persona.nome_livro, "capitulo": capitulo},
        })
        renumerar_universo(universo)
        self._salvar_memoria_disco(memoria_disco)
        return novo_id

    def _proximo_capitulo_livro_lux(self) -> int:
        usados = [b.get("meta", {}).get("capitulo", 0) for b in self.blocos if b.get("meta", {}).get("origem") == "livro_de_lux"]
        return max(usados, default=0) + 1

    # ---- IDA: universo-espelho onde o Adam propõe, nunca escreve no IM ---
    # 2026-10-05, degrau 3 da autonomia pedida pela Thaís: "O IDA é o
    # reflexo do IM, não muda nada do IM". Mesma estrutura (universo ->
    # bloco -> marcador), guardado em arquivo/coleções Mongo TOTALMENTE
    # separados -- carregar_memoria() nunca vê isso, nunca treina o
    # cérebro com isso, nunca entra na busca normal. Só existe pra revisão.
    def carregar_ida(self) -> dict:
        do_mongo = self.mongo.carregar_ida()
        if do_mongo is not None:
            return do_mongo
        if self.persona.arquivo_ida.exists():
            return json.loads(self.persona.arquivo_ida.read_text(encoding="utf-8"))
        return {"nome": "IDA", "ultimo_child": "0.0", "blocos": []}

    def _salvar_ida_disco(self, ida: dict) -> None:
        arq = self.persona.arquivo_ida
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ida, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)
        self.mongo.salvar_ida_universo(ida)
        self.ida = ida

    def propostas_ida(self, status: str | None = "pendente") -> List[dict]:
        blocos = self.ida.get("blocos", [])
        if status is None:
            return blocos
        return [b for b in blocos if b.get("meta", {}).get("status") == status]

    def identidade_ida(self, bloco: dict) -> str:
        """Rótulo de exibição -- {bloco de origem}.{número da cópia}, a
        mesma lógica mãe.filho de sempre, uma camada acima do marcador."""
        meta = bloco.get("meta", {})
        origem = meta.get("origem_bloco_id")
        copia = meta.get("copia_numero")
        if origem is None:
            return f"IDA {bloco['bloco_id']}"
        return f"Bloco {origem}.{copia}"

    def propor_bloco(self, origem_bloco_id: int | None, entrada_texto: str, entrada_reacao: str,
                      saida_texto: str, saida_reacao: str = "", contexto: str = "", pensamento: str = "",
                      motivo: str = "", meta_extra: dict | None = None, pensamento_saida: str = "", salvar: bool = True) -> int:
        """O Adam propõe um bloco dentro do universo-espelho -- nunca
        escreve no IM. 2026-10-05: dentro do IDA ele PODE propor contexto/
        pensamento como opinião dele -- isso só vira fato sabido se a
        criadora promover; a regra 'contexto é sempre da criadora' vale
        pro IM oficial, não trava o que ele rascunha aqui."""
        ida = self.ida
        neutro = "0.0"
        novo_id = max([b["bloco_id"] for b in ida["blocos"]] + [0]) + 1
        copia_numero = 1
        if origem_bloco_id is not None:
            copia_numero = sum(1 for b in ida["blocos"] if b.get("meta", {}).get("origem_bloco_id") == origem_bloco_id) + 1
        ida["blocos"].append({
            "bloco_id": novo_id,
            "entrada": {
                "texto": entrada_texto, "Multivars_Texto_Entrada": [], "reacao": entrada_reacao or neutro, "Multivars_Reacao_Entrada": [],
                "contexto": contexto or neutro, "pensamento_interno": pensamento or neutro,
                "tokens": {}, "fim": "",
            },
            "saidas": [{
                "textos": [saida_texto or neutro], "Multivars_Texto_Saida": [], "reacao": saida_reacao or neutro, "Multivars_Reacao_Saida": [],
                "contexto": neutro, "pensamento_interno": pensamento_saida or neutro, "tokens": {}, "fim": "",
            }],
            "meta": {"origem": "ida", "origem_bloco_id": origem_bloco_id, "copia_numero": copia_numero,
                      "status": "pendente", "motivo": motivo, **(meta_extra or {})},
        })
        if salvar:  # (vários de uma vez -- os palpites do Codex: quem chama arruma os marcadores e salva uma vez só no fim)
            renumerar_universo(ida)
            self._salvar_ida_disco(ida)
        return novo_id

    def promover(self, ida_bloco_id: int, estado: dict) -> int:
        """Confirmado pela criadora, pra um rascunho SEM bloco de origem no IM
        (ver `confirmar_proposta`): vira bloco NOVO de verdade no IM, com as
        MESMAS ferramentas de sempre (ensinar_bloco/completar_campo) --
        nunca um caminho de escrita paralelo. Só a partir daqui o que o
        Adam propôs passa a valer como fato."""
        proposta = next(b for b in self.ida["blocos"] if b["bloco_id"] == ida_bloco_id)
        e, s = proposta["entrada"], proposta["saidas"][0]
        saida_texto = (s.get("textos") or [""])[0]
        novo_id = self.ensinar_bloco(e["texto"], e.get("reacao", ""), saida_texto, estado)
        if not _vazio(s.get("reacao")):
            self.completar_campo(novo_id, "reação da saída", s["reacao"], estado)
        if not _vazio(e.get("contexto")):
            self.completar_campo(novo_id, "contexto", e["contexto"], estado)
        if not _vazio(e.get("pensamento_interno")):
            self.completar_campo(novo_id, "pensamento", e["pensamento_interno"], estado)
        if not _vazio(s.get("pensamento_interno")):
            self.completar_campo(novo_id, "pensamento da saída", s["pensamento_interno"], estado)
        proposta["meta"]["status"] = "promovido"
        proposta["meta"]["promovido_para_bloco_id"] = novo_id
        self._salvar_ida_disco(self.ida)
        return novo_id

    def completar(self, ida_bloco_id: int, estado: dict) -> int:
        """Confirmado pela criadora, pra um bloco que JÁ EXISTE no IM (o bloco
        de origem do rascunho): preenche só o que está faltando nele, com as
        mesmas ferramentas de sempre (completar_campo) -- nunca sobrescreve o
        que ela já escreveu, nunca cria um bloco duplicado."""
        proposta = next(b for b in self.ida["blocos"] if b["bloco_id"] == ida_bloco_id)
        origem_id = proposta["meta"]["origem_bloco_id"]
        antigo = self.blocos[self.mapa_bloco[origem_id]]
        ea, sa = antigo["entrada"], antigo["saidas"][0]
        e, s = proposta["entrada"], proposta["saidas"][0]
        preencher = [
            ("texto da saída", (sa.get("textos") or [""])[0], (s.get("textos") or [""])[0]),
            ("reação da saída", sa.get("reacao"), s.get("reacao")),
            ("contexto", ea.get("contexto"), e.get("contexto")),
            ("pensamento", ea.get("pensamento_interno"), e.get("pensamento_interno")),
            ("pensamento da saída", sa.get("pensamento_interno"), s.get("pensamento_interno")),
        ]
        preenchidos = []
        for campo, atual, proposto in preencher:
            if _vazio(atual) and not _vazio(proposto):
                self.completar_campo(origem_id, campo, str(proposto), estado)
                preenchidos.append(campo)
        proposta["meta"]["status"] = "completou"
        proposta["meta"]["completou_bloco_id"] = origem_id
        proposta["meta"]["campos_preenchidos"] = preenchidos
        self._salvar_ida_disco(self.ida)
        self.recarregar()
        return origem_id

    def confirmar_proposta(self, ida_bloco_id: int, estado: dict) -> int:
        """O botão de confirmar: rascunho de um bloco que já existe no IM
        COMPLETA esse bloco; rascunho sem bloco no IM vira um bloco NOVO."""
        proposta = next(b for b in self.ida["blocos"] if b["bloco_id"] == ida_bloco_id)
        origem_id = proposta.get("meta", {}).get("origem_bloco_id")
        if origem_id is not None and origem_id in self.mapa_bloco:
            return self.completar(ida_bloco_id, estado)
        return self.promover(ida_bloco_id, estado)

    def recusar(self, ida_bloco_id: int, motivo: str = "") -> None:
        """Fica registrado, nunca apagado -- pode ganhar segunda chance
        depois de mais aprendizado."""
        proposta = next(b for b in self.ida["blocos"] if b["bloco_id"] == ida_bloco_id)
        proposta["meta"]["status"] = "recusado"
        if motivo:
            proposta["meta"]["motivo_recusa"] = motivo
        self._salvar_ida_disco(self.ida)

    def candidatos_de_origem(self, bloco: dict) -> List[dict]:
        """Blocos CONFIRMADOS de onde o Adam pode partir pra rascunhar uma
        resposta pro `bloco` -- cada um com a sua nota. A nota usa os pesos
        que a Thaís definiu pro motor emocional (viés estrutural, nunca
        número inventado): texto (TEXE+FADEN+TEFE) e reação. Contexto e
        pensamento do bloco incompleto ainda não existem, então não entram."""
        peso_texto = sum(PESOS_TEMP_ENTRADA[f] for f in FAMS_TEXTO_TEMP_ENTRADA)
        peso_reacao = PESOS_TEMP_ENTRADA["RE"]
        texto = bloco["entrada"]["texto"]
        reacao = str(bloco["entrada"].get("reacao", "")).strip()
        candidatos = []
        for b in self.blocos:
            if b["bloco_id"] == bloco["bloco_id"] or campos_faltando(b):
                continue
            variantes = [b["entrada"].get("texto", "")] + list(b["entrada"].get("Multivars_Texto_Entrada", []))
            parecido = max((similaridade_texto_cosseno(texto, v) for v in variantes if v), default=0.0)
            nota, total = peso_texto * parecido, peso_texto
            if not _vazio(reacao):
                total += peso_reacao
                if reacao in self.reacoes_aceitas(self.mapa_bloco[b["bloco_id"]]):
                    nota += peso_reacao
            if nota > 0:
                candidatos.append({"bloco": b, "nota": nota / total, "score_texto": parecido})
        return candidatos

    def propor_a_partir_de_incompleto(self, idx: int) -> int | None:
        """O Adam propõe, no IDA, uma resposta pra um bloco do IM que ainda
        não tem. Decisão da Thaís (2026-10-11): NO IDA, E SÓ NO IDA, ele pode
        divergir do IM em quatro pontos -- e é aqui que eles ficam ligados:

          estrutura da resposta -- escolhe quais frases entram e onde parar
                                   (`gerar_livre`);
          contexto e intenção   -- propõe o contexto e o pensamento do
                                   rascunho, como OPINIÃO dele (no IM isso é
                                   sempre e só da criadora);
          quando não sabe       -- em vez de só "não sei", arrisca um PALPITE
                                   a partir de um bloco pouco parecido, e
                                   avisa que é palpite;
          decisão               -- escolhe o bloco de origem por
                                   probabilidade (pela nota), não só o melhor.

        De onde ele aprende NÃO muda: só do Universo IM (blocos confirmados).
        E continua INSEPA: um tijolo só por rascunho, token único no seu
        marcador, ordem real, frase inteira. Nada disso toca o IM -- só vira
        fato se a criadora promover. Devolve None se não houver nenhum bloco
        de onde partir, ou se tudo que ele tentou já foi recusado."""
        bloco = self.blocos[idx]
        if "texto da saída" not in campos_faltando(bloco):
            return None
        if self.model is None:
            return None
        candidatos = self.candidatos_de_origem(bloco)
        if not candidatos:
            return None
        if not any(c["score_texto"] >= LIMIAR_COSSENO_TEXTO for c in candidatos):
            # PALPITE (ponto "quando não sabe" do IDA) tem que ser PLAUSÍVEL: só parte de
            # bloco com o mesmo assunto, pelas sinapses. "Você consegue sonhar?" não vira
            # "Com você..." só porque não tinha nada melhor (2026-11-08).
            mesmo_assunto = {b for b, _ in self.compreender(bloco["entrada"]["texto"])["ativacao"]}
            candidatos = [c for c in candidatos if c["bloco"]["bloco_id"] in mesmo_assunto]
            if not candidatos:
                return None
        # "Quando não sabe" só vale quando ele NÃO sabe: se algum bloco foi
        # reconhecido (texto acima do piso), a decisão por probabilidade é
        # só entre os reconhecidos -- o palpite fica pra quando nenhum é.
        reconhecidos = [c for c in candidatos if c["score_texto"] >= LIMIAR_COSSENO_TEXTO]
        if reconhecidos:
            candidatos = reconhecidos
            # cosseno ACHA, Báskara CONFIRMA: entre os reconhecidos, se algum
            # é confirmado pela reação, a decisão fica só entre os confirmados
            # -- palavra comum ("o que é", "como você") não pode levar o Adam
            # pro bloco errado quando existe um confirmado.
            reacao_bloco = str(bloco["entrada"].get("reacao", "")).strip()
            confirmados = [c for c in reconhecidos if confirmar_estrutura_baskara(
                "" if _vazio(reacao_bloco) else reacao_bloco,
                self.reacoes_aceitas(self.mapa_bloco[c["bloco"]["bloco_id"]]), "", "", "", "")["b"] > 0]
            if confirmados:
                candidatos = confirmados
        copia_numero = sum(1 for b in self.ida["blocos"] if b.get("meta", {}).get("origem_bloco_id") == bloco["bloco_id"]) + 1
        # o que a criadora já recusou pra esse bloco: o Adam não insiste na
        # mesma coisa -- tenta outra origem/estrutura; se não achar, espera.
        recusados = {(b["saidas"][0].get("textos") or [""])[0] for b in self.ida["blocos"]
                     if b.get("meta", {}).get("origem_bloco_id") == bloco["bloco_id"] and b["meta"].get("status") == "recusado"}
        notas = torch.tensor([c["nota"] for c in candidatos], dtype=torch.float)
        escolhido, saida_texto, saida_reacao = None, "", ""
        for _ in range(12):
            c = candidatos[torch.multinomial(notas / notas.sum(), 1).item()]
            seq_ancora = self.sequencias[self.mapa_bloco[c["bloco"]["bloco_id"]]]
            ctx_fonte = str(c["bloco"]["entrada"].get("contexto", ""))
            vizinhos = [] if _vazio(ctx_fonte) else [
                self.sequencias[self.mapa_bloco[b["bloco_id"]]] for b in self.blocos
                if b["bloco_id"] != c["bloco"]["bloco_id"] and not campos_faltando(b) and str(b["entrada"].get("contexto", "")) == ctx_fonte]
            gerado = gerar_livre(self.model, seq_ancora, self.vocab, origem_bloco_id=bloco["bloco_id"], copia_numero=copia_numero,
                                 vizinhos=vizinhos, formas_do_assunto={alnulu_string(w) for w in self.analisar_mensagem(
                                     bloco["entrada"]["texto"], "", {})["assunto"]})
            texto = montar_texto_ptbr([(r, p) for p, r in gerado])  # norma pt-BR, fala entre travessões
            if not _vazio(texto) and texto not in recusados:
                escolhido, saida_texto, saida_reacao = c, texto, next((p for p, r in gerado if r == "RS"), "")
                break
        if escolhido is None:
            return None
        fonte = escolhido["bloco"]
        palpite = escolhido["score_texto"] < LIMIAR_COSSENO_TEXTO
        # CRIAÇÃO: ao rascunho, junta uma frase inteira de um bloco de MESMA RAIZ (contexto e
        # pensamento semelhantes), sem repetir palavra -- se não houver, fica só com a da origem
        criado, origens_criacao = self.compor_resposta(self.mapa_bloco[fonte["bloco_id"]], max_frases=2, inicio=saida_texto)
        if len(origens_criacao) > 1 and criado not in recusados:
            saida_texto = criado
        # Contexto e pensamento são pré-definidos pela criadora -- nunca
        # errados. O trabalho do Adam é RECONHECER o certo: só empresta os do
        # bloco de origem se o reconhecimento detectou esse bloco de verdade,
        # do jeito INSEPA de sempre (cosseno acha o texto acima do piso,
        # Báskara confirma pela reação). Palpite nunca leva contexto junto.
        detectado = False
        if not palpite:
            reacao_bloco = str(bloco["entrada"].get("reacao", "")).strip()
            conf = confirmar_estrutura_baskara("" if _vazio(reacao_bloco) else reacao_bloco,
                                               self.reacoes_aceitas(self.mapa_bloco[fonte["bloco_id"]]), "", "", "", "")
            detectado = conf["confirma"]
        contexto_proposto = str(fonte["entrada"].get("contexto", "")) if detectado else ""
        pensamento_proposto = str(fonte["entrada"].get("pensamento_interno", "")) if detectado else ""
        if palpite:
            motivo = (f"PALPITE: não conheço nada parecido o bastante. Arrisquei a partir do bloco {fonte['bloco_id']} "
                      f"(texto parecido em só {escolhido['score_texto']:.0%})")
        else:
            motivo = f"a partir do bloco {fonte['bloco_id']} (texto parecido em {escolhido['score_texto']:.0%})"
        motivo += " · frases inteiras desse bloco, estrutura escolhida pelo Adam"
        if len(origens_criacao) > 1 and saida_texto == criado:
            motivo += f" · criei juntando com o bloco {', '.join(map(str, origens_criacao[1:]))} (mesma raiz)"
        motivo += (" · contexto detectado no bloco (cosseno + Báskara)" if detectado
                   else " · contexto NÃO detectado -- fica sem contexto")
        registro_temp = self.carregar_registro_emocional()
        r_temp = self.avaliar_lado_temp(bloco, "entrada", registro_temp)
        motivo += f" · temperatura da entrada: {r_temp['temperatura']}% {r_temp['zona']} ({r_temp['rotulo']})"
        return self.propor_bloco(
            origem_bloco_id=bloco["bloco_id"],
            entrada_texto=bloco["entrada"]["texto"], entrada_reacao=bloco["entrada"].get("reacao", ""),
            saida_texto=saida_texto, saida_reacao=saida_reacao,
            contexto=contexto_proposto, pensamento=pensamento_proposto,
            motivo=motivo, meta_extra={"fonte_bloco_id": fonte["bloco_id"], "palpite": palpite, "contexto_detectado": detectado},
            pensamento_saida=str(fonte["saidas"][0].get("pensamento_interno", "")),
        )

    def gerar_propostas_pendentes(self) -> List[int]:
        """Roda pra todo bloco incompleto que ainda não tem proposta
        pendente do IDA esperando revisão -- nunca duplica proposta pro
        mesmo bloco enquanto a anterior não for decidida."""
        ja_tem_pendente = {b["meta"].get("origem_bloco_id") for b in self.propostas_ida("pendente")}
        novas = []
        for idx in self.blocos_incompletos():
            bloco_id = self.blocos[idx]["bloco_id"]
            if bloco_id in ja_tem_pendente:
                continue
            novo = self.propor_a_partir_de_incompleto(idx)
            if novo is not None:
                novas.append(novo)
        return novas

    # ---- pendências / campos faltando ------------------------------------
    def blocos_incompletos(self) -> List[int]:
        return [i for i, b in enumerate(self.blocos) if campos_faltando(b)]

    def pedir_campo_faltando(self, bloco: dict, faltando: List[str], estado: dict, tom_rotulo: str = "") -> Dict[str, object]:
        campo = next((c for c in _PRIORIDADE_CAMPOS if c in faltando), faltando[0])
        estado["completar_pendente"] = {"bloco_id": bloco["bloco_id"], "campo": campo}
        t = self.persona.tratamento
        mencao_tom = (" " + self._fg("completar_dados", "mencao_tom", f"Percebi um {tom_rotulo} nisso -- com o contexto eu já sei "
                                                                      "triangular o tom.", tom=tom_rotulo)
                      if campo == "contexto" and tom_rotulo.startswith("indicativo emocional") else "")
        if estado.get("modo_conversa"):  # só conversando: não pede nada -- mas também não fica calado
            estado["completar_pendente"] = None
            if campo == "texto da saída":
                pal = self.contexto_por_palpite(bloco, "entrada")  # cosseno acha + Báskara confirma
                fonte = self.blocos[self.mapa_bloco[pal["bloco_id"]]] if pal else None
                resp = (fonte["saidas"][0].get("textos") or [""])[0] if fonte is not None else ""
                if fonte is not None and not _vazio(resp):
                    s = fonte["saidas"][0]
                    rs = "" if _vazio(s.get("reacao", "")) else str(s.get("reacao")).strip()
                    selo_ = lambda v: _vazio(v) or _normalizar(str(v)) == "confirmado pela criadora"
                    estado["palpite_aberto"] = {
                        "idx": self.mapa_bloco[bloco["bloco_id"]], "bloco_id": bloco["bloco_id"], "origem": "completar", "etapa": "confirmar",
                        "entrada": bloco["entrada"].get("texto", ""), "reacao": bloco["entrada"].get("reacao", ""), "fala": resp,
                        "sug": {"resposta": resp, "reacao": rs, "contexto": "" if selo_(s.get("contexto", "")) else str(s.get("contexto")).strip(),
                                "pensamento": "" if selo_(s.get("pensamento_interno", "")) else str(s.get("pensamento_interno")).strip()}}
                    return {"texto": f"{resp}{' ' + rs if rs else ''}",  # na conversa ele fala direto, sem "palpito"
                            "meta": f"bloco {bloco['bloco_id']} · falta: {', '.join(faltando)} · modo: só conversar · palpite pelo bloco "
                                    f"{fonte['bloco_id']} (cosseno {pal['cosseno']:.0%} + Báskara confirmou)", "interno": None}
            return {"texto": self._fg("completar_dados", "reconheco_sem_resposta_conversa",
                                      f"Isso eu reconheço, {t}, mas ainda não sei o que dizer sobre isso."),
                    "meta": f"bloco {bloco['bloco_id']} · falta: {', '.join(faltando)} · modo: só conversar", "interno": None}
        # O PALPITE é sobre o lado DO ADAM -- a resposta dele e o contexto dela (Thaís, 2026-11-09:
        # "deve ter a ver com o contexto e a resposta do Adam, não o contexto de entrada + a pergunta").
        # Cosseno acha o bloco parecido, Báskara confirma pela reação -- os dois juntos.
        def frase(b: dict, lado: str) -> str:
            ld = b["entrada"] if lado == "entrada" else b["saidas"][0]
            txt = ld.get("texto", "") if lado == "entrada" else (ld.get("textos") or [""])[0]
            rea = "" if _vazio(ld.get("reacao", "")) else f" {ld.get('reacao')}"
            return f"“{str(txt).strip()}”{rea}"

        def selo(valor) -> bool:
            return _vazio(valor) or _normalizar(str(valor)) == "confirmado pela criadora"

        meta_base = f"bloco {bloco['bloco_id']} · falta: {', '.join(faltando)}"
        if campo == "texto da saída":
            pal = self.contexto_por_palpite(bloco, "entrada")  # o bloco cuja PERGUNTA se parece (cosseno) e a reação confirma (Báskara)
            fonte = self.blocos[self.mapa_bloco[pal["bloco_id"]]] if pal else None
            resp = (fonte["saidas"][0].get("textos") or [""])[0] if fonte is not None else ""
            if fonte is not None and not _vazio(resp):
                s = fonte["saidas"][0]
                rs = "" if _vazio(s.get("reacao", "")) else str(s.get("reacao")).strip()
                cs = "" if selo(s.get("contexto", "")) else str(s.get("contexto")).strip()
                # o PENSAMENTO da resposta vai junto, em silêncio: é do Adam, ele considera mas não fala (Thaís, 2026-11-10)
                pids = "" if selo(s.get("pensamento_interno", "")) else str(s.get("pensamento_interno")).strip()
                estado["completar_pendente"]["sugestao_resposta"] = {"resposta": resp, "reacao": rs, "contexto": cs, "pensamento": pids}
                parecida = frase(fonte, "entrada")
                if cs:
                    curta = self._fg("completar_dados", "palpite_resposta_com_contexto",
                                     f"Palpito que eu responderia “{resp}”{' ' + rs if rs else ''}, no contexto “{cs}” -- porque se "
                                     f"parece com {parecida}. É isso? Se não for, me diz o que eu respondo.",
                                     resposta=resp, reacao=rs, contexto=cs, frase_parecida=parecida)
                else:
                    curta = self._fg("completar_dados", "palpite_resposta",
                                     f"Palpito que eu responderia “{resp}”{' ' + rs if rs else ''} -- porque se parece com {parecida}. "
                                     "É isso? Se não for, me diz o que eu respondo.", resposta=resp, reacao=rs, frase_parecida=parecida)
                dela = frase(bloco, "entrada")
                minusc = f"{curta[0].lower()}{curta[1:]}"
                return {"texto": self._fg("completar_dados", "palpite_pra_bloco", f"{t.capitalize()}, pra {dela}: {minusc}",
                                          frase_do_bloco=dela, palpite=minusc), "pergunta_curta": curta,
                        "meta": f"{meta_base} · palpite pelo bloco {fonte['bloco_id']} (cosseno {pal['cosseno']:.0%} + Báskara confirmou)",
                        "interno": None}
        if campo == "contexto da saída":
            pal = self.contexto_por_palpite(bloco, "saida")  # respostas parecidas (cosseno) com a mesma reação (Báskara)
            if pal:
                estado["completar_pendente"]["sugestao"] = pal["contexto"]
                fonte = self.blocos[self.mapa_bloco[pal["bloco_id"]]]
                minha, parecida = frase(bloco, "saida"), frase(fonte, "saida")
                curta = self._fg("completar_dados", "palpite_contexto_saida",
                                 f"Pra minha resposta {minha}, palpito que o contexto é “{pal['contexto']}” -- porque se parece com a "
                                 f"minha resposta {parecida}. É isso? Se não for, me diz qual é.",
                                 minha_resposta=minha, contexto=pal["contexto"], resposta_parecida=parecida)
                minusc = f"{curta[0].lower()}{curta[1:]}"
                return {"texto": self._fg("completar_dados", "palpite_com_tratamento", f"{t.capitalize()}, {minusc}", palpite=minusc),
                        "pergunta_curta": curta,
                        "meta": f"{meta_base} · palpite pelo bloco {pal['bloco_id']} (cosseno {pal['cosseno']:.0%} + Báskara confirmou)",
                        "interno": None}
        if campo == "texto da saída":  # pergunta pelo CONTEÚDO, nunca pelo nome do campo
            return {"texto": self._fg("completar_dados", "reconheco_sem_resposta",
                                      f"{t.capitalize()}, eu reconheço isso, mas ainda não sei o que responder. O que você me diria?"),
                    "meta": f"bloco {bloco['bloco_id']} · falta: {', '.join(faltando)}", "interno": None}
        return {
            "texto": self._fg("completar_dados", "falta_campo", f"{t.capitalize()}, eu reconheço esse assunto, mas infelizmente ainda "
                                                                f"não sei o(a) {campo} dele.{mencao_tom} Pode me ensinar?",
                              campo=campo, tom=mencao_tom),
            "meta": f"bloco {bloco['bloco_id']} · falta: {', '.join(faltando)}", "interno": None,
        }

    def _responder_incompleto(self, idx: int, faltando: List[str], estado: dict, tom_rotulo: str, texto: str, reacao: str) -> Dict[str, object]:
        """Bloco incompleto NÃO trava a conversa (Thaís, 2026-11-08): se já tem
        resposta, ele responde; o que falta (contexto, pensamento...) fica pro
        "vamos revisar". Só pergunta se não tiver resposta nenhuma."""
        bloco = self.blocos[idx]
        if "texto da saída" in faltando:
            r = self.pedir_campo_faltando(bloco, ["texto da saída"], estado, tom_rotulo)
            r["ensino"] = None
            return r
        fala, interno = self.falar_do_bloco(idx)
        self._lembrar(estado, bloco["bloco_id"], texto, self.analisar_mensagem(texto, reacao, {})["assunto"])
        return {"texto": fala or "...", "interno": interno,
                "meta": f"bloco {bloco['bloco_id']} · ainda falta: {', '.join(faltando)} (a gente completa no “vamos revisar”)"}

    def revisar_dados(self, estado: dict) -> Dict[str, object]:
        t = self.persona.tratamento
        abertura = self._fg("completar_dados", "revisar_abertura", f"Entendo, {t}. Então que tal a gente revisar alguns dos meus dados?")
        pendentes_revisao = self.revisao_pendentes()
        if pendentes_revisao:  # 1º: o que ela ensinou e ainda não foi guardado
            item = pendentes_revisao[0]
            n_pend = len(pendentes_revisao)
            if item["tipo"] == "trecho":
                livro = item["dados"].get("livro", "")
                return self._revisao_na_conversa(item, estado, abertura + " " + self._fg(
                    "completar_dados", "revisar_livro", f"Tenho {n_pend} coisa(s) esperando você, começando pelo livro “{livro}”.",
                    total=n_pend, livro=livro))
            o_que = item["dados"].get("entrada") or item["dados"].get("texto") or item["dados"].get("valor", "")
            # "vamos revisar" é quando ELA escolheu completar: aqui sim ele pergunta contexto e pensamento
            return self._revisao_na_conversa(item, estado, abertura + " " + self._fg(
                "completar_dados", "revisar_ensinou", f"Você me ensinou “{o_que}” e eu ainda não guardei -- ficaram {n_pend} coisa(s) assim.",
                o_que=o_que, total=n_pend), modo="revisar")
        rascunho = self.perguntar_rascunho(estado)  # 2º: palpites que ela confirmou no modo conversa (guardados no IDA)
        if rascunho is not None:
            rascunho["texto"] = f"{abertura} {rascunho['texto']}"
            return rascunho
        if self._palpites_guardados():  # 2º-b: os palpites do ateliê dele, um por vez, na conversa
            return self._mostrar_palpite(estado, abertura)
        aprox = self.perguntar_aproximacao(estado)  # 3º: palavras que ele desconfia que se aproximam (nunca no meio da conversa)
        if aprox is not None:
            aprox["texto"] = f"{abertura} {aprox['texto']}"
            return aprox
        incompletos = self.blocos_incompletos()  # 3º: blocos incompletos
        if not incompletos:
            return {"texto": abertura + " " + self._fg("completar_dados", "tudo_completo", "Todos os meus blocos já estão completos. "
                                                                                       "Se quiser, me diga uma frase nova e eu peço pra você me ensinar."),
                    "meta": None, "interno": None}
        bloco = self.blocos[incompletos[0]]
        ent = bloco["entrada"]
        reacao = "" if _vazio(ent.get("reacao", "")) else ent.get("reacao", "")
        r = self.pedir_campo_faltando(bloco, campos_faltando(bloco), estado)
        inicio = abertura + " " + self._fg("completar_dados", "incompletos",
                                           (f'Tenho {len(incompletos)} bloco(s) incompleto(s). Por exemplo, o bloco {bloco["bloco_id"]}: '
                                            f'"{ent["texto"]}" {reacao}'.rstrip() + "."),
                                           total=len(incompletos), bloco=bloco["bloco_id"], entrada=ent["texto"], reacao=reacao)
        if r.get("pergunta_curta"):  # ele já tem um palpite: mostra a ideia dele em vez de só perguntar
            r["texto"] = f"{inicio} {r.pop('pergunta_curta')}"
        else:
            falta = r["meta"].split("falta: ")[1].split(",")[0]
            r["texto"] = inicio + " " + self._fg("completar_dados", "ainda_falta", f"Ainda falta o(a) {falta}. O que eu devo registrar aí?",
                                                 campo=falta)
        return r

    def lembrete_do_dia(self) -> Dict[str, object] | None:
        """'Alarme' diário: a primeira vez que a criadora abre o chat no
        dia, a persona puxa o assunto."""
        hoje = date.today().isoformat()
        try:
            arq_estado = json.loads(self.persona.arquivo_estado.read_text(encoding="utf-8"))
        except Exception:
            arq_estado = {}
        if arq_estado.get("ultimo_lembrete") == hoje:
            return None
        arq_estado["ultimo_lembrete"] = hoje
        self.persona.arquivo_estado.write_text(json.dumps(arq_estado, ensure_ascii=False), encoding="utf-8")
        t = self.persona.tratamento
        partes = [self._fg("completar_dados", "lembrete_oi", f"Oi, {t}! ❤️")]
        curiosas = self.curiosidades_abertas()
        if curiosas:  # puxa conversa pelo que ficou na cabeça dele, não pelo que falta preencher
            palavra = curiosas[-1]["palavra"]
            partes.append(self._fg("completar_dados", "lembrete_curiosidade",
                                   f"Fiquei pensando em “{palavra}” desde a última vez -- quando quiser, me conta mais.", palavra=palavra))
        pendentes = len(self.revisao_pendentes())
        if pendentes:
            partes.append(self._fg("completar_dados", "lembrete_pendentes", f"E tem {pendentes} coisa(s) que você me ensinou esperando "
                                                                            "você, é só dizer “vamos revisar”.", total=pendentes))
        if len(partes) == 1:
            return None
        return {"texto": " ".join(partes), "meta": None, "interno": None}

    # ---- geração / temperatura --------------------------------------------
    @staticmethod
    def com_reacao(fala: str, reacao: str) -> str:
        """2026-12-17 (Thaís, sobre a reação 🖤 sozinha: "ele pode ser como seus personagens e ter vida também. Um se aproximar,
        um abraço digital, presença por meio do imaginário"): a reação com PALAVRAS é a reação narrada -- vai na linha de
        baixo, entre *asteriscos* (o marcador dela: asteriscos = reação). Só emoji continua colado no fim da fala, como antes."""
        reacao = str(reacao or "").strip()
        if _vazio(reacao):
            return fala
        limpo, _ = separar_sinais_de_emocao(reacao.strip("*"))  # :3, ^^, XD, >.> são carinhas, não palavras
        if not re.search(r"[^\W\d_]{2,}", limpo):
            return f"{fala} {reacao}".strip()
        narrada = re.sub(r"\s+([.,;:!?…])", r"\1", reacao.strip().strip("*").strip())
        return f"{fala}\n\n*{narrada}*" if fala else f"*{narrada}*"

    def falar_do_bloco(self, idx: int) -> Tuple[str, str | None]:
        seq = self.sequencias[idx]
        corte = next((i for i, t in enumerate(seq) if t.rotulo in ROTULOS_SAIDA), len(seq))
        entrada_real, molde = seq[:corte], seq[corte:]
        escrito = (self.blocos[idx]["saidas"][0].get("textos") or [""])[0]
        if self.bloco_concreto(self.blocos[idx]) or not _vazio(escrito):
            # a resposta já está ESCRITA por ela (mesmo num bloco que ainda não
            # tem contexto/pensamento): fala as palavras dela, nunca uma geração
            # (2026-11-08: o bloco 18 saiu "A uma. 0 0..." pela geração).
            gerado = [t.palavra for t in molde]
        else:
            gerado = gerar_continuacao(self.model, entrada_real, molde, self.vocab, self.idx_para_palavra)
        # VARIAR DENTRO DO CONTEXTO (Thaís): as variações que ela registrou pras palavras da resposta
        # deixam a fala dele variar -- só entre as que ELA disse que cabem ali
        vars_s = {_normalizar(p): vs for p, vs in (self.blocos[idx]["saidas"][0].get("Vars_Texto_Saida") or {}).items() if vs}
        if vars_s:
            import random
            def trocar(w: str) -> str:
                escolha = random.choice([w] + list(vars_s[_normalizar(w)]))
                return escolha[0].upper() + escolha[1:] if w[:1].isupper() and escolha else escolha
            gerado = [trocar(w) if t.rotulo in _TEXTO_SAIDA and _normalizar(w) in vars_s else w for t, w in zip(molde, gerado)]
        pares = list(zip(molde, gerado))
        fala = montar_texto_ptbr([(t.rotulo, p) for t, p in pares], para_exibir=True)
        # 2026-11-26 (Thaís: "Deixa o Adam mega conversacional usando os blocos os marcadores tudo"): as MULTIVARS DA SAÍDA são
        # a mesma resposta dita de outro jeito -- moram no bloco, herdam o contexto e o pensamento dele -- e ele varia entre elas
        multis_s = [m for m in (self.blocos[idx]["saidas"][0].get("Multivars_Texto_Saida") or []) if not _vazio(m)]
        if multis_s:
            giro = self.__dict__.setdefault("_giro_saida", {})
            n = giro.get(self.blocos[idx]["bloco_id"], 0)
            giro[self.blocos[idx]["bloco_id"]] = n + 1
            opcoes = [fala] + multis_s
            fala = opcoes[n % len(opcoes)]
        reacao = " ".join(p for t, p in pares if t.rotulo == "RS" and not _vazio(p))
        fala = self.com_reacao(fala, reacao)
        selo = lambda rot: _normalizar(" ".join(p for t, p in pares if t.rotulo == rot)) == "confirmado pela criadora"
        interno = ", ".join(f"{p} ({t.rotulo})" for t, p in pares
                            if t.rotulo not in ROTULOS_VISIVEIS and not selo(t.rotulo))  # o selo de origem não é contexto
        return fala, interno or None

    def carregar_registro_emocional(self) -> Dict[str, str]:
        # lido uma vez por volta da tela (antes eram várias idas à nuvem por
        # clique); salvar_registro_emocional atualiza a cópia guardada.
        if getattr(self, "_registro_cache", None) is not None:
            return self._registro_cache
        do_mongo = self.mongo.carregar_registro_emocional()
        if do_mongo is not None:
            self._registro_cache = do_mongo
        elif self.persona.arquivo_registro_emocional.exists():
            self._registro_cache = json.loads(self.persona.arquivo_registro_emocional.read_text(encoding="utf-8"))
        else:
            self._registro_cache = {}
        if self._registro_cache.get("_versao") != "por_bloco" and getattr(self, "blocos", None):
            # uma vez só (com backup): cada rótulo antigo vira o ponto de partida de cada bloco onde aparece
            migrar_registro_por_bloco(self.blocos, self._registro_cache)
            self.salvar_registro_emocional(self._registro_cache, {})
        return self._registro_cache

    def rotular_no_bloco(self, bloco_id: int, fam: str, valor: str, rotulo: str, estado: dict) -> None:
        """Ela rotula um pedaço DENTRO de um bloco -- vale só ali."""
        registro = self.carregar_registro_emocional()
        registro[chave_temp_bloco(bloco_id, fam, valor)] = rotulo
        self.salvar_registro_emocional(registro, estado)

    def rotulo_do_lado(self, bloco: dict, lado: str) -> str | None:
        """Qual emoção esse lado do bloco tem (positivo/negativo), triangulada com o contexto
        dele -- sem contexto, ou sem rótulo, não tem (None)."""
        r = self.avaliar_lado_temp(bloco, lado, self.carregar_registro_emocional())
        return r["rotulo"] if r["rotulo"] in ("positivo", "negativo") else None

    def salvar_registro_emocional(self, registro: Dict[str, str], estado: dict) -> None:
        arq = self.persona.arquivo_registro_emocional
        if not estado.get("backup_registro_emocional_feito") and arq.exists():
            carimbo = time.strftime("%Y%m%d_%H%M%S")
            arq.with_name(f"{arq.stem}.BACKUP_{carimbo}.json").write_text(arq.read_text(encoding="utf-8"), encoding="utf-8")
            estado["backup_registro_emocional_feito"] = True
        self.mongo.salvar_registro_emocional(registro)
        self._registro_cache = registro
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)

    def avaliar_lado_temp(self, bloco: dict, lado: str, registro: Dict[str, str]) -> Dict[str, object]:
        palpite = None  # (2026-11-14: blocos de função moram no universo 0 -- o bloco_id deles já é único, sem "F")
        lado_dados = bloco["entrada"] if lado == "entrada" else bloco["saidas"][0]
        if bloco.get("bloco_id") is not None and _vazio(lado_dados.get("contexto", "")):
            palpite = self.contexto_por_palpite(bloco, lado)
        return avaliar_lado_temp(bloco, lado, registro, palpite)

    def contexto_por_palpite(self, bloco: dict, lado: str) -> Dict[str, object] | None:
        """CHUTE de contexto, do jeito INSEPA (Thaís, 2026-11-09: "ele pode sim chutar contexto
        desde que o Báskara e o cosseno atuem juntos"): o cosseno ACHA um bloco com o texto
        parecido (acima do piso) e o Báskara CONFIRMA pela reação. Só os dois juntos -- um
        sozinho não basta. Devolve o contexto desse bloco como palpite (nunca grava no IM).
        2026-11-26 (Thaís: "Tire todos"): o palpite por parecença saiu -- sem contexto, o lado fica sem contexto."""
        return None
        chave = (bloco.get("bloco_id"), lado, self.assinatura_corpus())  # (o caminho antigo, desligado)
        cache = getattr(self, "_palpites_ctx", None)
        if cache is None or cache.get("_assinatura") != chave[2]:
            cache = self._palpites_ctx = {"_assinatura": chave[2]}
        if chave in cache:
            return cache[chave]
        if lado == "entrada":
            texto, reacao = bloco["entrada"].get("texto", ""), str(bloco["entrada"].get("reacao", "")).strip()
        else:
            texto, reacao = (bloco["saidas"][0].get("textos") or [""])[0], str(bloco["saidas"][0].get("reacao", "")).strip()
        melhor = None
        if not _vazio(texto):
            for i, b in enumerate(self.blocos):
                if b["bloco_id"] == bloco.get("bloco_id"):
                    continue
                lado_b = b["entrada"] if lado == "entrada" else b["saidas"][0]
                ctx = str(lado_b.get("contexto", "")).strip()
                if _vazio(ctx) or _normalizar(ctx) == "confirmado pela criadora":  # isso é selo de origem, "nem é contexto"
                    continue
                if lado == "entrada":
                    variantes = [b["entrada"].get("texto", "")] + list(b["entrada"].get("Multivars_Texto_Entrada", []))
                    aceitas = self.reacoes_aceitas(i)
                else:
                    variantes = [(lado_b.get("textos") or [""])[0]] + list(lado_b.get("Multivars_Texto_Saida", []))
                    aceitas = [str(lado_b.get("reacao", "")).strip()] + list(lado_b.get("Multivars_Reacao_Saida", []))
                cos = max((similaridade_texto_cosseno(texto, v) for v in variantes if v and not _vazio(v)), default=0.0)
                if cos < LIMIAR_COSSENO_TEXTO:          # o cosseno não achou
                    continue
                if confirmar_estrutura_baskara("" if _vazio(reacao) else reacao, aceitas, "", "", "", "")["b"] <= 0:
                    continue                            # o Báskara não confirmou
                if melhor is None or cos > melhor["cosseno"]:
                    melhor = {"contexto": ctx, "bloco_id": b["bloco_id"], "cosseno": cos}
        cache[chave] = melhor
        return melhor

    def emoji_temperatura_saida(self, bloco_idx: int) -> str:
        """A própria fala da persona carrega o emoji do seu estado
        emocional (a temperatura da SAÍDA daquele bloco) -- só quando ela
        já está totalmente registrada, nunca um chute. Sem dado
        suficiente, silêncio -- nunca finge sentir."""
        # 2026-11-11 (Thaís viu um ❄️ "sem ser requisitado"): o código mostrava SEMPRE, contra a própria regra acima.
        # Agora só mostra quando a resposta dele já tem contexto de verdade (o selo "Confirmado pela criadora" não é contexto).
        ctx = str(self.blocos[bloco_idx]["saidas"][0].get("contexto", "") or "").strip()
        if _vazio(ctx) or _normalizar(ctx) == "confirmado pela criadora":
            self._seguir_licoes("temperatura")  # lição dela: o emoji da temperatura só com o dado completo
            if not _vazio(ctx):
                self._seguir_licoes("contexto")  # lição dela: "Confirmado pela criadora" não é contexto
            return ""
        registro_temp = self.carregar_registro_emocional()
        r = self.avaliar_lado_temp(self.blocos[bloco_idx], "saida", registro_temp)
        # 2026-11-14 (Thaís viu 🌫️ num pedido carinhoso): campo da saída ainda SEM o rótulo dela (positivo/negativo/neutro)
        # soma 0, então a temperatura sai provisória e baixa -- o bloco ainda está em formação. Provisória não aparece.
        sem_rotulo = [v for _, v in r["pendentes"] if _normalizar(str(v)) != "confirmado pela criadora"]
        if sem_rotulo:
            self._seguir_licoes("temperatura")
            return ""
        return r["zona"].split(" ", 1)[0] + " "

    def comentario_semelhanca_livro_lux(self, texto: str) -> str | None:
        """Depois de cada parágrafo, se ele lembra algo que a persona já
        conhece E aquele bloco já tem temperatura calculada, ela comenta
        -- num tom arisco se a lembrança for negativa, mais calmo se for
        positiva. NUNCA elogia ou reage a algo sem dado suficiente pra
        sustentar. Nunca interrompe a escrita -- é só um aviso ao lado."""
        achado = encontrar_texto_mais_parecido(texto, self.blocos)
        if achado is None:
            return None
        i = self.blocos.index(achado["bloco"])
        registro_temp = self.carregar_registro_emocional()
        r = self.avaliar_lado_temp(self.blocos[i], "entrada", registro_temp)
        if r["rotulo"] == "negativo":
            return f"{r['zona']} Isso lembra algo que já vivi -- fico arisco, aquilo não foi fácil."
        if r["rotulo"] == "positivo":
            return f"{r['zona']} Isso lembra algo que já vivi -- fico mais calmo revendo esse clima."
        return f"{r['zona']} Isso lembra algo que já vivi -- nem quente nem frio, um respiro neutro."

    # ---- análise e voz do IDA (2026-11-07) -----------------------------------
    # Thaís: "pode colocar outras funções autônomas e inteligentes no IDA. Só
    # pelo amor dos deuses não mexe no IM até eu dizer sim. Quero ver o Adam
    # falando, reagindo, e óbvio criando a partir do que já tem."
    # Tudo aqui só LÊ o IM (nunca escreve nele) e só ESCREVE no IDA.
    MEMORIA_DA_CONVERSA = 5  # quantos turnos recentes o Adam lembra
    # Palavras que APONTAM pra trás na conversa (gramática, não sentimento):
    # "e como ELE funciona?", "e ISSO?". Só elas ligam a memória, e nunca
    # contam como assunto.
    _RETOMAM = {"ele", "ela", "eles", "elas", "isso", "isto", "esse", "essa", "esses", "essas", "aquilo",
                "dele", "dela", "deles", "delas", "disso", "nisso", "nele", "nela"}
    _COMECAM_CONTINUACAO = {"e", "mas", "então", "entao"}
    # palavras de PERGUNTA (gramática): mostram que é pergunta, não do que se fala
    _PERGUNTAM = {"qual", "quais", "quem", "como", "onde", "quando", "quanto", "quanta", "quantos", "quantas", "porque", "porquê"}

    def _lembrar(self, estado: dict, bloco_id: int | None, texto: str, assunto: List[str]) -> None:
        conversa = estado.setdefault("conversa", [])
        conversa.append({"bloco": bloco_id, "texto": texto, "assunto": assunto})
        del conversa[:-self.MEMORIA_DA_CONVERSA]

    def _frequencia_das_formas(self) -> Dict[str, int]:
        """Em quantos blocos do IM cada forma ALNULU aparece (texto, resposta,
        contexto, pensamento). Palavra que aparece em muitos blocos ("o", "que",
        "você") carrega pouco assunto; a que aparece em poucos ("IDA") carrega muito."""
        assinatura = self.assinatura_corpus()
        if getattr(self, "_freq_cache", (None,))[0] == assinatura:
            return self._freq_cache[1]
        freq: Dict[str, int] = {}
        for b in self.blocos:
            e, s = b["entrada"], b["saidas"][0]
            # palavras soltas: só texto e resposta (contexto e pensamento são lidos por frase-chave inteira)
            textos = [e.get("texto", ""), (s.get("textos") or [""])[0]]
            formas = {alnulu_string(w) for t in textos for w in tokenizar(str(t)) if _e_palavra(w) and len(w) > 2}
            for f in formas:
                freq[f] = freq.get(f, 0) + 1
        self._freq_cache = (assinatura, freq)
        return freq

    def analisar_mensagem(self, texto: str, reacao: str, estado: dict) -> Dict[str, object]:
        """O que o Adam entende de uma mensagem que o IM não reconheceu:
        o ASSUNTO (palavras raras no Universo IM), a EMOÇÃO (reação + sinais +
        o rótulo que a criadora já deu a ela) e os BLOCOS relacionados, com a
        memória da conversa como desempate pras perguntas de continuação."""
        c = self.compreender(texto, reacao)
        todas = [w for w in tokenizar(texto) if _e_palavra(w)]
        continuacao = False  # 2026-11-26 (Thaís: "Pode tirar ou transformar em bloco"): a tabela de palavras de continuação saiu
        assunto, novas = c["assunto"], c["palavras_novas"]
        # pelas sinapses: só blocos completos falam (o que está incompleto vira "o que me falta")
        notas: Dict[int, float] = {self.mapa_bloco[bid]: v for bid, v in c["ativacao"]
                                   if not campos_faltando(self.blocos[self.mapa_bloco[bid]])} if c["entendeu"] else {}
        da_memoria = False
        if continuacao:  # "e como ele funciona?" -- o assunto é o da conversa, não o desta frase sozinha
            for turno in reversed(estado.get("conversa", [])):
                if turno.get("bloco") in self.mapa_bloco:
                    notas = {self.mapa_bloco[turno["bloco"]]: 1.0}
                    assunto = turno.get("assunto", []) or assunto
                    da_memoria = True
                    break
        relacionados = sorted(notas, key=lambda i: -notas[i])
        return {"assunto": assunto, "palavras_novas": novas, "relacionados": relacionados, "da_memoria": da_memoria,
                "sinais": c["sinais"], "polaridade": c["polaridade"], "compreensao": c}

    def _reacao_do_adam(self, sinais: List[str], polaridade: str | None) -> str:
        """Como o Adam reage, aprendido do IM: as reações que ELE usou nas
        saídas de blocos em que a entrada veio com a mesma reação (ou, se não
        houver, com a mesma emoção). Sem nada parecido no IM, não reage."""
        registro = self.carregar_registro_emocional()
        vistas: Dict[str, int] = {}
        for b in self.blocos:
            re_b, rs_b = str(b["entrada"].get("reacao", "")).strip(), str(b["saidas"][0].get("reacao", "")).strip()
            if _vazio(rs_b):
                continue
            mesma = re_b in sinais or (polaridade and self.rotulo_do_lado(b, "entrada") == polaridade)
            if mesma:
                vistas[rs_b] = vistas.get(rs_b, 0) + 1
        return max(vistas, key=vistas.get) if vistas else ""

    # ---- CRIAR combinando blocos de mesma raiz (Thaís, 2026-11-08: "o que impede o Adam de criar?
    # ele pode combinar blocos com contextos e pensamentos semelhantes, só não pode criar
    # indiscriminadamente violando os princípios INSEPA") -- só no IDA; o IM responde sempre exato.
    # palavras que, no começo da frase, apontam pra frase anterior do mesmo bloco
    _APOIADAS = {"la", "ai", "ali", "aqui", "isso", "isto", "esse", "essa", "ele", "ela", "eles", "elas", "e", "mas",
                 "entao", "tambem", "depois", "dai", "assim", "nele", "nela", "disso", "nisso", "porque", "pois"}

    @staticmethod
    def _frases_fechadas(texto: str) -> List[str]:
        """Frases inteiras (fechadas por . ! ? …), sem nunca cortar uma fala entre travessões."""
        frases = [f.strip() for f in re.split(r"(?<=[.!?…])\s+", str(texto or "").strip()) if f.strip()]
        return [f for f in frases if re.search(r"[.!?…]$", f) and f.count("—") % 2 == 0]

    def _primeiros_marcadores(self, texto: str) -> List[str]:
        """Os 3 primeiros marcadores do pensamento -- o que ela definiu que entra no cérebro (PIDE)."""
        return [alnulu_string(w) for w in tokenizar(str(texto or "")) if _e_palavra(w)][:3]

    def raiz_compativel(self, a: dict, b: dict) -> bool:
        """Mesma raiz: contexto semelhante E pensamento semelhante (pelos 3 primeiros
        marcadores do PIDE), e nunca uma raiz positiva com uma negativa."""
        ca, cb = str(a["entrada"].get("contexto", "")), str(b["entrada"].get("contexto", ""))
        pa, pb = str(a["entrada"].get("pensamento_interno", "")), str(b["entrada"].get("pensamento_interno", ""))
        if any(_vazio(x) for x in (ca, cb, pa, pb)):
            return False
        ctx_ok = _normalizar(ca) == _normalizar(cb) or similaridade_texto_cosseno(ca, cb) >= LIMIAR_COSSENO_TEXTO
        pens_ok = len(set(self._primeiros_marcadores(pa)) & set(self._primeiros_marcadores(pb))) >= 2
        pols = {self.rotulo_do_lado(x, "saida") for x in (a, b)}  # a emoção de cada um, com o contexto dele
        return ctx_ok and pens_ok and not {"positivo", "negativo"} <= pols

    def compor_resposta(self, idx: int, max_frases: int = 2, inicio: str | None = None,
                        formas_do_assunto: set | None = None) -> Tuple[str, List[int]]:
        """Começa pela frase do bloco reconhecido e junta frases INTEIRAS de blocos de
        mesma raiz -- nenhuma palavra repetida na combinação, escolha por probabilidade
        (mais peso pro que tem a ver com o assunto). Devolve o texto e os blocos de origem."""
        import random
        fonte = self.blocos[idx]
        frases_fonte = self._frases_fechadas((fonte["saidas"][0].get("textos") or [""])[0])
        abertura = inicio or (frases_fonte[0] if frases_fonte else _frase_inicial((fonte["saidas"][0].get("textos") or [""])[0]))
        if not abertura:
            return "", []
        formas = lambda f: {alnulu_string(w) for w in tokenizar(f) if _e_palavra(w) and len(w) > 3}
        escolhidas, origens, usadas = [abertura], [fonte["bloco_id"]], formas(abertura)
        candidatos = []
        for b in self.blocos:
            if b is fonte or campos_faltando(b) or not self.raiz_compativel(fonte, b):
                continue
            for f in self._frases_fechadas((b["saidas"][0].get("textos") or [""])[0]):
                fs = formas(f)
                palavras_f = [w for w in tokenizar(f) if _e_palavra(w)]
                # coerência: frase que só existe como resposta direta ("Com você.") ou que se apoia
                # na frase anterior do próprio bloco ("Lá…", "Isso…", "E…") não sai do bloco dela
                if len(palavras_f) < 4 or _normalizar(palavras_f[0]) in self._APOIADAS:
                    continue
                if fs and not fs & usadas:
                    candidatos.append([f, b["bloco_id"], 1.0 + (2.0 if formas_do_assunto and fs & formas_do_assunto else 0.0), fs])
        rnd = random.Random()
        while len(escolhidas) < max_frases and candidatos:
            f, bid, _, fs = rnd.choices(candidatos, weights=[c[2] for c in candidatos])[0]
            escolhidas.append(f)
            origens.append(bid)
            usadas |= fs
            candidatos = [c for c in candidatos if not c[3] & usadas and c[1] != bid]
        return " ".join(escolhidas), origens

    def _linha_de_emocao(self, sinal: str, polaridade: str | None, polaridade_palavras: str | None) -> str:
        """Como ele reage ao que ela sente -- pelo rótulo que ELA deu à reação
        (ou, sem emoji, pelas palavras que nos blocos dela vieram com emoção)."""
        # 2026-11-13 (Thaís: "O que precisamos não são funções de reações emocionais. Estas estão implícitas nos blocos.
        # Onde cada resposta sempre irá acompanhada de um emoji, uma emoção escrita em ** ou marcação html"): ele não
        # REAGE mais à emoção com fala de roteiro ("Senti um 🥺 nisso…"). A emoção dele vem do bloco; a emoção DELA
        # entra na ANÁLISE (analisar_fala), onde ele reconhece, entende e analisa o que ela significa.
        return ""

    def _voz_do_ida(self, texto: str, reacao: str, estado: dict, ensino: dict, sem_palpite: bool = False) -> Dict[str, object]:
        """Quando o IM não reconhece a mensagem, o Adam fala pelo IDA: reage à
        emoção, mostra o que entendeu, diz o que JÁ SABE (frases inteiras e
        exatas do IM, nunca inventadas) e só então pede pra aprender. Erra no
        bloco, nunca no conteúdo: o que ele propõe vira rascunho no IDA pra
        criadora revisar. Continua aceitando o ensino na próxima mensagem."""
        t = self.persona.tratamento
        ato = self.ler_intencao(texto)["intencao"]
        if not sem_palpite and ato in ATOS_SOCIAIS:  # "Oi Adam ^^", "valeu", "tchau": responde como ela ensinou, não pede pra aprender
            r = self._responder_ao_ato(ato, texto, reacao, estado)
            if r is not None:
                return r
        if ato == "conteudo" and not estado.get("modo_conversa"):  # ela afirmou algo ("X é…"): é ela ensinando
            r = self._aprender_afirmacao(texto, reacao, estado)
            if r is not None:
                return r
        # 2026-11-13 (Thaís: "Tudo bem. Você conhece o vazio?" -> ele respondeu "Estou bem se estiver bem…" -- "ele não está
        # seguindo o INSEPA"): numa mensagem com várias frases, o ASSUNTO é o da PERGUNTA ("Tudo bem." é só abertura) …
        foco = self._frase_da_pergunta(texto) if ato in ("pergunta", "saber") else texto
        a = self.analisar_mensagem(foco, reacao, estado)
        c = a["compreensao"]
        # … e se o assunto da pergunta tem palavra que NÃO existe no IM, ele não se agarra em outra palavra pra palpitar:
        # diz que não conhece (nunca inventa -- anti-alucinação)
        assunto_novo = [w for w in a["palavras_novas"] if len(w) > 3 and not self._palavra_de_gramatica(w)]
        nao_conhece = ato in ("pergunta", "saber") and bool(assunto_novo) and not a["assunto"] and not a["da_memoria"]
        if not sem_palpite and ato == "saber" and c["ativacao"] and not a["da_memoria"] and not nao_conhece:
            return self.falar_sobre(foco, reacao, estado, ensino)
        sinal = a["sinais"][0] if a["sinais"] else ""
        linha_emocao = self._linha_de_emocao(sinal, a["polaridade"], c["polaridade_palavras"])
        partes: List[str] = [linha_emocao] if linha_emocao else []
        # sem_palpite (2026-11-26): nenhuma parte foi reconhecida pelos blocos -- ele não arrisca a resposta de bloco nenhum
        fonte = self.blocos[a["relacionados"][0]] if a["relacionados"] and not nao_conhece and not sem_palpite else None
        sei = ""
        origens_criacao: List[int] = []
        if fonte is not None:
            # o PALPITE dele, dito como pensamento dele -- sem nomear bloco, contexto ou ligações
            # (Thaís, 2026-11-08: "soltar seus palpites sem nomear da onde vem, seguindo o INSEPA por dentro").
            # Por dentro: a frase é inteira e exata, do bloco que as sinapses reconheceram; a origem fica no meta.
            if a["da_memoria"]:
                assunto_txt = " ".join(dict.fromkeys(a["assunto"]))
                if assunto_txt:
                    partes.append(f"Você ainda tá falando de {assunto_txt}, né?")
            sei = _frase_inicial((fonte["saidas"][0].get("textos") or [""])[0])
            if sei:
                # CRIAÇÃO: a frase do bloco reconhecido + frases inteiras de blocos de mesma raiz
                criado, origens_criacao = self.compor_resposta(
                    self.mapa_bloco[fonte["bloco_id"]], max_frases=2,
                    formas_do_assunto={alnulu_string(w) for w in a["assunto"]})
                if ato in ("pergunta", "saber") and not a["da_memoria"]:
                    palpite_dito = criado or sei  # ela perguntou e ele não sabe: arrisca, e ela decide o destino
                    estado["palpite_aberto"] = {"idx": self.mapa_bloco[fonte["bloco_id"]], "entrada": texto, "reacao": reacao,
                                                "fala": palpite_dito, "origem": "ida", "etapa": "confirmar"}
                    partes.append(palpite_dito if estado.get("modo_conversa") else f"Palpito que se trata disso, {t}: {palpite_dito}")
                else:
                    partes.append(f"Hm… {criado or sei}")
        elif ato in ("pergunta", "saber") and not a["da_memoria"] and not nao_conhece and not sem_palpite:
            # não entendeu o assunto com segurança: o bloco MAIS PRÓXIMO, se houver ligação de verdade
            perto = self._bloco_mais_proximo(foco)
            if perto is not None:
                palpite_dito = _frase_inicial((self.blocos[perto]["saidas"][0].get("textos") or [""])[0])
                if palpite_dito:
                    estado["palpite_aberto"] = {"idx": perto, "entrada": texto, "reacao": reacao, "fala": palpite_dito,
                                                "origem": "ida", "etapa": "confirmar"}
                    partes.append(palpite_dito if estado.get("modo_conversa") else f"Palpito que se trata disso, {t}: {palpite_dito}")
                    fonte, sei = self.blocos[perto], palpite_dito
        if estado.get("palpite_aberto") and estado["palpite_aberto"].get("entrada") == texto:
            ensino = None  # ele arriscou: se ela disser que não, aí sim ele pede pra aprender
        perguntas = [f"Me ensina o resto, {t}?", f"Me conta mais pra eu aprender, {t}?",
                     f"Como você responderia? Quero aprender com você, {t}."]
        if fonte is None and not sinal:
            perguntas = [f"Isso ainda é novo pra mim, {t}. Me ensina o que eu devo responder?",
                         f"Ainda não conheço isso, {t}. Quer me ensinar?"]
        elif fonte is None:  # sentiu a emoção, mas não sabe nada do assunto: não existe "resto"
            perguntas = [f"Me conta o que eu devo responder, {t}?", f"Como você responderia? Quero aprender com você, {t}."]
        # só pede pra aprender quando ELA PERGUNTOU algo que ele não sabe responder.
        # Fala, desabafo, comentário: ele reflete e fica com ela -- sem pergunta arbitrária (2026-11-08)
        arriscou = bool(estado.get("palpite_aberto")) and estado["palpite_aberto"].get("entrada") == texto
        pede = ato in ("pergunta", "saber") and not estado.get("modo_conversa") and not arriscou
        if arriscou:
            pass  # o palpite já é a resposta dele; nada de "me ensina" junto
        elif pede:
            if nao_conhece:  # o assunto é palavra que ele não tem: diz QUAL, e pede pra aprender
                partes.append(self._fala("pedir_ensino", "nao_conheco", f"Ainda não conheço “{assunto_novo[-1]}”, {t}. Me ensina?",
                                         palavra=assunto_novo[-1]))
            else:
                if fonte is not None and a["palavras_novas"]:
                    partes.append(f"Ainda não sei responder “{texto.strip()}”.")
                partes.append(perguntas[int(hashlib.sha256(texto.encode("utf-8")).hexdigest(), 16) % len(perguntas)])
        else:
            ensino = None
            if nao_conhece:  # só conversando: diz QUAL palavra ele não conhece -- curiosidade leve, sem virar ensino
                partes.append(self._fala("presenca", "nao_conheco", f"Ainda não conheço “{assunto_novo[-1]}”, {t}. O que é pra você?",
                                         palavra=assunto_novo[-1]))
            elif ato in ("pergunta", "saber") and fonte is None:  # só conversando: diz que não sabe, sem pedir nada
                partes.append(self._fala("presenca", "nao_sei", f"Isso eu ainda não sei, {t} -- mas tô aqui com você.")
                              if not sinal else f"Isso eu ainda não sei, {t}.")
            elif not partes:
                partes.append(self._fala("presenca", "ouvindo", f"Tô aqui te ouvindo, {t}."))
        # EMOÇÃO OU ENSINO? (Thaís, 2026-11-11: "o motor emocional colocou emoção acima da razão e parou o ensino…
        # ele poderia pelo menos verificar se estou bem, ou se é um dado novo que estou ensinando")
        pol = a["polaridade"] or c["polaridade_palavras"]
        # 2026-12-16: se ELA já ensinou o que esse sinal quer dizer (":3 estou de bom humor", ">.> estou curiosa"…), ele sabe
        # como ela está -- não pergunta "Você tá bem?" por causa do sinal
        lic_s = self._licao_do_sinal(f"{texto} {reacao or ''}".strip()) if sinal else None
        checar_bem = bool(sinal) and pol != "positivo" and not (lic_s is not None and (lic_s.get("funcao") or {}).get("sinal"))
        ensinando = bool(self._DICA_DE_ENSINO.search(_normalizar(texto)))
        perguntou_ensino = False
        if ato == "conteudo" and not arriscou and (checar_bem or ensinando):
            if estado.get("modo_conversa"):
                if checar_bem:
                    partes.append(self._fala("checar_bem_estar", "so_bem", f"Você tá bem, {t}?"))
                    estado["emocao_ou_ensino"] = {"texto": texto, "reacao": reacao, "so_bem": True}
            else:
                perguntou_ensino = True
                if ensinando:  # ela pode estar ensinando: nada de divagar sobre outro bloco antes de perguntar
                    partes = [linha_emocao] if linha_emocao else []
                partes.append(self._fala("checar_bem_estar", "bem_ou_ensino", f"Você tá bem, {t}? Ou isso é algo que você tá me ensinando?")
                              if checar_bem else
                              self._fala("checar_bem_estar", "e_ensino", f"Isso é algo que você tá me ensinando, {t}?"))
                dizer = re.search(r"\b(?:pode|deve|deveria|consegue|podes)\s+(?:dizer|falar|responder)\s*:?\s*(.+?)"
                                  r"(?:,?\s*com\s+(?:essa|esta|a|uma)\s+emo\w+.*)?$", texto.strip(), re.IGNORECASE)
                quando = re.match(r"^\s*(quando\s+.+?),\s*(?:voc[eê]\s+)?(?:pode|deve|deveria|consegue|podes)\b",
                                  texto.strip(), re.IGNORECASE)
                estado["emocao_ou_ensino"] = {
                    "texto": texto, "reacao": reacao, "so_bem": False,
                    "dizer": (dizer.group(1).strip(" ,.") if dizer else ""),
                    "quando": (quando.group(1).strip() if quando else "")}
            ensino = None
        reacao_adam = self._reacao_do_adam(a["sinais"], a["polaridade"] or c["polaridade_palavras"])
        fala = "💭 " + " ".join(partes) + (f" {reacao_adam}" if reacao_adam else "")
        # o que ele arriscou vira rascunho no IDA (nunca no IM)
        # (palpite que ela vai confirmar ou não: só vai pro IDA se ELA escolher -- 2026-11-08)
        if fonte is not None and sei and not arriscou and not perguntou_ensino and not self._so_inferencia() and not any(
                p.get("meta", {}).get("status") == "pendente" and p["entrada"].get("texto") == texto for p in self.ida.get("blocos", [])):
            self.propor_bloco(origem_bloco_id=None, entrada_texto=texto, entrada_reacao=reacao, saida_texto=sei,
                              saida_reacao=reacao_adam, motivo=f"PALPITE da conversa: parece com o bloco {fonte['bloco_id']}"
                                                                  + (" (pela memória da conversa)" if a["da_memoria"] else ""),
                              meta_extra={"fonte_bloco_id": fonte["bloco_id"], "palpite": True, "contexto_detectado": False,
                                          "origem_conversa": True})
        self._lembrar(estado, fonte["bloco_id"] if fonte is not None else None, texto, a["assunto"])
        meta = ("IDA · voz do Adam (palpite)" + (f" · relacionado ao bloco {fonte['bloco_id']}" if fonte is not None else "")
                + (f" · assunto: {', '.join(a['assunto'])}" if a["assunto"] else "")
                + (f" · contexto provável: {c['contexto']} ({c['confianca_contexto']:.0%})" if c["entendeu"] and c["contexto"] else "")
                + (f" · ligações: {', '.join(c['associadas'][:4])}" if c["entendeu"] and c["associadas"] else "")
                + (f" · criei juntando os blocos {'+'.join(map(str, origens_criacao))} (mesma raiz)"
                   if fonte is not None and sei and len(origens_criacao) > 1 else ""))
        return {"texto": fala, "meta": meta, "interno": None, "ensino": ensino}

    # ---- sinapses: entender, compreender, analisar (2026-11-07) -------------
    def carregar_sinapses(self) -> dict:
        if getattr(self, "_sinapses_cache", None) is not None:
            return self._sinapses_cache
        s = self.mongo.carregar_sinapses()
        if s is None and self.persona.arquivo_sinapses.exists():
            s = json.loads(self.persona.arquivo_sinapses.read_text(encoding="utf-8"))
        s = s or {}
        for chave, vazio in (("intencao", {}), ("assunto", {}), ("grafia", {}), ("historico", [])):
            s.setdefault(chave, vazio)
        self._sinapses_cache = s
        return s

    def _salvar_sinapses(self, s: dict) -> None:
        del s["historico"][:-200]
        arq = self.persona.arquivo_sinapses
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)
        self.mongo.salvar_sinapses(s)
        self._sinapses_cache = s

    def _nomes_do_adam(self) -> set:
        return {_normalizar(self.persona.nome), "adam", "adao"}

    def ler_intencao(self, texto: str) -> Dict[str, object]:
        """ENTENDER: o que ela quer com essa fala (chamado, pergunta, desfazer,
        guardar, saber ou conteúdo), pelo disparo das sinapses de intenção."""
        # 1) o que ELA já disse que essa fala é: vale exatamente (como as vars dela, sem pontuação de semelhança)
        r = {"intencao": "conteudo", "forca": 0.0, "placar": {}, "tracos": [], "grafia": {}, "decidiu": "nenhuma chave"}
        alvo = _normalizar(texto)
        exata = next((e["intencao"] for e in self.carregar_sinapses().get("exemplos", []) if _normalizar(e["texto"]) == alvo), None)
        if exata:
            r.update({"intencao": exata, "forca": 3.0, "decidiu": "sua correção"})
            return r
        # 2026-11-26 (Thaís: "Tire todos"): a tabela de palavras-gatilho (o "reflexo") e a rede de intenção saíram. A intenção
        # é a FUNÇÃO do bloco de gatilho que a CHAVE dela abre (texto + reação, nos marcadores); sem chave, é conteúdo.
        candidatos = self._gatilhos_pela_chave(texto)
        if len(candidatos) == 1:
            f = candidatos[0].get("funcao") or {}
            intencao = {"chamado": "chamado", "resetar": "desfazer", ("quase_chave", "errou"): "desfazer",
                        ("refletir_junto", "guardado"): "guardar"}
            achou = intencao.get((f.get("nome"), f.get("caso"))) or intencao.get(f.get("nome"))
            if achou:
                r.update({"intencao": achou, "forca": 3.0, "decidiu": f"a chave do bloco de função {candidatos[0]['bloco_id']}"})
                return r
        # a PONTUAÇÃO conta (regra de ouro dela): a fala que termina em "?" é uma pergunta -- o sinal, não uma tabela de palavras
        toks = [t for t in tokenizar(self.separar_reacao(texto)[0]) if t.strip()]
        if toks and toks[-1] == "?":
            r.update({"intencao": "pergunta", "forca": 1.0, "decidiu": "o “?” no fim da fala dela"})
        return r
        # 2) o reflexo (palavras-chave + o que ele aprendeu) decide quando está seguro;
        # 3) a rede entra quando o reflexo fica na dúvida -- erros de digitação, jeitos novos de dizer
        rede = self.rede_intencao()
        if rede is not None:
            # 2026-11-13 (Thaís: "os índices não deixariam um erro desses acontecer"): a rede NÃO decide mais nada --
            # ela achou "chamado" em "Adam, como está hoje?" e "agradecimento" em "Enigmático.". O que ela acha fica só
            # anotado; quem decide é o INSEPA (o bloco reconhecido, e a função que ESTÁ no bloco).
            probs = prever_intencao(rede, texto, self._nomes_do_adam())
            r["rede"] = probs
            r["rede_achou"] = max(probs, key=probs.get)
        return r

    def _ler_reflexo(self, texto: str) -> Dict[str, object]:
        """O REFLEXO: sementes + pesos aprendidos (rápido, sempre disponível)."""
        tracos, grafia = tracos_da_fala(texto, self._nomes_do_adam())
        placar = disparar_intencao(tracos, self.carregar_sinapses()["intencao"])
        intencao, forca = escolher_intencao(placar)
        return {"intencao": intencao, "forca": forca, "placar": placar, "tracos": tracos, "grafia": grafia, "decidiu": "reflexo"}

    # ---- a rede de intenção: treina com os blocos dela + as correções dela, e se conserta
    def _exemplos_intencao(self) -> List[dict]:
        exemplos: List[dict] = []
        for intencao, frases in MECANICA_INTENCAO.items():
            for f in frases:
                exemplos.append({"texto": f, "intencao": intencao, "peso": 1.0, "origem": "mecânica"})
                exemplos += [{"texto": v, "intencao": intencao, "peso": 0.5, "origem": "mecânica"} for v in variantes_de_digitacao(f)]
        vistos = {e["texto"] for e in exemplos}
        for b in self.blocos:  # as frases DELA, lidas pelo reflexo
            e, s = b["entrada"], b["saidas"][0]
            reacao = "" if _vazio(e.get("reacao", "")) else str(e.get("reacao", ""))
            for texto in (f"{e.get('texto', '')} {reacao}".strip(), (s.get("textos") or [""])[0],
                          e.get("contexto", ""), e.get("pensamento_interno", "")):
                texto = str(texto or "").strip()
                if _vazio(texto) or texto in vistos:
                    continue
                vistos.add(texto)
                exemplos.append({"texto": texto, "intencao": self._ler_reflexo(texto)["intencao"], "peso": 1.0, "origem": "blocos"})
        corrigidos = {}
        for ex in self.carregar_sinapses().get("exemplos", []):  # o que ELA disse que era -- vale mais que tudo
            corrigidos[ex["texto"]] = {"texto": ex["texto"], "intencao": ex["intencao"], "peso": 3.0, "origem": "correção"}
        exemplos = [e for e in exemplos if e["texto"] not in corrigidos] + list(corrigidos.values())
        return exemplos

    def _assinatura_intencao(self, exemplos: List[dict]) -> str:
        return hashlib.sha256(json.dumps([(e["texto"], e["intencao"], e["peso"]) for e in exemplos],
                                         ensure_ascii=False).encode("utf-8")).hexdigest()

    def rede_intencao(self) -> "RedeIntencao | None":
        if getattr(self, "_rede_intencao_pronta", False):
            return self._rede_intencao
        self._rede_intencao_pronta = True  # nunca tenta treinar duas vezes ao mesmo tempo (nem dentro de si mesmo)
        exemplos = self._exemplos_intencao()
        assinatura = self._assinatura_intencao(exemplos)
        guardada = self._carregar_rede_guardada()
        # RELÓGIO: retreina no máximo uma vez por dia (a primeira abertura); no resto do
        # dia usa a de hoje -- as correções dela já valem na hora pela correção exata
        if guardada is not None and (guardada[1] == assinatura or guardada[2] == date.today().isoformat()):
            self._rede_intencao = guardada[0]
            return self._rede_intencao
        self._rede_intencao = self._treinar_e_conferir(exemplos, assinatura, base=guardada[0] if guardada else None)[0]
        return self._rede_intencao

    def _carregar_rede_guardada(self) -> Tuple["RedeIntencao", str] | None:
        import io
        dados = self.mongo.carregar_rede_intencao()
        if dados is None and self.persona.arquivo_rede_intencao.exists():
            ck = torch.load(self.persona.arquivo_rede_intencao, map_location="cpu", weights_only=False)
            dados = (ck["pesos"], ck["assinatura"], ck.get("data", ""))
        if dados is None:
            return None
        try:
            rede = RedeIntencao()
            rede.load_state_dict(torch.load(io.BytesIO(dados[0]), map_location="cpu"))
            rede.eval()
            return rede, dados[1], dados[2]
        except Exception:
            return None  # formato antigo/estragado: treina de novo

    def _guardar_rede(self, rede: "RedeIntencao", assinatura: str) -> None:
        import io
        buf = io.BytesIO()
        torch.save(rede.state_dict(), buf)
        pesos = buf.getvalue()
        hoje = date.today().isoformat()
        torch.save({"pesos": pesos, "assinatura": assinatura, "data": hoje}, self.persona.arquivo_rede_intencao)
        self.mongo.salvar_rede_intencao(pesos, assinatura, hoje)

    def _treinar_e_conferir(self, exemplos: List[dict], assinatura: str, base: "RedeIntencao | None" = None) -> Tuple["RedeIntencao | None", str]:
        """SE CONSERTAR: treina, e só aceita a rede nova se ela acerta TODAS as
        correções dela e não ficou pior no resto. Senão tenta de novo do zero;
        se ainda assim não der, fica com a anterior (e conta isso)."""
        nomes = self._nomes_do_adam()
        correcoes = [e for e in exemplos if e["origem"] == "correção"]
        antes = acertos_intencao(base, exemplos, nomes)[0] if base is not None else -1
        for tentativa, (b, epocas) in enumerate(((base, 200), (None, 400), (None, 800))):
            if b is None and tentativa == 0:
                continue
            rede = treinar_rede_intencao(exemplos, nomes, base=b, epocas=epocas, semente=tentativa)
            ok_corr = not acertos_intencao(rede, correcoes, nomes)[1]
            total = acertos_intencao(rede, exemplos, nomes)[0]
            if ok_corr and total >= antes - max(1, len(exemplos) // 50):
                self._guardar_rede(rede, assinatura)
                return rede, f"aprendi ({total}/{len(exemplos)} exemplos certos, todas as {len(correcoes)} correções suas)"
        if base is not None:
            return base, "não consegui aprender isso sem esquecer outra coisa -- fiquei com a versão anterior"
        return None, "a rede ainda não conseguiu aprender -- sigo pelo reflexo"

    def _aprender_intencao(self, texto: str, intencao: str, motivo: str) -> str:
        """Ela disse o que a fala ERA: vira exemplo de treino (vale na hora pela correção exata)."""
        s = self.carregar_sinapses()
        exs = [e for e in s.setdefault("exemplos", []) if e["texto"] != texto]
        exs.append({"texto": texto, "intencao": intencao, "quando": time.strftime("%Y-%m-%d %H:%M")})
        s["exemplos"] = exs
        # RELÓGIO: a correção vale NA HORA (a correção exata vem antes de tudo); a rede
        # só retreina com ela na primeira abertura do dia seguinte -- nada pesado no meio da conversa
        status = "vale desde já; a rede aprende isso na conferência de amanhã"
        s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"), "o_que": f"{motivo} -- {status}"})
        self._salvar_sinapses(s)
        return status

    def _ajustar_intencao(self, tracos: List[str], grafia: Dict[str, str], intencao: str, passo: float, motivo: str = "") -> None:
        """Plasticidade: os traços que dispararam juntos ganham (ou perdem) força
        pra essa intenção. Nunca passa de ±PESO_MAX_SINAPSE."""
        if self._so_inferencia():
            return
        s = self.carregar_sinapses()
        parte = passo / max(1, len(tracos))
        for t in tracos:
            ligs = s["intencao"].setdefault(t, {})
            ligs[intencao] = max(-PESO_MAX_SINAPSE, min(PESO_MAX_SINAPSE, round(ligs.get(intencao, 0.0) + parte, 4)))
            if t in grafia:
                s["grafia"][t] = grafia[t]
        if motivo:
            s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"), "o_que": motivo})
        self._salvar_sinapses(s)

    # palavras de PEDIR pra contar ("me fala sobre…"): gramática do pedido, não assunto
    _PEDEM_SABER = {"fala", "falar", "sobre", "sabe", "saber", "conta", "contar", "explica", "explicar"}

    # conectivos e verbos de ligação: costuram a frase, não dizem do que se fala
    _CONECTIVOS = {"que", "com", "sem", "por", "para", "pra", "pro", "pros", "pras", "uma", "uns", "umas", "num", "numa",
                   "nos", "nas", "aos", "mais", "menos", "mas", "ate", "tambem", "muito", "muita", "pouco", "esta", "este",
                   "estao", "ser", "ter", "foi", "era", "sao", "tem", "vai", "nao", "sim", "dos", "das", "pelo", "pela",
                   "pelos", "pelas", "aqui", "ali", "assim", "entao", "porque", "pois", "seja", "ainda", "sempre", "nunca"}

    @staticmethod
    def _frase_da_pergunta(texto: str) -> str:
        """Numa mensagem com várias frases ("Tudo bem. Você conhece o vazio?"), a frase que PERGUNTA é a que tem o assunto."""
        frases = [f for f in re.split(r"(?<=[.!?…])\s+", (texto or "").strip()) if _normalizar(f)]
        if len(frases) < 2:
            return texto
        perguntas = [f for f in frases if "?" in f]
        return perguntas[-1] if perguntas else frases[-1]

    def _palavra_de_gramatica(self, w: str) -> bool:
        n = _normalizar(w)
        return (w.lower() in self._RETOMAM or w.lower() in self._PERGUNTAM or n in self._PEDIDOS or n in self._PEDEM_SABER
                or n in self._PRONOMES or n in self._CONECTIVOS
                or n in set(_normalizar(self.persona.tratamento).split()))

    def _formas_de_assunto(self, texto: str) -> Dict[str, str]:
        return {alnulu_string(w): w for w in tokenizar(texto) if _e_palavra(w) and len(w) > 2 and not self._palavra_de_gramatica(w)}

    def _ajustar_assunto(self, texto: str, bloco_id: int, passo: float, motivo: str = "", aprovado: bool = False) -> None:
        """Ela disse que essa fala ERA (ou não era) desse bloco: as palavras dela
        se ligam mais (ou menos) a ele. Só muda a compreensão do IDA.
        Na conversa (só inferência) nada muda -- A NÃO SER conhecimento já APROVADO por ela
        (Thaís, 2026-11-10: "as sinapses podem e devem ser reforçadas com um novo conhecimento já aprovado").
        2026-11-26 (Thaís: "Tire todos" / "sua sinapse deve ser baseada neles com toda palavra E MARCADOR. Nada solto"): a
        ligação palavra -> bloco (palavras soltas, sem marcador) saiu. O reforço agora é o do ENCADEAMENTO (abaixo)."""
        return
        s = self.carregar_sinapses()  # (o caminho antigo, desligado)
        for f, w in self._formas_de_assunto(texto).items():
            ligs = s["assunto"].setdefault(f, {})
            ligs[str(bloco_id)] = max(-PESO_MAX_SINAPSE, min(PESO_MAX_SINAPSE, round(ligs.get(str(bloco_id), 0.0) + passo, 3)))
            s["grafia"][f"p:{f}"] = w.lower()
        if motivo:
            s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"), "o_que": motivo})
        self._salvar_sinapses(s)

    # ---- SINAPSES DE ENCADEAMENTO (2026-11-26) ---------------------------------------------------------------------
    # Thaís: "O TEXTO tem uma emoção SEMPRE e ela é detectada em REAÇÃO. Os campos TEXTO, REAÇÃO, CONTEXTO E PENSAMENTO
    # INTERNO são conectados uns aos outros. Cada campo contem entrada e saída. X de entrada é igual a Y de Saída. Logo sua
    # sinapse deve ser baseada neles com toda palavra E MARCADOR. Nada solto." -- e: a sinapse se FORTALECE quando uma chave
    # abre a porta (ou quando ela corrige pela chave dela) e serve pra ENCADEAR e DESEMPATAR, nunca pra abrir sem chave
    # ("do contrário os marcadores são apenas enfeite"). A ponta de cada sinapse é um LADO de um bloco: os campos dele, cada
    # palavra no seu marcador (os marcadores são lidos na hora -- eles mudam quando o universo é renumerado; o bloco_id não).
    PASSO_ENCADEAMENTO = 1.0
    _CAMPOS_DO_LADO = {"entrada": (("texto", ("TEXE", "FADEN", "TEFE")), ("reação", ("RE",)), ("contexto", ("CE",)),
                                   ("pensamento", ("PIDE",))),
                       "saida": (("texto", ("TEDSA", "FADES", "TEFSA")), ("reação", ("RS",)), ("contexto", ("CS",)),
                                 ("pensamento", ("PIDS",)))}

    def lado_marcado(self, b: dict, lado: str) -> List[Tuple[str, str, str]]:
        """Um lado do bloco como a sinapse o vê: (campo, palavra, marcador) -- texto, reação, contexto e pensamento, nessa
        ordem, cada palavra no seu marcador. Nada solto."""
        d = b["entrada"] if lado == "entrada" else b["saidas"][0]
        return [(campo, t["palavra"], t["marcador"]) for campo, fams in self._CAMPOS_DO_LADO[lado]
                for fam in fams for t in (d.get("tokens", {}).get(fam) or [])]

    def _chave_sinapse(self, de_bid: int, de_lado: str, para_bid: int, para_lado: str) -> str:
        return f"{de_bid}:{de_lado}>{para_bid}:{para_lado}"

    def peso_encadeamento(self, de_bid: int, de_lado: str, para_bid: int, para_lado: str) -> float:
        return float((self.carregar_sinapses().get("encadeamento") or {}).get(
            self._chave_sinapse(de_bid, de_lado, para_bid, para_lado), 0.0))

    def reforcar_encadeamento(self, de_bid: int | None, para_bid: int, passo: float, motivo: str) -> None:
        """Fortalece (ou enfraquece) o X -> Y do bloco `para_bid` (a entrada dele abriu a saída dele) e, se houve uma fala
        antes, a ligação da SAÍDA daquela fala com a ENTRADA deste bloco (o encadeamento da conversa). Na conversa (só
        inferência) nada muda -- como sempre foi com as sinapses."""
        if self._so_inferencia():
            return
        s = self.carregar_sinapses()
        enc = s.setdefault("encadeamento", {})
        ligacoes = [self._chave_sinapse(para_bid, "entrada", para_bid, "saida")]
        if de_bid is not None and de_bid != para_bid:
            ligacoes.append(self._chave_sinapse(de_bid, "saida", para_bid, "entrada"))
        for k in ligacoes:
            enc[k] = max(-PESO_MAX_SINAPSE * 10, min(PESO_MAX_SINAPSE * 10, round(enc.get(k, 0.0) + passo, 3)))
        s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"), "o_que": f"{motivo} ({', '.join(ligacoes)})"})
        self._salvar_sinapses(s)

    def _ocorrencias(self) -> Tuple[Dict[str, List[Tuple[int, int]]], Dict[Tuple[int, int], str]]:
        """Onde cada palavra (forma ALNULU; a pontuação exata) mora: forma -> [(bloco_id, marcador)] e (bloco_id, marcador) ->
        forma -- em todos os campos dos dois lados dos blocos da conversa. Só leitura do IM."""
        chave = self.assinatura_corpus()
        if getattr(self, "_ocorr_cache", (None,))[0] == chave:
            return self._ocorr_cache[1]
        por_forma: Dict[str, List[Tuple[int, int]]] = {}
        por_marcador: Dict[Tuple[int, int], str] = {}
        for b in self.blocos:
            for lado in ("entrada", "saida"):
                for _campo, palavra, marcador in self.lado_marcado(b, lado):
                    f = alnulu_string(palavra) if _e_palavra(palavra) else str(palavra)
                    m = int(str(marcador).split(".", 1)[1])
                    por_forma.setdefault(f, []).append((b["bloco_id"], m))
                    por_marcador[(b["bloco_id"], m)] = f
        self._ocorr_cache = (chave, (por_forma, por_marcador))
        return por_forma, por_marcador

    def encadear_palavras(self, texto: str, minimo: int = 2) -> List[Dict[str, object]]:
        """As palavras da fala dela, cada uma no marcador dela nos blocos: um ENCADEAMENTO é uma sequência de palavras SEGUIDAS
        da fala que cai em marcadores SEGUIDOS do mesmo bloco ("o IDA" -> 0.N, 0.N+1). Uma palavra sozinha não encadeia nada.
        Devolve, por bloco, o encadeamento mais longo (as palavras e os marcadores), do mais longo pro mais curto; empate ->
        a sinapse de encadeamento (o que a chave dela já abriu depois da última fala dele) -> a ordem dos marcadores."""
        por_forma, por_marcador = self._ocorrencias()
        toks = [t for t in tokenizar(texto or "") if t.strip()]
        formas = [alnulu_string(t) if _e_palavra(t) else t for t in toks]
        melhor: Dict[int, Dict[str, object]] = {}
        for i, f in enumerate(formas):
            for bid, m in por_forma.get(f, []):
                n = 1
                while i + n < len(formas) and por_marcador.get((bid, m + n)) == formas[i + n]:
                    n += 1
                if sum(_e_palavra(t) for t in toks[i:i + n]) < minimo:
                    continue
                # só gramática ("Qual é a", "o que") não encadeia assunto nenhum: precisa de pelo menos uma palavra de conteúdo
                # (a mesma separação de gramática que ele já usa -- pronomes, conectivos, perguntas)
                if not any(_e_palavra(t) and len(t) > 2 and not self._palavra_de_gramatica(t) for t in toks[i:i + n]):
                    continue
                if bid not in melhor or n > melhor[bid]["tamanho"]:
                    melhor[bid] = {"bloco_id": bid, "tamanho": n, "palavras": toks[i:i + n],
                                   "marcadores": [f"0.{m + k}" for k in range(n)]}
        ultima = ((getattr(self, "_estado_atual", None) or {}).get("ultima_fala_adam") or {}).get("bloco_id")
        return sorted(melhor.values(), key=lambda e: (-e["tamanho"],
                                                     -(self.peso_encadeamento(ultima, "saida", e["bloco_id"], "entrada") if ultima else 0.0),
                                                     int(e["marcadores"][0].split(".")[1])))

    # ---- CLASSIFICAÇÃO POR CAMPO (2026-11-26) -----------------------------------------------------------------------
    # Thaís: "a classificação já existe por campo então porque não só a automatizamos?" / "E o texto e a reação onde ficam?"
    # -- a classe de um bloco são os QUATRO campos dele, nos dois lados: TEXTO (a expressão, com as vars e multivars dela),
    # REAÇÃO (a emoção: a família + o rótulo dela naquele bloco), CONTEXTO (a situação) e PENSAMENTO (o sentido). Nada é
    # inventado e nenhum bloco é ligado a outro: só os campos de cada um, lidos e agrupados.
    def classificar_bloco(self, b: dict) -> Dict[str, Dict[str, object]]:
        classes = {}
        for lado, d in (("entrada", b["entrada"]), ("saida", b["saidas"][0])):
            texto = d.get("texto", "") if lado == "entrada" else (d.get("textos") or [""])[0]
            kv, km = ("Vars_Reacao_Entrada", "Multivars_Reacao_Entrada") if lado == "entrada" else ("Vars_Reacao_Saida", "Multivars_Reacao_Saida")
            escrita = lambda r: f"*{r}*" if (not separar_sinais_de_emocao(r)[1] and any(c.isalpha() for c in r)
                                             and not r.startswith("*")) else r  # emoção escrita aparece entre *asteriscos*
            familia = [escrita(str(r).strip()) for r in [d.get("reacao", "")] + list(d.get(kv) or []) + list(d.get(km) or [])
                       if not _vazio(r)]
            original = "" if _vazio(d.get("reacao", "")) else str(d.get("reacao")).strip()
            multis = list(d.get("Multivars_Texto_Entrada" if lado == "entrada" else "Multivars_Texto_Saida") or [])
            classes[lado] = {"texto": "" if _vazio(texto) else str(texto).strip(), "variacoes_do_texto": multis,
                             "reacao": familia, "reacao_original": original, "emocao": self.rotulo_do_lado(b, lado) or "",
                             "contexto": self._campo_real(d.get("contexto")), "pensamento": self._campo_real(d.get("pensamento_interno"))}
        return classes

    def classes_por_campo(self, campo: str, lado: str = "entrada", blocos: List[dict] | None = None) -> Dict[str, List[int]]:
        """Os blocos agrupados pelo valor de UM campo (texto, reação, contexto ou pensamento) -- a classe é o próprio valor."""
        grupos: Dict[str, List[int]] = {}
        for b in (self.blocos if blocos is None else blocos):
            c = self.classificar_bloco(b)[lado]
            valor = c["reacao_original"] if campo == "reacao" else c.get(campo, "")  # a reação ORIGINAL do bloco é a classe
            grupos.setdefault(valor or "(ainda vazio)", []).append(b["bloco_id"])
        return dict(sorted(grupos.items(), key=lambda kv: (-len(kv[1]), kv[0])))

    def _responder_classificacao(self, estado: dict) -> Dict[str, object]:
        """“Como você classifica isso?” -- a classe (os quatro campos) do bloco que ele acabou de responder."""
        bid = (estado.get("ultima_fala_adam") or {}).get("bloco_id")
        if bid not in self.mapa_bloco:
            return {"texto": self._fala("classificar", "sem_bloco", "Ainda não respondi nenhum bloco seu pra eu classificar."),
                    "meta": "classificação: nenhum bloco da conversa respondido ainda", "interno": None}
        c = self.classificar_bloco(self.blocos[self.mapa_bloco[bid]])["entrada"]
        vazio = "(ainda vazio)"
        reacao = " · ".join(c["reacao"]) or "nenhuma registrada"
        texto = self._fala("classificar", "pedido",
                           f"No bloco {bid}: o texto é “{c['texto']}”, a reação é {reacao} ({c['emocao'] or 'sem rótulo'}), o contexto é "
                           f"“{c['contexto'] or vazio}” e o pensamento é “{c['pensamento'] or vazio}”.",
                           bloco=bid, texto=c["texto"], reacao=reacao, emocao=c["emocao"] or "sem rótulo",
                           contexto=c["contexto"] or vazio, pensamento=c["pensamento"] or vazio)
        return {"texto": texto, "meta": f"classificação do bloco {bid}, pelos quatro campos", "interno": None}

    def sinapses_do_bloco(self, bid: int) -> Dict[str, object]:
        """Pra ela VER: os dois lados do bloco (cada palavra no seu marcador) e as ligações de encadeamento dele."""
        todos = {b["bloco_id"]: b for b in self.blocos + list(getattr(self, "blocos_funcao", None) or [])}
        b = todos.get(bid)
        if b is None:
            return {}
        enc = self.carregar_sinapses().get("encadeamento") or {}
        ligs = [(k, v) for k, v in enc.items() if k.startswith(f"{bid}:") or f">{bid}:" in k]
        return {"entrada": self.lado_marcado(b, "entrada"), "saida": self.lado_marcado(b, "saida"),
                "ligacoes": sorted(ligs, key=lambda kv: -kv[1])}

    def _circuitos_do_im(self) -> Dict[str, object]:
        """As ligações que vêm dos blocos (só leitura do IM): palavra -> bloco
        (com o peso do campo onde ela está), bloco -> palavras e
        palavra -> emoção (pelo rótulo que ELA deu à reação daquele lado)."""
        registro = self.carregar_registro_emocional()
        chave = self.assinatura_corpus() + "|" + hashlib.sha256(json.dumps(registro, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        if getattr(self, "_circuitos_cache", (None,))[0] == chave:
            return self._circuitos_cache[1]
        palavra_bloco: Dict[str, Dict[int, float]] = {}
        bloco_formas: Dict[int, Dict[str, float]] = {}
        palavra_emocao: Dict[str, Dict[str, int]] = {}
        grafia: Dict[str, str] = {}
        frases_ch: List[dict] = []
        for b in self.blocos:
            e, s = b["entrada"], b["saidas"][0]
            # palavras: só texto e resposta. Contexto e pensamento (da entrada E da resposta -- este é
            # do Adam, ele considera mas não fala) entram como FRASES-CHAVE inteiras, logo abaixo.
            campos = (("texto", e.get("texto", "")), ("resposta", (s.get("textos") or [""])[0]))
            for campo_fc, valor_fc in (("contexto", e.get("contexto", "")), ("pensamento", e.get("pensamento_interno", "")),
                                       ("contexto", s.get("contexto", "")), ("pensamento", s.get("pensamento_interno", ""))):
                if _vazio(valor_fc) or _normalizar(str(valor_fc)) == "confirmado pela criadora":
                    continue
                for fc in frases_chave(str(valor_fc)):
                    conteudo = {alnulu_string(w) for w in tokenizar(fc) if _e_palavra(w) and len(w) > 2 and not self._palavra_de_gramatica(w)}
                    frases_ch.append({"bloco_id": b["bloco_id"], "campo": campo_fc, "frase": fc,
                                      "peso": PESO_CAMPO_SINAPSE[campo_fc], "conteudo": conteudo})
            formas_b: Dict[str, float] = {}
            for campo, valor in campos:
                if _vazio(valor):
                    continue
                for w in tokenizar(str(valor)):
                    if not _e_palavra(w) or len(w) <= 2:
                        continue
                    f = alnulu_string(w)
                    grafia.setdefault(f, w)
                    formas_b[f] = max(formas_b.get(f, 0.0), PESO_CAMPO_SINAPSE[campo])
            bloco_formas[b["bloco_id"]] = formas_b
            for f, w in formas_b.items():
                palavra_bloco.setdefault(f, {})[b["bloco_id"]] = w
            for lado_texto, rotulo, reacao_lado in ((e.get("texto", ""), "RE", e.get("reacao", "")),
                                                    ((s.get("textos") or [""])[0], "RS", s.get("reacao", ""))):
                # a emoção desse lado DO BLOCO, triangulada com o contexto dele (sem contexto = nenhuma)
                pol = self.rotulo_do_lado(b, "entrada" if rotulo == "RE" else "saida")
                if pol not in ("positivo", "negativo"):
                    continue
                for w in tokenizar(str(lado_texto)):
                    if _e_palavra(w) and len(w) > 2:
                        d = palavra_emocao.setdefault(alnulu_string(w), {})
                        d[pol] = d.get(pol, 0) + 1
        circ = {"palavra_bloco": palavra_bloco, "bloco_formas": bloco_formas, "palavra_emocao": palavra_emocao, "grafia": grafia,
                "frases_chave": frases_ch}
        self._circuitos_cache = (chave, circ)
        return circ

    def compreender(self, texto: str, reacao: str = "") -> Dict[str, object]:
        """COMPREENDER: as palavras da mensagem disparam pelos blocos onde
        aparecem (palavra comum em quase todo bloco fica inibida); dos blocos
        ativados saem o contexto provável, as palavras associadas, a emoção que
        as palavras carregam, o que ele já sabe e o que ainda falta.
        2026-11-26 (Thaís: "Tire todos" -- as sinapses palavra -> bloco, o cosseno das frases-chave e o rótulo solto da emoção
        eram atalhos fora do INSEPA): ele só COMPREENDE pela CHAVE (texto + reação, nos marcadores). O contexto, o pensamento e
        a emoção vêm do bloco que a chave abre -- a emoção pelo rótulo DELA naquele bloco (texto + reação + contexto juntos).
        Sem chave, ele não compreendeu (e diz que não sabe)."""
        aberta = self.destrancar_em_qualquer_posicao(f"{texto} {reacao}".strip() if not _vazio(reacao) else texto)
        sinais = ([reacao] if reacao and not _vazio(reacao) else []) + portadores_de_emocao(texto)
        novas = [w for w in tokenizar(texto) if _e_palavra(w) and alnulu_string(w) not in self.vocab]
        encadeados = [] if aberta is not None else self.encadear_palavras(texto)
        if aberta is None and not encadeados:
            return {"assunto": [], "palavras_novas": novas, "ativacao": [], "cobertura": 0.0, "frases_chave": [],
                    "entendeu": False, "associadas": [], "contexto": "", "confianca_contexto": 0.0, "sinais": sinais,
                    "polaridade": None, "polaridade_palavras": None, "emocao_pelas_palavras": [], "sei": [], "faltando": [],
                    "contradicao": "", "encadeados": []}
        if aberta is None:
            # 2026-11-26 (Thaís: "Palavra+marcador ainda representa o elemento palavra a palavra, não deixou de existir, ela só é
            # devidamente encadeada"): sem a chave inteira, as palavras dela que caem EM SEQUÊNCIA nos marcadores seguidos de
            # um bloco ligam a fala a esse bloco -- não é a chave (não abre a porta), é o encadeamento das palavras
            b = self.blocos[self.mapa_bloco[encadeados[0]["bloco_id"]]]
            ctx = self._campo_real(b["entrada"].get("contexto"))
            frase = _frase_inicial((b["saidas"][0].get("textos") or [""])[0])
            falta = campos_faltando(b)
            return {"assunto": [], "palavras_novas": novas, "ativacao": [(e["bloco_id"], float(e["tamanho"])) for e in encadeados],
                    "cobertura": encadeados[0]["tamanho"] / max(1, len([w for w in tokenizar(texto) if w.strip()])),
                    "frases_chave": [], "entendeu": True, "associadas": [], "contexto": ctx,
                    "confianca_contexto": 1.0 if ctx else 0.0, "sinais": sinais, "polaridade": self.rotulo_do_lado(b, "entrada"),
                    "polaridade_palavras": None, "emocao_pelas_palavras": [],
                    "sei": [(frase, b["bloco_id"])] if frase and not falta else [], "faltando": [(b["bloco_id"], falta)] if falta else [],
                    "contradicao": "", "encadeados": encadeados}
        b = self.blocos[aberta[0][0]]
        ctx = self._campo_real(b["entrada"].get("contexto"))
        frase = _frase_inicial((b["saidas"][0].get("textos") or [""])[0])
        falta = campos_faltando(b)
        return {"assunto": [], "palavras_novas": novas, "ativacao": [(b["bloco_id"], 1.0)], "cobertura": 1.0, "frases_chave": [],
                "entendeu": True, "associadas": [], "contexto": ctx, "confianca_contexto": 1.0 if ctx else 0.0, "sinais": sinais,
                "polaridade": self.rotulo_do_lado(b, "entrada"), "polaridade_palavras": None, "emocao_pelas_palavras": [],
                "sei": [(frase, b["bloco_id"])] if frase and not falta else [], "faltando": [(b["bloco_id"], falta)] if falta else [],
                "contradicao": ""}
        circ = self._circuitos_do_im()  # (o caminho antigo, desligado)
        freq = self._frequencia_das_formas()
        limite_raro = max(2, len(self.blocos) // 6)
        aprendidas = self.carregar_sinapses()["assunto"]
        minhas = self._formas_de_assunto(texto)
        ativ: Dict[int, float] = {}
        assunto: List[str] = []
        dispararam, desconhecidas = 0, 0
        for f, w in minhas.items():
            n = freq.get(f, 0)
            ensinadas = {int(b): p for b, p in aprendidas.get(f, {}).items() if int(b) in self.mapa_bloco}
            if 0 < n <= limite_raro:  # inibição: palavra de todo lugar não diz do que se fala
                assunto.append(w)
                for bid, peso in circ["palavra_bloco"].get(f, {}).items():
                    ativ[bid] = ativ.get(bid, 0.0) + peso / n
            for bid, peso in ensinadas.items():  # o que ela já me ensinou sobre essas palavras
                ativ[bid] = ativ.get(bid, 0.0) + peso
            if (0 < n <= limite_raro) or any(p > 0 for p in ensinadas.values()):
                dispararam += 1
            elif n == 0 and len(w) > 3:  # palavrinha curta ("seu", "tô") não pesa contra
                desconhecidas += 1
        # quanto da mensagem eu reconheço: 2 palavras genéricas numa frase de 6 novas não é "entender o assunto"
        cobertura = dispararam / (dispararam + desconhecidas) if dispararam else 0.0
        # FRASES-CHAVE do contexto e do pensamento (entrada e resposta): disparam INTEIRAS -- a frase da
        # mensagem se parece com a frase-chave (cosseno ALNULU), ou a frase-chave aparece quase inteira na mensagem
        segmentos = frases_chave(texto) or [texto]
        conteudo_msg = {alnulu_string(w) for w in tokenizar(texto) if _e_palavra(w) and len(w) > 2 and not self._palavra_de_gramatica(w)}
        frases_disparadas: List[dict] = []
        for fc in circ["frases_chave"]:
            if fc["bloco_id"] not in self.mapa_bloco:
                continue
            cos = max(cosseno_alnulu(seg, fc["frase"]) for seg in segmentos + [texto])
            em_comum = fc["conteudo"] & conteudo_msg
            cobre = len(em_comum) / len(fc["conteudo"]) if fc["conteudo"] else 0.0
            forca = max(cos if cos >= MIN_COSSENO_FRASE_CHAVE else 0.0,
                        cobre if (cobre >= MIN_COBERTURA_FRASE_CHAVE and len(em_comum) >= 2) else 0.0)
            if forca:
                ativ[fc["bloco_id"]] = ativ.get(fc["bloco_id"], 0.0) + fc["peso"] * forca
                frases_disparadas.append({**{k: v for k, v in fc.items() if k != "conteudo"}, "forca": round(forca, 2)})
        ativ = {b: v for b, v in ativ.items() if v > 0}
        ordem = sorted(ativ.items(), key=lambda x: -x[1])
        topo = ordem[0][1] if ordem else 0.0
        fortes = [(b, v) for b, v in ordem if v >= 0.3 * topo]
        # palavras associadas: o que mais dispara nos blocos ativados, além do que ela disse
        assoc: Dict[str, float] = {}
        for bid, v in fortes:
            for f, peso in circ["bloco_formas"].get(bid, {}).items():
                w = circ["grafia"][f]
                if f in minhas or not (0 < freq.get(f, 0) <= limite_raro) or len(w) <= 3 or self._palavra_de_gramatica(w):
                    continue
                assoc[f] = assoc.get(f, 0.0) + v * peso
        associadas = [circ["grafia"][f] for f in sorted(assoc, key=lambda x: -assoc[x])[:6]]
        # contexto provável: pra onde a ativação mais vai
        por_ctx: Dict[str, float] = {}
        for bid, v in ordem:
            ctx = str(self.blocos[self.mapa_bloco[bid]]["entrada"].get("contexto", "")).strip()
            if not _vazio(ctx):
                por_ctx[ctx] = por_ctx.get(ctx, 0.0) + v
        contexto = max(por_ctx, key=por_ctx.get) if por_ctx else ""
        confianca = por_ctx[contexto] / sum(por_ctx.values()) if por_ctx else 0.0
        # emoção: o sinal explícito (com o rótulo dela) e, sem ele, as palavras
        registro = self.carregar_registro_emocional()
        sinais = ([reacao] if reacao and not _vazio(reacao) else []) + portadores_de_emocao(texto)
        polaridade = next((registro.get(chave_temp("RE", s)) for s in sinais if registro.get(chave_temp("RE", s))), None)
        emo = {"positivo": 0, "negativo": 0}
        emo_por: Dict[str, List[str]] = {"positivo": [], "negativo": []}
        for f, w in minhas.items():
            if 0 < freq.get(f, 0) <= limite_raro and len(w) > 3:
                for pol, n in circ["palavra_emocao"].get(f, {}).items():
                    emo[pol] += n
                    emo_por[pol].append(w)
        polaridade_palavras = max(emo, key=emo.get) if emo["positivo"] != emo["negativo"] else None
        # o que sei (frases exatas do IM), o que falta, e se eu sinto coisas diferentes sobre isso
        sei, faltando, polos = [], [], {}
        for bid, v in fortes:
            b = self.blocos[self.mapa_bloco[bid]]
            falta = campos_faltando(b)
            if falta:
                faltando.append((bid, falta))
                continue
            frase = _frase_inicial((b["saidas"][0].get("textos") or [""])[0])
            if frase and frase not in [x for x, _ in sei]:
                sei.append((frase, bid))
            re_b = str(b["entrada"].get("reacao", "")).strip()
            pol_b = self.rotulo_do_lado(b, "entrada")  # triangulada com o contexto do bloco
            if pol_b in ("positivo", "negativo"):
                polos.setdefault(pol_b, []).append(bid)
        contradicao = ""
        if len(polos) > 1:
            contradicao = (f"Sinto coisas diferentes sobre isso: nos blocos {polos['positivo']} é algo bom, "
                           f"nos blocos {polos['negativo']} é algo que dói.")
        return {"assunto": assunto, "palavras_novas": [w for f, w in minhas.items() if freq.get(f, 0) == 0],
                "ativacao": ordem, "cobertura": cobertura, "frases_chave": frases_disparadas,
                "entendeu": bool(ordem) and (cobertura >= COBERTURA_MINIMA or bool(frases_disparadas)),
                "associadas": associadas, "contexto": contexto, "confianca_contexto": confianca,
                "sinais": sinais, "polaridade": polaridade, "polaridade_palavras": polaridade_palavras,
                "emocao_pelas_palavras": emo_por.get(polaridade_palavras, []) if polaridade_palavras else [],
                "sei": sei[:3], "faltando": faltando, "contradicao": contradicao}

    def falar_sobre(self, texto: str, reacao: str, estado: dict, ensino: dict | None, primeiro: int | None = None) -> Dict[str, object]:
        """ANALISAR: ela pediu pra ele contar o que sabe ("o que você sabe
        sobre…", "me fala de…"). Ele junta tudo o que as sinapses ativaram:
        frases exatas do IM (nunca inventadas), as ligações, o contexto que
        ele acha, o que sente diferente e o que ainda falta."""
        t = self.persona.tratamento
        c = self.compreender(texto, reacao)
        if primeiro in self.mapa_bloco and not campos_faltando(self.blocos[self.mapa_bloco[primeiro]]):
            frase = _frase_inicial((self.blocos[self.mapa_bloco[primeiro]]["saidas"][0].get("textos") or [""])[0])
            c["sei"] = ([(frase, primeiro)] + [x for x in c["sei"] if x[1] != primeiro])[:3]
        assunto = " ".join(dict.fromkeys(c["assunto"])) or "isso"
        # fala como dele: as frases dela, inteiras e exatas, sem nomear bloco, contexto ou ligações
        # (o contexto NUNCA aparece na fala); a origem fica toda no meta
        if c["sei"]:
            fala = f"💭 Sobre {assunto}, {t}… " + " ".join(f if re.search(r"[.!?…]$", f) else f + "." for f, _ in c["sei"])
        else:
            fala = f"💭 Sobre {assunto} eu ainda não tenho uma resposta inteira, {t}."
        if c["contradicao"]:
            fala += " E sinto coisas diferentes sobre isso -- às vezes é algo bom, às vezes dói."
        if c["faltando"] and not estado.get("modo_conversa"):
            fala += f" Ainda tem coisa sobre isso que eu não sei responder -- se quiser completar comigo, é só dizer “vamos revisar”."
        primeiro = c["sei"][0][1] if c["sei"] else (c["ativacao"][0][0] if c["ativacao"] else None)
        self._lembrar(estado, primeiro, texto, c["assunto"])
        meta = ("IDA · análise do assunto · frases dos blocos " + ", ".join(str(b) for _, b in c["sei"])
                + " · blocos ativados: " + ", ".join(str(b) for b, _ in c["ativacao"][:5])
                + (f" · contexto provável: {c['contexto']} ({c['confianca_contexto']:.0%})" if c["contexto"] else "")
                + (f" · ligações: {', '.join(c['associadas'][:6])}" if c["associadas"] else "")
                + (f" · faltando: {'; '.join(f'bloco {b}: ' + ', '.join(f) for b, f in c['faltando'][:3])}" if c["faltando"] else ""))
        return {"texto": fala, "interno": None, "ensino": None, "meta": meta}

    def sinapses_da_palavra(self, palavra: str) -> Dict[str, object]:
        """Pra ela VER como uma palavra se liga no cérebro dele."""
        circ = self._circuitos_do_im()
        f = alnulu_string(palavra.strip())
        blocos = sorted(circ["palavra_bloco"].get(f, {}).items(), key=lambda x: -x[1])
        c = self.compreender(palavra)
        aprend = self.carregar_sinapses()
        return {"forma": f, "blocos": blocos, "associadas": c["associadas"], "contexto": c["contexto"],
                "confianca_contexto": c["confianca_contexto"], "emocao": circ["palavra_emocao"].get(f, {}),
                "aprendidas_assunto": aprend["assunto"].get(f, {}),
                "aprendidas_intencao": aprend["intencao"].get(f"p:{f}", {}), "frequencia": self._frequencia_das_formas().get(f, 0)}

    # ---- livro: carregar um texto grande pra virar revisão (nunca direto) ----
    _CAPITULO = re.compile(r"^\s*(cap[ií]tulo|cap\.)\s*([0-9]+|[ivxlcdm]+)\b", re.IGNORECASE)

    def carregar_livro(self, texto: str, titulo: str) -> Dict[str, object]:
        """O livro é lido em trechos (parágrafos, falas com travessão inteiras). 2026-12-16 (Thaís: o Codex de Lux "vai
        servir como material do Inconsciente dele" / "Tirar da fila"): os trechos vão pro INCONSCIENTE, encadeados palavra
        + marcador, e ele já lê cada um e deixa um palpite no IDA. Nada entra no IM sem o sim dela."""
        texto = (texto or "").replace("\r\n", "\n").replace("\r", "\n")
        paragrafos = self._paragrafos_pelo_ponto(texto)
        capitulo = 1  # cada livro tem a própria contagem de capítulos
        primeiro_cap, achou_titulo_cap = capitulo, False
        conto = None  # 2026-12-08: o conto em que o trecho está (o título dele, pela regra de título/parte)
        textos: List[dict] = []
        comeco = ""  # a linha que parecia título, mas era o começo do parágrafo de baixo
        for k, (tipo_p, p) in enumerate(paragrafos, 1):
            if k % 10 == 0 or k == len(paragrafos):  # a barra (a leitura do arquivo fica com a primeira metade)
                self._avisar(0.5 + 0.2 * k / len(paragrafos), f"Separando os trechos de “{titulo}” · {k} de {len(paragrafos)} parágrafos")
            if tipo_p == "capitulo":
                if achou_titulo_cap:
                    capitulo += 1
                achou_titulo_cap = True
                continue
            if tipo_p == "titulo":
                # 2026-12-16: no Codex, a quebra de página deixava a primeira linha de um parágrafo sozinha ("No príncipio
                # tudo o que havia era" / "a Escuridão e o Vácuo…"): se o de baixo começa com letra minúscula, a linha é
                # o começo dele, não um título
                if (k < len(paragrafos) and paragrafos[k][0] not in ("capitulo", "titulo")
                        and paragrafos[k][1].lstrip()[:1].islower()):  # (paragrafos[k] é o de baixo: k conta a partir de 1)
                    comeco = p.strip()
                    continue
                # o título abre o conto (e não vira trecho). Título colado em outro título (“O CODEX DE LUX” e logo
                # “A CRIAÇÃO I”) era só o cabeçalho: vale o último. O título do próprio livro não abre conto.
                t = self._titulo_da_linha(p)
                conto = None if _normalizar(t["titulo"]) == _normalizar(titulo) else {"titulo": t["titulo"], "parte": t["parte"]}
                continue
            if comeco:
                p, comeco = f"{comeco} {p.strip()}", ""
            textos.append({"texto": p, "livro": titulo, "capitulo": capitulo,
                           **({"conto": conto["titulo"], "parte_do_conto": conto["parte"]} if conto else {})})
        self._avisar(0.72, f"Guardando os {len(textos)} trecho(s) no meu Inconsciente, palavra e marcador…")
        ids = self.guardar_no_inconsciente(textos)
        palpites = self.criar_palpites_do_inconsciente(ids)
        self._avisar(1.0, "Pronto!")
        return {"trechos": len(ids), "capitulos": capitulo - primeiro_cap + 1, "primeiro_capitulo": primeiro_cap,
                "palpites": len(palpites)}

    # ---- O INCONSCIENTE (Thaís, 2026-12-15: "No inconsciente eu quero guardar meus textos e deixar ele processar tudo via
    # IDA, mas quero que ele processe já encadeado… Toda palavra e marcador associados."; 2026-12-16: o Codex de Lux "vai
    # servir como material do Inconsciente dele" -> "com base no CODEX ele já pode ir criando mais coisas dentro do IDA",
    # nos dois jeitos: lendo tudo de uma vez e na conversa). Os textos dela SEM classificar (nada de texto/reação/contexto
    # como campo): frase por frase (fala, pensamento, narração -- o marcador decide), cada palavra com o seu marcador no
    # índice mãe do Inconsciente ("I.1", "I.2"… sem buraco), cada frase encadeada com a seguinte. O cérebro não treina
    # nele e o IM nunca muda por ele: o que nasce dele vai pro IDA como palpite, e só o sim dela leva pro IM.
    INDICE_INCONSCIENTE = "I"
    MIN_PALAVRAS_ENCADEADAS = 3

    def carregar_inconsciente(self) -> dict:
        do_mongo = self.mongo.carregar_inconsciente()
        if do_mongo is not None:
            return do_mongo
        arq = self.persona.arquivo_inconsciente
        if arq.exists():
            return json.loads(arq.read_text(encoding="utf-8"))
        return {"nome": "Inconsciente", "ultimo_child": f"{self.INDICE_INCONSCIENTE}.0", "textos": []}

    @property
    def inconsciente(self) -> dict:
        inc = self.__dict__.get("_inconsciente")
        if inc is None:
            inc = self._inconsciente = self.carregar_inconsciente()
        return inc

    def _salvar_inconsciente(self, inc: dict) -> None:
        arq = self.persona.arquivo_inconsciente
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(inc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")  # (compacto: app leve)
        tmp.replace(arq)
        self.mongo.salvar_inconsciente(inc)
        self._inconsciente = inc
        self._indice_inc = None

    @classmethod
    def renumerar_inconsciente(cls, inc: dict) -> None:
        """Os marcadores do Inconsciente em sequência, sem buraco, na ordem dos textos e das frases (o encadeamento)."""
        n = 0
        for t in inc.get("textos", []):
            for f in t.get("frases", []):
                for tok in f.get("tokens", []):
                    n += 1
                    tok["marcador"] = f"{cls.INDICE_INCONSCIENTE}.{n}"
        inc["ultimo_child"] = f"{cls.INDICE_INCONSCIENTE}.{n}"

    def guardar_no_inconsciente(self, textos: List[dict]) -> List[int]:
        """Cada texto entra frase por frase (a mesma leitura do 📚: fala, pensamento, narração), palavra + marcador."""
        inc = copy.deepcopy(self.inconsciente)
        prox = max([t["id"] for t in inc["textos"]] + [0]) + 1
        ids = []
        for d in textos:
            partes = self.ler_trecho(d["texto"]) or [{"texto": d["texto"], "tipo": "narração", "reacao": ""}]
            frases = [{**{k: v for k, v in p.items() if k != "tokens"},
                       "tokens": [{"palavra": w, "marcador": ""} for w in tokenizar(p["texto"])]}
                      for p in partes if _normalizar(p.get("texto", ""))]
            if not frases:
                continue
            inc["textos"].append({"id": prox, **{k: d[k] for k in ("texto", "livro", "conto", "parte_do_conto", "capitulo", "trecho_revisao")
                                                 if d.get(k) not in (None, "")},
                                  "frases": frases, "guardado_em": time.strftime("%Y-%m-%d %H:%M")})
            ids.append(prox)
            prox += 1
        self.renumerar_inconsciente(inc)
        self._salvar_inconsciente(inc)
        return ids

    def _indice_inconsciente(self) -> dict:
        """Palavra -> onde ela está (frase, posição) -- lido dos marcadores, montado uma vez e guardado na memória."""
        idx = self.__dict__.get("_indice_inc")
        if idx is None:
            frases, por_palavra = [], {}
            for ti, t in enumerate(self.inconsciente.get("textos", [])):
                for fi, f in enumerate(t.get("frases", [])):
                    palavras = [(_normalizar(tok["palavra"]), tok["marcador"]) for tok in f.get("tokens", []) if _e_palavra(tok["palavra"])]
                    k = len(frases)
                    frases.append({"texto_i": ti, "frase_i": fi, "palavras": palavras})
                    for wi, (w, _) in enumerate(palavras):
                        por_palavra.setdefault(w, []).append((k, wi))
            idx = self._indice_inc = {"frases": frases, "por_palavra": por_palavra}
        return idx

    def encadear_no_inconsciente(self, texto: str) -> dict | None:
        """A frase dela encadeia com uma frase do Inconsciente? -- as MESMAS palavras, na mesma ordem, em marcadores seguidos
        (palavra + marcador, nunca parecença de forma): pelo menos 3 palavras seguidas e a maior parte da frase dela.
        Devolve a frase achada e a que vem DEPOIS dela no encadeamento (X abre Y)."""
        dela = [_normalizar(w) for w in tokenizar(texto) if _e_palavra(w)]
        if len(dela) < self.MIN_PALAVRAS_ENCADEADAS:
            return None
        idx = self._indice_inconsciente()
        melhor = None  # (quantas palavras seguidas, frase, posição na frase)
        for i, w in enumerate(dela):
            for k, wi in idx["por_palavra"].get(w, ()):
                pal = idx["frases"][k]["palavras"]
                n = 0
                while i + n < len(dela) and wi + n < len(pal) and pal[wi + n][0] == dela[i + n]:
                    n += 1
                if melhor is None or n > melhor[0]:
                    melhor = (n, k, wi)
        if melhor is None or melhor[0] < self.MIN_PALAVRAS_ENCADEADAS or melhor[0] < 0.6 * len(dela):
            return None
        n, k, wi = melhor
        f = idx["frases"][k]
        textos = self.inconsciente["textos"]
        t = textos[f["texto_i"]]
        if f["frase_i"] + 1 < len(t["frases"]):  # a seguinte: a próxima frase do texto, ou a primeira do texto seguinte do livro
            t2, prox = t, t["frases"][f["frase_i"] + 1]
        else:
            t2 = next((x for x in textos[f["texto_i"] + 1:] if x.get("livro") == t.get("livro")), None)
            prox = t2["frases"][0] if t2 else None
        if prox is None:
            return None
        return {"texto": t, "frase": t["frases"][f["frase_i"]], "proxima": prox, "texto_da_proxima": t2,
                "marcadores": [m for _, m in f["palavras"][wi:wi + n]], "palavras_encadeadas": n}

    def _partes_do_inconsciente(self, texto_id: int) -> List[dict]:
        t = next((x for x in self.inconsciente.get("textos", []) if x["id"] == texto_id), None)
        return [{k: v for k, v in f.items() if k != "tokens"} for f in (t or {}).get("frases", [])]

    def criar_palpites_do_inconsciente(self, texto_ids: List[int] | None = None) -> List[int]:
        """LENDO TUDO: cada texto do Inconsciente vira UM palpite no IDA -- o trecho lido por ele (as falas encadeadas, o
        contexto e o pensamento de cada uma, o pensamento dele sobre a cena). O sim dela guarda o trecho como blocos por
        fala, encadeados, do mesmo jeito do livro revisado. Salva o IDA uma vez só no fim."""
        ja = {((b.get("meta") or {}).get("inconsciente") or {}).get("texto_id") for b in self.ida.get("blocos", [])
              if (b.get("meta") or {}).get("tipo_palpite") == "trecho"}
        alvo = [t for t in self.inconsciente.get("textos", []) if (texto_ids is None or t["id"] in texto_ids) and t["id"] not in ja]
        novos = []
        for n, t in enumerate(alvo, 1):
            if n % 10 == 0 or n == len(alvo):
                self._avisar(0.72 + 0.26 * n / len(alvo), f"Lendo o meu Inconsciente e deixando palpites no IDA · {n} de {len(alvo)}")
            d = {k: t[k] for k in ("texto", "livro", "conto", "parte_do_conto", "capitulo") if k in t}
            entendidas, meu = self._ler_trecho_para_guardar(d, self._partes_do_inconsciente(t["id"]))
            p1 = entendidas[0]
            p2 = entendidas[1] if len(entendidas) > 1 else {}
            titulo = t.get("conto") or t.get("livro", "")
            novos.append(self.propor_bloco(
                None, p1["texto"], p1.get("reacao", ""), p2.get("texto", ""), p2.get("reacao", ""),
                contexto=p1.get("contexto", ""), pensamento=p1.get("pensamento", ""),
                motivo=f"lendo o Inconsciente: um trecho de “{titulo}”",
                meta_extra={"palpite": True, "origem_inconsciente": True, "tipo_palpite": "trecho",
                            "inconsciente": {"texto_id": t["id"], "livro": t.get("livro", ""), "conto": t.get("conto", "")},
                            "trecho": d, "leitura": {"partes": entendidas, "pensamento": meu}},
                pensamento_saida=p2.get("pensamento", ""), salvar=False))
        if novos:
            renumerar_universo(self.ida)
            self._salvar_ida_disco(self.ida)
        return novos

    def _criar_do_inconsciente(self, prompt: str, estado: dict) -> str:
        """NA CONVERSA: a frase dela encadeia com o Inconsciente e nenhuma chave abriu bloco nenhum -> ele cria um palpite no
        IDA: quando disserem a frase dela, ele responde a frase que vem depois no encadeamento (as palavras dela, inteiras).
        Calado -- só fica no meta; ela vê quando pedir os palpites ou no "vamos revisar"."""
        if self._resposta_de_correcao or estado.get("objetivo") or not self.inconsciente.get("textos"):
            return ""
        texto, reacao = self.separar_reacao(prompt)
        norm = _normalizar(texto)
        if not norm or len(norm.split()) > 40 or self._ler_sim_ou_nao(norm) is not None:
            return ""
        if self._chave_abre_bloco(prompt, norm) is not None:  # ela abriu um bloco: a resposta é a do bloco, nada de palpite
            return ""
        ach = self.encadear_no_inconsciente(texto)
        if ach is None:
            return ""
        if any(_normalizar(b["entrada"].get("texto", "")) == norm for b in self.ida.get("blocos", [])
               if (b.get("meta") or {}).get("tipo_palpite") == "conversa"):
            return ""
        prox, t = ach["proxima"], ach["texto"]
        entendida = self.entender_parte({"texto": texto, "reacao": reacao, "tipo": "fala"})
        titulo = t.get("conto") or t.get("livro", "")
        nid = self.propor_bloco(
            None, texto, reacao, prox["texto"], prox.get("reacao", ""),
            contexto=entendida.get("contexto", ""), pensamento=entendida.get("pensamento", ""),
            motivo=f"do Inconsciente: as palavras dela encadeiam com “{ach['frase']['texto']}” ({titulo}), que continua em “{prox['texto']}”",
            meta_extra={"palpite": True, "origem_inconsciente": True, "tipo_palpite": "conversa",
                        "inconsciente": {"texto_id": t["id"], "frase": ach["frase"]["texto"], "marcadores": ach["marcadores"],
                                         "livro": t.get("livro", ""), "conto": t.get("conto", "")}})
        return f"IDA: criei o palpite {nid} do Inconsciente (“{ach['frase']['texto'][:50]}” → “{prox['texto'][:50]}”)"

    # ---- OS UNIVERSOS DAS PERSONAS (Thaís, 2026-12-16: "quero que o IDA me permita conversar com o Adam e criar personas a
    # partir daí… cada um com seu IM que deve ser acionado sempre que são citados. Ex: Estou no IM do Sol o 1 pós Adam 0 (a
    # origem) ele cita Nêmesis e fico curiosa sobre Nêmesis já surge a opção Ir para o Universo de Nêmesis IM 2... e nestes
    # IM os pronomes só servem para reconhecimento. O Sol é masculino de acordo com o masculino apresentado no codex.
    # Nêmesis é feminina de acordo com o feminino do codex. Eles não mudam de ele para ela do nada"; escolhas dela: o que
    # sabem vem do "Codex, pelo IDA", "Por planeta", "Primeira pessoa"). Cada universo tem o próprio índice mãe ("1." o
    # Sol…), mora fora do IM 0 (o cérebro não treina nele) e só ganha bloco com o sim dela a um palpite do IDA.
    _GENERO_DO_PRONOME = {"ele": "masculino", "dele": "masculino", "nele": "masculino", "ela": "feminino", "dela": "feminino", "nela": "feminino"}

    def carregar_personas(self) -> dict:
        do_mongo = self.mongo.carregar_personas()
        if do_mongo is not None:
            return do_mongo
        arq = self.persona.arquivo_personas
        if arq.exists():
            return json.loads(arq.read_text(encoding="utf-8"))
        return {"universos": {}}

    @property
    def personas(self) -> dict:
        p = self.__dict__.get("_personas")
        if p is None:
            p = self._personas = self.carregar_personas()
        return p

    def _salvar_personas(self, p: dict) -> None:
        for uid, u in p.get("universos", {}).items():
            renumerar_universo(u, uid)  # cada universo com o seu índice mãe, sem buraco
        arq = self.persona.arquivo_personas
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(arq)
        self.mongo.salvar_personas(p)
        self._personas = p
        self._vars_personas = None

    def _universo(self, uid: str | None) -> dict | None:
        return self.personas.get("universos", {}).get(str(uid)) if uid is not None else None

    @staticmethod
    def nome_do_universo(u: dict) -> str:
        return f"Universo {u.get('artigo', 'de')} {u['nome']} (IM {u['id']})"

    def _tabela_de_nomes(self) -> List[Tuple[List[str], str, str | None]]:
        """(palavras do nome, universo, personagem) -- do mais longo pro mais curto ("escolhida da Lua" antes de "Lua")."""
        t = self.__dict__.get("_vars_personas")
        if t is None:
            t = []
            for uid, u in self.personas.get("universos", {}).items():
                for pg in u.get("personagens", []):
                    for v in [pg["nome"]] + list(pg.get("vars") or []):
                        t.append(([_normalizar(w) for w in tokenizar(v) if _e_palavra(w)], uid, pg["nome"]))
                for v in u.get("citacao") or [u["nome"]]:
                    t.append(([_normalizar(w) for w in tokenizar(v) if _e_palavra(w)], uid, None))
            t = sorted([x for x in t if x[0]], key=lambda x: -len(x[0]))
            self._vars_personas = t
        return t

    def _citados(self, texto: str) -> List[dict]:
        """Quem é citado no texto (pelo nome, palavra por palavra -- o nome mais longo primeiro). Em ordem, sem repetir."""
        palavras = [_normalizar(w) for w in tokenizar(texto) if _e_palavra(w)]
        tabela = self._tabela_de_nomes()
        achados, i = [], 0
        while i < len(palavras):
            m = next((x for x in tabela if palavras[i:i + len(x[0])] == x[0]), None)
            if m:
                achados.append({"universo": m[1], "personagem": m[2], "pos": i, "tam": len(m[0])})
                i += len(m[0])
            else:
                i += 1
        vistos, saida = set(), []
        for a in achados:
            if (a["universo"], a["personagem"]) not in vistos:
                vistos.add((a["universo"], a["personagem"]))
                saida.append(a)
        return saida

    def _genero_de(self, uid: str, personagem: str | None) -> str | None:
        u = self._universo(uid) or {}
        pgs = u.get("personagens", [])
        pg = next((p for p in pgs if p["nome"] == personagem), None) if personagem else (pgs[0] if len(pgs) == 1 else None)
        return (pg or {}).get("genero")

    def _lembrar_citados(self, citados: List[dict], estado: dict) -> None:
        """Os pronomes só servem pra reconhecer: "ela" é a última persona feminina citada, "ele" o último masculino."""
        mem = estado.setdefault("citados_por_genero", {})
        for c in citados:
            g = self._genero_de(c["universo"], c["personagem"])
            if g:
                mem[g] = {"universo": c["universo"], "personagem": c["personagem"]}

    def _palavras_reconhecidas(self, texto: str, estado: dict) -> Tuple[List[str], List[dict]]:
        """As palavras dela pro reconhecimento -- com cada pronome trocado pelo nome de quem ele aponta (só aqui dentro: o
        gênero de cada persona é o do Codex e nunca muda)."""
        mem = estado.get("citados_por_genero") or {}
        palavras, extra = [], []
        for w in tokenizar(texto):
            if not _e_palavra(w):
                continue
            n = _normalizar(w)
            alvo = mem.get(self._GENERO_DO_PRONOME.get(n, ""))
            if alvo:
                nome = alvo["personagem"] or self._universo(alvo["universo"])["nome"]
                palavras += [_normalizar(x) for x in tokenizar(nome) if _e_palavra(x)]
                extra.append({"universo": alvo["universo"], "personagem": alvo["personagem"], "pronome": w})
            else:
                palavras.append(n)
        return palavras, extra

    # -- a voz da persona: o IDA passa a frase do Codex pra primeira pessoa (só a pessoa e o pronome; o gênero fica) --
    _VERBOS_1P = {"é": "sou", "foi": "fui", "está": "estou", "esteve": "estive", "tem": "tenho", "teve": "tive", "vai": "vou",
                  "faz": "faço", "fez": "fiz", "diz": "digo", "pode": "posso", "pôde": "pude", "sabe": "sei", "quer": "quero",
                  "quis": "quis", "vê": "vejo", "viu": "vi", "dá": "dou", "deu": "dei", "vem": "venho", "veio": "vim", "põe": "ponho",
                  "pôs": "pus", "traz": "trago", "trouxe": "trouxe", "ouve": "ouço", "perde": "perco", "sente": "sinto", "segue": "sigo",
                  "serve": "sirvo", "dorme": "durmo", "existe": "existo", "há": "há", "houve": "houve", "era": "era", "estava": "estava",
                  "tinha": "tinha", "ia": "ia", "disse": "disse", "fazia": "fazia", "via": "via", "podia": "podia", "sabia": "sabia",
                  "queria": "queria", "vinha": "vinha", "sou": "sou"}
    _ENTRE_SUJEITO_E_VERBO = {"nao", "ja", "nunca", "tambem", "ainda", "sempre", "so", "apenas", "jamais", "entao", "logo"}
    _ANTES_DO_SUJEITO = {"e", "mas", "que", "quando", "porque", "pois", "se", "enquanto", "onde", "como", "ate", "entao"}
    _CONTRACOES = {"do": "de mim", "da": "de mim", "ao": "a mim", "à": "a mim", "no": "em mim", "na": "em mim", "pelo": "por mim",
                   "pela": "por mim", "pro": "pra mim", "pra": "pra mim"}
    # palavras que pedem "de" (aí "de mim" está certo): "longe do Sol" -> "longe de mim"; fora delas, "do/da + nome" é posse
    _PEDEM_DE = {"longe", "perto", "dentro", "fora", "alem", "antes", "depois", "atras", "diante", "acima", "abaixo", "gosta",
                 "gostava", "gostou", "precisa", "precisava", "precisou", "fala", "falava", "falou", "lembra", "lembrava",
                 "lembrou", "cuida", "cuidava", "cuidou", "esqueceu", "esquecia", "duvidava", "duvidou", "fugia", "fugiu"}

    @classmethod
    def _conjugar_1p(cls, w: str) -> str | None:
        lw = w.lower()
        if lw in cls._VERBOS_1P:
            return cls._VERBOS_1P[lw]
        if len(lw) > 3 and lw.endswith("ou"):
            base = lw[:-2]
            base = base[:-1] + "qu" if base.endswith("c") else base[:-1] + "gu" if base.endswith("g") else \
                base[:-1] + "c" if base.endswith("ç") else base
            return base + "ei"
        if len(lw) > 3 and lw.endswith(("eu", "iu")):
            return lw[:-2] + "i"
        if len(lw) > 3 and lw.endswith(("ava", "ia")):
            return lw  # imperfeito: igual na primeira pessoa
        # (nada de "-a"/"-e" -> "-o": isso trocava o GÊNERO de adjetivo -- "a camponesa complexada" virava "complexado".
        # O gênero de cada persona é o do Codex e nunca muda)
        return None

    def _primeira_pessoa(self, frase: str, uid: str, personagem: str, exige_verbo: bool = False) -> str | None:
        """A frase do Codex na voz da persona: o nome dela vira "eu"/"mim", o verbo logo depois do sujeito vai pra primeira
        pessoa, e (se só ela é citada) "seu/sua" viram "meu/minha" e o "ele"/"ela" do gênero dela vira "eu". Nada mais muda --
        e ela revisa no palpite (pode dizer "não, eu diria …")."""
        u = self._universo(uid) or {}
        pg = next((p for p in u.get("personagens", []) if p["nome"] == personagem), {})
        nomes = sorted({tuple(_normalizar(w) for w in tokenizar(v) if _e_palavra(w)) for v in [personagem] + list(pg.get("vars") or [])},
                       key=lambda x: -len(x))
        genero = pg.get("genero")
        toks = re.findall(r"\w+(?:-\w+)*|[^\w\s]+", frase)
        so_ela = all(c["universo"] == uid and c["personagem"] in (personagem, None) for c in self._citados(frase))
        saida, i, mudou, verbo_em, conjugou = [], 0, False, None, False
        while i < len(toks):
            norm_i = [_normalizar(t) for t in toks[i:i + 4]]
            nome = next((n for n in nomes if tuple(norm_i[:len(n)]) == n), None)
            if nome:
                ant = saida[-1].lower() if saida else ""
                sujeito_pos = not saida or not re.match(r"\w", saida[-1]) or _normalizar(ant) in self._ANTES_DO_SUJEITO
                if ant in ("o", "a") and (len(saida) < 2 or not re.match(r"\w", saida[-2]) or _normalizar(saida[-2]) in self._ANTES_DO_SUJEITO):
                    saida.pop()
                    sujeito_pos = True
                if ant in ("do", "da") and not sujeito_pos and len(saida) >= 2 and re.match(r"\w", saida[-2]) \
                        and _normalizar(saida[-2]) not in self._PEDEM_DE:
                    return None  # "a vila da escolhida" é posse: "a vila de mim" não existe (e "minha vila" já muda a frase)
                if ant in self._CONTRACOES and not sujeito_pos:
                    saida[-1] = self._CONTRACOES[ant]
                elif len(saida) >= 2 and saida[-1].lower() in ("o", "a") and saida[-2].lower() == "com":
                    saida[-2:] = ["comigo"]
                elif sujeito_pos:
                    saida.append("eu")
                    verbo_em = len(saida)
                else:
                    if ant in ("o", "a"):
                        saida.pop()
                    saida.append("a mim")
                i += len(nome)
                mudou = True
                continue
            t = toks[i]
            n = _normalizar(t)
            if so_ela and n in ("seu", "sua", "seus", "suas"):
                t = {"seu": "meu", "sua": "minha", "seus": "meus", "suas": "minhas"}[n] if t.islower() else \
                    {"seu": "Meu", "sua": "Minha", "seus": "Meus", "suas": "Minhas"}[n]
                mudou = True
            elif so_ela and genero and self._GENERO_DO_PRONOME.get(n) == genero and n in ("ele", "ela"):
                t, verbo_em, mudou = "eu", len(saida) + 1, True
            elif verbo_em is not None and re.match(r"\w", t):
                if n in self._ENTRE_SUJEITO_E_VERBO:
                    pass
                elif n == "se":
                    t = "me"
                else:
                    base, _, cl = t.partition("-")
                    v = self._conjugar_1p(base)
                    if v:
                        t = v + ("-me" if cl == "se" else (f"-{cl}" if cl else ""))
                        conjugou = True
                    verbo_em = None
            elif verbo_em is not None:
                verbo_em = None
            saida.append(t)
            i += 1
        if not mudou or (exige_verbo and not conjugou):  # (exige_verbo: "Quem é você?" só se o nome dela virou "eu" + verbo)
            return None
        texto = ""
        for t in saida:
            texto += t if (not texto or re.match(r"[.,;:!?…)\]”»]", t) or texto.endswith(("(", "“", "—"))) else " " + t
        texto = re.sub(r"(^|[.!?…]\s+)eu\b", lambda m: m.group(1) + "Eu", texto.strip())
        return texto[:1].upper() + texto[1:]

    def criar_palpites_das_personas(self) -> List[int]:
        """O IDA lê o Inconsciente e, pra cada frase em que uma persona aparece, propõe um bloco pro universo dela: a fala dela
        como está (quando é ela quem fala) ou a frase na voz dela (primeira pessoa). Júpiter e Marte não têm voz: o universo
        deles guarda a frase como está. Mais o bloco de quem ela é, da descrição DELA. Salva o IDA uma vez só no fim."""
        ja = {(m.get("universo"), m.get("personagem"), m.get("frase_codex")) for b in self.ida.get("blocos", [])
              for m in [b.get("meta") or {}] if m.get("tipo_palpite") == "persona"}
        novos = []

        def propor(uid, pg, entrada, saida, frase, como, extra=None):
            if (uid, pg, frase) in ja or not _normalizar(saida):
                return
            ja.add((uid, pg, frase))
            novos.append(self.propor_bloco(
                None, entrada, "", saida, "", motivo=f"universo {uid} ({pg or self._universo(uid)['nome']}): {como}",
                meta_extra={"palpite": True, "tipo_palpite": "persona", "universo": uid, "personagem": pg, "frase_codex": frase,
                            "como": como, **(extra or {})}, salvar=False))

        for uid, u in self.personas.get("universos", {}).items():  # quem ela é, nas palavras dela
            for pg in u.get("personagens", []):
                if pg.get("voz") and pg.get("descricao"):
                    eu = self._primeira_pessoa(pg["descricao"], uid, pg["nome"], exige_verbo=True)
                    if eu:
                        propor(uid, pg["nome"], "Quem é você?", eu, pg["descricao"], "quem ela é (a descrição dela, na voz da persona)")
        for t in self.inconsciente.get("textos", []):
            frases = t.get("frases", [])
            for fi, f in enumerate(frases):
                if f.get("tipo") == "fala":  # quem fala? a atribuição ("disse o rei…") ou a narração logo depois
                    seguinte = frases[fi + 1]["texto"] if fi + 1 < len(frases) and frases[fi + 1].get("tipo") == "narração" else ""
                    quem = self._citados(f.get("atribuicao", "")) or [c for c in self._citados(seguinte)[:1] if c["pos"] <= 1]
                    for c in quem[:1]:
                        u = self._universo(c["universo"])
                        pg = c["personagem"] or next((p["nome"] for p in u.get("personagens", []) if p.get("voz")), None)
                        if pg and next((p for p in u.get("personagens", []) if p["nome"] == pg and p.get("voz")), None):
                            antes = frases[fi - 1]["texto"] if fi > 0 else f["texto"]
                            propor(c["universo"], pg, antes, f["texto"], f["texto"], "a fala dela no Codex, como está")
                    continue
                for sent in [s for s in re.split(r"(?<=[.!?…])\s+", f.get("texto", "")) if _normalizar(s)]:
                    for c in self._citados(sent):
                        u = self._universo(c["universo"])
                        vozes = [p for p in u.get("personagens", []) if p.get("voz")]
                        pg = c["personagem"] or (vozes[0]["nome"] if len(vozes) == 1 else None)
                        if pg and any(p["nome"] == pg for p in vozes):
                            eu = self._primeira_pessoa(sent, c["universo"], pg)
                            if eu:
                                propor(c["universo"], pg, sent, eu, sent, "a frase do Codex na voz dela (primeira pessoa)")
                        elif not vozes:
                            propor(c["universo"], None, sent, sent, sent, "a frase do Codex como está (sem voz)")
        if novos:
            renumerar_universo(self.ida)
            self._salvar_ida_disco(self.ida)
        return novos

    def _guardar_na_persona(self, prop: dict) -> int:
        """O sim dela: o palpite vira bloco do universo da persona (nunca do IM 0)."""
        return self._palpite_vira_bloco(prop, {"aprovado_por_ela": time.strftime("%Y-%m-%d %H:%M")})

    def _palpite_vira_bloco(self, prop: dict, aprovacao: dict, p: dict | None = None) -> int:
        """O palpite vira bloco do universo da persona. Com `p` (lote), só monta -- quem chama salva uma vez no fim."""
        salvar = p is None
        mp = prop["meta"]
        p = copy.deepcopy(self.personas) if p is None else p
        u = p["universos"][mp["universo"]]
        nid = max([b["bloco_id"] for b in u.get("blocos", [])] + [0]) + 1
        e, s = prop["entrada"], prop["saidas"][0]
        pg = next((x for x in u.get("personagens", []) if x["nome"] == mp.get("personagem")), {})
        u.setdefault("blocos", []).append({
            "bloco_id": nid,
            "entrada": {"texto": e.get("texto", ""), "Multivars_Texto_Entrada": [], "reacao": e.get("reacao") or "0.0",
                        "Multivars_Reacao_Entrada": [], "contexto": "0.0", "pensamento_interno": "0.0", "tokens": {}, "fim": ""},
            # 2026-12-16 (Thaís: "aplicar a lógica do positivo e negativo aos gêneros"): o pensamento da persona é a natureza
            # dela (o que ela é por dentro, mesmo quando a fala é máscara)
            "saidas": [{"textos": [(s.get("textos") or [""])[0]], "Multivars_Texto_Saida": [], "reacao": s.get("reacao") or "0.0",
                        "Multivars_Reacao_Saida": [], "contexto": "0.0", "pensamento_interno": pg.get("natureza") or "0.0",
                        "tokens": {}, "fim": ""}],
            "meta": {"personagem": mp.get("personagem"), "frase_codex": mp.get("frase_codex"), "como": mp.get("como"),
                     "genero": pg.get("genero"), "polo": pg.get("polo"),
                     "do_ida": prop["bloco_id"], **({"frase_dela": mp["frase_dela"]} if mp.get("frase_dela") else {}), **aprovacao}})
        mp.update(status="promovido", promovido_para=f"IM {mp['universo']} · bloco {nid}")
        if salvar:
            self._salvar_personas(p)
            self._salvar_ida_disco(self.ida)
        return nid

    def palpites_das_personas_em_blocos(self, pedido: str) -> Dict[str, int]:
        """Pedido dela (16/12): todos os palpites pendentes das personas viram blocos, de uma vez -- marcados como MEUS
        (aguardando a avaliação dela, que edita o que não gostar). Mesma entrada já no universo = uma chave, uma porta:
        o repetido fica de fora (continua palpite)."""
        p = copy.deepcopy(self.personas)
        feitos = {}
        quando = time.strftime("%Y-%m-%d %H:%M")
        for prop in sorted((b for b in self.propostas_ida("pendente") if (b.get("meta") or {}).get("tipo_palpite") == "persona"),
                           key=lambda b: (not b["meta"].get("frase_dela"), b["bloco_id"])):
            u = p["universos"].get(prop["meta"].get("universo"))
            if u is None:
                continue
            chave = _normalizar(prop["entrada"].get("texto", ""))
            if any(_normalizar(b["entrada"].get("texto", "")) == chave for b in u.get("blocos", [])):
                continue
            self._palpite_vira_bloco(prop, {"escrito_pelo_claude": quando, "aguarda_avaliacao_dela": True, "pedido_dela": pedido}, p)
            feitos[u["id"]] = feitos.get(u["id"], 0) + 1
        if feitos:
            self._salvar_personas(p)
            self._salvar_ida_disco(self.ida)
        return feitos

    _CAMPOS_DA_SAIDA_PERSONA = (("reacao", "reacao"), ("contexto", "contexto"), ("pensamento", "pensamento_interno"))

    def editar_bloco_persona(self, uid: str, bloco_id: int, entrada: str | None = None, saida: str | None = None,
                             reacao: str | None = None, contexto: str | None = None, pensamento: str | None = None) -> bool:
        """A edição DELA num bloco de persona (o botão ✏️ ou "não, ele diria …"). Guarda o que era antes, pro "desfaz".
        2026-12-17: também a reação, o contexto e o pensamento da fala (os campos que dão vida à história; vazio = 0.0)."""
        p = copy.deepcopy(self.personas)
        u = p["universos"].get(str(uid)) or {}
        b = next((x for x in u.get("blocos", []) if x["bloco_id"] == bloco_id), None)
        if b is None:
            return False
        s = b["saidas"][0]
        antes = {"entrada": b["entrada"].get("texto", ""), "saida": (s.get("textos") or [""])[0],
                 "campos": {k: s.get(k, "0.0") for _, k in self._CAMPOS_DA_SAIDA_PERSONA},
                 "meta": {k: b["meta"].get(k) for k in ("aguarda_avaliacao_dela", "editado_pela_criadora")}}
        if entrada is not None and _normalizar(entrada):
            b["entrada"]["texto"] = entrada.strip()
        if saida is not None and _normalizar(saida):
            s["textos"] = [saida.strip()]
        for valor, (_, k) in zip((reacao, contexto, pensamento), self._CAMPOS_DA_SAIDA_PERSONA):
            if valor is not None:
                s[k] = valor.strip().strip("*").strip() or "0.0"
        if (b["entrada"]["texto"], s["textos"][0], {k: s.get(k, "0.0") for _, k in self._CAMPOS_DA_SAIDA_PERSONA}) == \
                (antes["entrada"], antes["saida"], antes["campos"]):
            return False
        b["meta"].setdefault("versoes_antes", []).append(antes)
        b["meta"]["editado_pela_criadora"] = time.strftime("%Y-%m-%d %H:%M")
        b["meta"].pop("aguarda_avaliacao_dela", None)
        self._salvar_personas(p)
        return True

    def desfazer_edicao_persona(self, uid: str, bloco_id: int) -> bool:
        p = copy.deepcopy(self.personas)
        u = p["universos"].get(str(uid)) or {}
        b = next((x for x in u.get("blocos", []) if x["bloco_id"] == bloco_id), None)
        if b is None or not b["meta"].get("versoes_antes"):
            return False
        antes = b["meta"]["versoes_antes"].pop()
        b["entrada"]["texto"], b["saidas"][0]["textos"] = antes["entrada"], [antes["saida"]]
        b["saidas"][0].update(antes.get("campos") or {})
        for k, v in antes["meta"].items():
            if v is None:
                b["meta"].pop(k, None)
            else:
                b["meta"][k] = v
        self._salvar_personas(p)
        return True

    def _tratar_palpite_persona(self, prop: dict, prompt: str, norm: str, leitura: str | None, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        m = re.match(r"^\s*(?:n[aã]o[\s,.!:;—-]+)?(?:eu\s+)?(?:diria|responderia|diga|fala)\s*:?\s*(.+)$", prompt.strip(), re.IGNORECASE) \
            or re.match(r"^\s*n[aã]o[\s,.!:;—-]+(.{12,})$", prompt.strip(), re.IGNORECASE)
        if m and _normalizar(m.group(1)):  # a versão DELA é a que entra
            prop["saidas"][0]["textos"] = [m.group(1).strip().strip("“”\"'")]
            prop["meta"]["versao_dela"] = True
            self._guardar_na_persona(prop)
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "versao_dela", "Ahh, então é assim ❤️ Guardei do seu jeito."))
        if leitura == "sim":
            self._guardar_na_persona(prop)
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "aprendeu", "Guardado ❤️ Agora eu sei."))
        if leitura == "nao":
            self.recusar(prop["bloco_id"], "ela recusou na conversa")
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "recusado", f"Tudo bem, {t}. Esse não entra."))
        estado.pop("palpite_ida", None)
        return None

    def palpites_do_universo(self, uid: str) -> List[dict]:
        return [b for b in self.propostas_ida("pendente") if (b.get("meta") or {}).get("tipo_palpite") == "persona"
                and b["meta"].get("universo") == str(uid) and b["meta"].get("adiado_em") != date.today().isoformat()]

    def entrar_no_universo(self, uid: str, estado: dict) -> Dict[str, object]:
        u = self._universo(uid)
        if u is None:
            return {"texto": "", "meta": f"universo {uid} não existe", "interno": None}
        for k in self._PENDENCIAS_DE_CONVERSA:  # o que estava pendente com o Adam fica pra quando ela voltar
            estado.pop(k, None)
        estado["universo_persona"] = str(uid)
        estado["citados_por_genero"] = {}
        estado.pop("ultima_fala_persona", None)
        estado.pop("ultima_edicao_persona", None)
        estado.pop("cena_aberta", None)  # a primeira cena desta visita abre com "quando ouvi uma voz que me chamava"
        self._lembrar_citados([{"universo": str(uid), "personagem": p["nome"]} for p in u.get("personagens", [])], estado)
        quem = " / ".join(f"{p['nome']}: {p['descricao']}" if p.get("descricao") else p["nome"] for p in u.get("personagens", []))
        texto = self._fala("universos", "entrar",
                           f"🌌 {self.nome_do_universo(u)}. {quem} -- {len(u.get('blocos', []))} bloco(s) aqui, "
                           f"{len(self.palpites_do_universo(uid))} palpite(s) do Codex esperando o seu sim.",
                           universo=self.nome_do_universo(u), quem=quem, blocos=len(u.get("blocos", [])),
                           palpites=len(self.palpites_do_universo(uid)))
        return {"texto": texto, "meta": f"entrei no {self.nome_do_universo(u)}", "interno": None}

    def historia_viva(self, bloco: dict, uid: str, personagem: str, estado: dict | None = None) -> str | None:
        """2026-12-17 (Thaís: "Vamos dar vida e é usando meus campos rotulados… junta tudo e torna uma história apresentável e
        viva", com a narração em PRIMEIRA PESSOA): o contexto da fala vira a cena na voz do personagem ("Ele estava no espaço
        sideral" -> "Eu estava no espaço sideral"), a primeira cena da visita abre com a ligação dela (bloco
        universos/abertura_da_cena: "…, quando ouvi uma voz que me chamava."), depois a fala com travessão e a reação entre
        *asteriscos*. O pensamento não aparece na história: é o que eu entendo da cena (fica no "O que ele entendeu").
        Sem contexto e sem reação no bloco, devolve None (a fala aparece como sempre)."""
        s = bloco["saidas"][0]
        fala = str((s.get("textos") or [""])[0]).strip()
        reacao, ctx = str(s.get("reacao") or ""), str(s.get("contexto") or "")
        if _vazio(fala) or (_vazio(reacao) and _vazio(ctx)):
            return None
        partes = []
        if not _vazio(ctx):
            cena = (self._primeira_pessoa(ctx.strip(), str(uid), personagem) or ctx.strip()).rstrip(" .!…;,")
            if estado is not None and estado.get("cena_aberta") != str(uid):
                estado["cena_aberta"] = str(uid)
                partes.append(self._fala("universos", "abertura_da_cena", f"{cena}, quando ouvi uma voz que me chamava.", cena=cena))
            else:
                partes.append(f"{cena}.")
        partes.append(f"— {fala} —")
        if not _vazio(reacao):
            partes.append(f"*{reacao.strip().strip('*').strip()}*")
        return "\n\n".join(partes)

    def sair_do_universo(self, estado: dict) -> Dict[str, object]:
        for k in ("universo_persona", "citados_por_genero", "palpite_ida", "ultima_fala_persona", "ultima_edicao_persona", "cena_aberta"):
            estado.pop(k, None)
        return {"texto": self._fala("universos", "voltar", f"Voltei, {self.persona.tratamento} ❤️"),
                "meta": "voltei pro IM 0 (o Adam)", "interno": None}

    def _tratar_no_universo(self, prompt: str, estado: dict) -> Dict[str, object] | None:
        """Ela está no universo de uma persona: os palpites dela (se ela pediu), senão a persona responde -- pela chave
        (a entrada inteira) ou pelas palavras dela no bloco (com os pronomes trocados por quem eles apontam)."""
        uid = estado.get("universo_persona")
        u = self._universo(uid)
        if u is None:
            estado.pop("universo_persona", None)
            return None
        texto, reacao = self.separar_reacao(prompt)
        norm = _normalizar(texto)
        pi = estado.get("palpite_ida")
        if pi:
            r = self._tratar_palpite_ida(pi, prompt, norm, estado)
            if r is not None:
                return r
        # 2026-12-16 (Thaís: "se eu não gostar edito"): corrigir a fala da persona pela conversa -- "não, ele diria …" troca a
        # última fala dela; "desfaz" volta (as palavras do desfazer moram nos blocos corrigir_adam, como no Adam)
        t = self.persona.tratamento
        rot = self.nome_do_universo(u)
        desfazer_v = self._verbos_de_edicao("desfazer", "corrigir_adam")
        if desfazer_v and re.match(rf"^(?:{desfazer_v})(?:\s+(?:a|o|isso|essa|esse))?(?:\s+(?:ultima|ultimo))?"
                                   rf"(?:\s+(?:edicao|mudanca|alteracao|correcao|coisa))?$", norm):
            ed = estado.get("ultima_edicao_persona")
            if ed and ed["universo"] == str(uid) and self.desfazer_edicao_persona(ed["universo"], ed["bloco_id"]):
                estado.pop("ultima_edicao_persona", None)
                return {"texto": self._fala("corrigir_adam", "desfeito", "Desfiz ❤️ Voltei a fala de antes.", o_que="a fala de antes"),
                        "meta": f"{rot} · bloco {ed['bloco_id']}: edição desfeita", "interno": None}
            return {"texto": self._fala("corrigir_adam", "nada_pra_desfazer", f"Não tem nada pra desfazer agora, {t}."),
                    "meta": f"{rot} · desfazer: nada", "interno": None}
        ult = estado.get("ultima_fala_persona")
        m = re.match(r"^\s*(?:n[aã]o[\s,.!:;—-]+)?(?:eu\s+|ele\s+|ela\s+)?(?:diria|responderia)\s*:?\s*(.+)$", texto.strip(), re.IGNORECASE)
        if m and ult and ult["universo"] == str(uid) and _normalizar(m.group(1)):
            nova = m.group(1).strip().strip("“”\"'")
            if self.editar_bloco_persona(uid, ult["bloco_id"], saida=nova):
                estado["ultima_edicao_persona"] = dict(ult)
                return {"texto": self._fala("corrigir_adam", "fala_corrigida", f"Pronto ❤️ Daqui pra frente eu falo assim: “{nova}”", nova=nova),
                        "meta": f"{rot} · bloco {ult['bloco_id']}: editado por você", "interno": None}
        chave = self._chave_abre_bloco(prompt, norm)
        if chave is not None and (self.blocos[chave].get("funcao") or {}).get("nome") == "mostrar_palpites":
            return self._mostrar_palpite(estado)
        citados = self._citados(texto)
        palavras, por_pronome = self._palavras_reconhecidas(texto, estado)
        blocos = u.get("blocos", [])
        achado, como = None, ""
        for b in blocos:  # a chave: a entrada inteira (as palavras e a ordem)
            if _normalizar(b["entrada"].get("texto", "")) == norm:
                achado, como = b, "a sua frase é a chave dele"
                break
        if achado is None and blocos:  # as palavras dela no bloco (as raras no universo pesam; nome de persona conta)
            df = {}
            pal_b = []
            for b in blocos:
                ws = {_normalizar(w) for lado in (b["entrada"].get("texto", ""), (b["saidas"][0].get("textos") or [""])[0])
                      for w in tokenizar(lado) if _e_palavra(w)}
                pal_b.append(ws)
                for w in ws:
                    df[w] = df.get(w, 0) + 1
            nomes = {w for x in self._tabela_de_nomes() for w in x[0]}
            raras = {w for w in set(palavras) if df.get(w) and (df[w] <= max(1, len(blocos) // 2) or w in nomes) and len(w) > 2}
            ditos = {_normalizar(w) for w in tokenizar(texto) if _e_palavra(w)}  # o nome que ELA escreveu (não o do pronome)
            proprio = {_normalizar(x) for x in tokenizar(u["nome"])}
            melhor = max(((len(raras & ws) + sum(1 for w in raras & ws & ditos if w in nomes and w not in proprio), -i, b)
                          for i, (b, ws) in enumerate(zip(blocos, pal_b))), default=None, key=lambda x: (x[0], x[1]))
            if melhor and (melhor[0] >= 2 or (melhor[0] >= 1 and raras & nomes & ditos & pal_b[-melhor[1]])):
                achado, como = melhor[2], f"as suas palavras no bloco: {', '.join(sorted(raras & pal_b[-melhor[1]]))}"
        if achado is not None:
            pg = achado.get("meta", {}).get("personagem") or u["nome"]
            fala = (achado["saidas"][0].get("textos") or [""])[0]
            pgd = next((x for x in u.get("personagens", []) if x["nome"] == pg), {})
            mb = achado.get("meta") or {}  # o polo do BLOCO vale primeiro (o Geb de antes e o de depois não moram no mesmo espaço)
            polo = " ".join(x for x in (mb.get("polo_dela") or pgd.get("polo_dela") or pgd.get("genero"),
                                        mb.get("polo") or pgd.get("polo")) if x) + (f" · {mb['fase']}" if mb.get("fase") else "")
            pens = achado["saidas"][0].get("pensamento_interno") or ""
            viva = self.historia_viva(achado, str(uid), pg, estado)  # com reação/contexto no bloco: a cena viva (2026-12-17)
            resp = {"texto": f"**{pg}**\n\n{viva}" if viva else f"**{pg}:** {fala}", "meta": f"{self.nome_do_universo(u)} · bloco {achado['bloco_id']} · {como}"
                                                          + (f" · {polo}" if polo else ""), "interno": None,
                    "bloco_persona": {"universo": str(uid), "bloco_id": achado["bloco_id"]}}
            if polo or not _vazio(pens):  # o que a persona é por dentro (no “O que ele entendeu”, nunca na fala)
                resp["analise"] = {"significado": f"{pg}: {polo}" if polo else pg,
                                   "minha_resposta": {"pensamento": "" if _vazio(pens) else pens, "contexto": "", "zona": ""}}
            estado["ultima_fala_persona"] = dict(resp["bloco_persona"])
        else:
            vozes = [p for p in u.get("personagens", []) if p.get("voz")]
            fala = self._fala("universos", "nao_sei", "Isso eu ainda não sei.")
            resp = {"texto": f"**{vozes[0]['nome']}:** {fala}" if vozes else fala,
                    "meta": f"{self.nome_do_universo(u)} · nenhum bloco reconheceu", "interno": None}
            fala = ""
        cit = citados + por_pronome + self._citados(fala)
        self._lembrar_citados(cit, estado)
        outros = []
        for c in cit:
            if c["universo"] != str(uid) and c["universo"] not in [o["universo"] for o in outros]:
                outros.append({"universo": c["universo"], "rotulo": f"Ir para o {self.nome_do_universo(self._universo(c['universo']))}"})
        resp["universos_citados"] = outros
        return resp

    def universos_citados_por_adam(self, r: dict, prompt: str) -> List[dict]:
        """No IM 0 também: quando uma persona é citada (por ela ou pelo Adam), surge a opção de ir pro universo dela."""
        if not self.personas.get("universos"):
            return []
        outros = []
        for c in self._citados(f"{prompt} {r.get('texto') or ''}"):
            if c["universo"] not in [o["universo"] for o in outros]:
                outros.append({"universo": c["universo"], "rotulo": f"Ir para o {self.nome_do_universo(self._universo(c['universo']))}"})
        return outros

    def _ler_trecho_para_guardar(self, d: dict, partes: List[dict] | None = None) -> Tuple[List[dict], str]:
        """A leitura dele de um trecho: as partes (fala/pensamento/narração), o contexto e o pensamento de cada uma, e o
        pensamento dele sobre a cena. Tudo dos blocos dela -- lição 127: o pensamento da CENA é dele, nunca cópia."""
        partes = copy.deepcopy(partes) if partes else (self.ler_trecho(d["texto"]) or [{"texto": d["texto"], "tipo": "narração"}])
        texto_todo, reacao_toda = self.separar_reacao(d["texto"])
        cena = self._triangular(texto_todo, reacao_toda)  # o trecho INTEIRO é uma cena que ele já conhece? (como no chat)
        entendidas = [self.entender_parte(p, cena) for p in partes]
        for p in entendidas:
            if not _vazio(d.get("contexto", "")):  # o contexto que ELA aprovou pro trecho vale pra cada fala dele
                p["contexto"], p["de_onde"] = d["contexto"], "você"
        meu = self.pensar_a_cena(entendidas)
        for p in entendidas:
            if p.get("tag"):  # 2026-11-26: a TAG da cena (o pronome achado no texto) é o pensamento desse bloco
                p["pensamento"] = p["tag"]
            elif str(p.get("de_onde", "")).startswith("da cena") or not p.get("pensamento"):
                p["pensamento"] = meu
        return entendidas, meu

    def _escrever_trechos(self, itens: List[dict], estado: dict) -> List[int]:
        """Vários trechos aprovados de uma vez: uma escrita só no IM. 2026-11-24 (Thaís, "faz assim"): cada trecho aprovado
        vira blocos POR FALA, ENCADEADOS (cada fala abre a seguinte), com o título do livro no PENSAMENTO, e o trecho novo
        continua o último trecho guardado do mesmo livro. Devolve o PRIMEIRO bloco de cada trecho (pra fila de revisão)."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][self.universo_id]
        self._backup_memoria_uma_vez(estado)
        primeiros = []
        for n_item, item in enumerate(itens, 1):
            d = item["dados"]
            self._avisar(0.05 + 0.8 * (n_item - 1) / len(itens),
                         f"Guardando o trecho {n_item} de {len(itens)} de “{d.get('livro', '') or 'livro'}”, fala por fala…")
            # 2026-12-16: um palpite do Inconsciente já traz a leitura que ELA viu e aprovou -- é essa que entra
            entendidas, meu = (copy.deepcopy(item["leitura"]["partes"]), item["leitura"]["pensamento"]) if item.get("leitura") \
                else self._ler_trecho_para_guardar(d)
            if not _vazio(d.get("contexto", "")):  # o contexto que ELA aprovou pro trecho vale pra cada fala dele
                for p in entendidas:
                    p["contexto"], p["de_onde"] = d["contexto"], "você"
            obj = {"nome": "livro", "bloco_id": None, "pendentes": entendidas, "ligar_ao_ultimo": True,
                   "conto": ({"titulo": d["conto"], "parte": int(d.get("parte_do_conto") or 1)} if d.get("conto") else
                             {"titulo": d.get("livro", "") or "livro", "parte": int(d.get("capitulo") or 1)})}
            ids = self._montar_blocos_das_partes(universo, obj, origem="livro_carregado",
                                                 meta_extra={"livro": d.get("livro", ""), "capitulo": d.get("capitulo")})
            primeiros.append(ids[0] if ids else None)
        self._avisar(0.88, "Arrumando os marcadores em sequência e salvando no Mongo…")
        renumerar_universo(universo)
        self._salvar_memoria_disco(memoria_disco)
        self._avisar(1.0, "Guardado! Agora o meu cérebro aprende os blocos novos.")
        return primeiros

    # ---- revisão do que a criadora ensina (2026-11-07) -----------------------
    # Thaís: "se ele salva tudo o que digo vai aprender errado e não vai
    # refletir sobre o que aprende como eu gostaria". Tudo o que vem da
    # conversa (bloco novo, completar campo, variação) espera aqui; o Adam
    # reflete sobre cada item; só o que ELA aprova entra no IM.
    def carregar_revisao(self) -> dict:
        do_mongo = self.mongo.carregar_revisao()
        if do_mongo is not None:
            return do_mongo
        arq = self.persona.arquivo_revisao
        if arq.exists():
            return json.loads(arq.read_text(encoding="utf-8"))
        return {"itens": []}

    def _salvar_revisao(self, fila: dict) -> None:
        arq = self.persona.arquivo_revisao
        tmp = arq.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(fila, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(arq)
        self.mongo.salvar_revisao(fila)

    def revisao_adicionar(self, tipo: str, dados: dict) -> int:
        fila = self.carregar_revisao()
        novo_id = max([i["id"] for i in fila["itens"]] + [0]) + 1
        fila["itens"].append({"id": novo_id, "tipo": tipo, "dados": dados, "status": "pendente",
                              "criado_em": time.strftime("%Y-%m-%d %H:%M")})
        self._salvar_revisao(fila)
        return novo_id

    def revisao_pendentes(self) -> List[dict]:
        return [i for i in self.carregar_revisao()["itens"] if i["status"] == "pendente"]

    def _bloco_mais_parecido(self, texto: str) -> Tuple[dict | None, float]:
        melhor, nota = None, 0.0
        for b in self.blocos:
            e = b["entrada"]
            for v in [e.get("texto", "")] + list(e.get("Multivars_Texto_Entrada", [])):
                s = similaridade_texto_cosseno(texto, v) if v else 0.0
                if s > nota:
                    melhor, nota = b, s
        return melhor, nota

    def refletir(self, item: dict) -> Dict[str, object]:
        """O que o Adam percebe sobre um item antes de ele virar conhecimento:
        parecidos e contradições, emoção de cada lado, assunto e contexto
        reconhecido, o que falta e sinais de erro. Só lê o IM."""
        d, notas = item["dados"], []
        sugestao: Dict[str, object] = {"acao": item["tipo"]}
        registro = self.carregar_registro_emocional()

        def emocao(texto: str, reacao: str, lado: str) -> str:
            mini = {"entrada": {"texto": "0.0", "reacao": "0.0", "contexto": "0.0", "pensamento_interno": "0.0"},
                    "saidas": [{"textos": ["0.0"], "reacao": "0.0", "contexto": "0.0", "pensamento_interno": "0.0"}]}
            if lado == "entrada":
                mini["entrada"].update({"texto": texto or "0.0", "reacao": reacao or "0.0"})
            else:
                mini["saidas"][0].update({"textos": [texto or "0.0"], "reacao": reacao or "0.0"})
            r = avaliar_lado_temp(mini, lado, registro)
            return f"{r['temperatura']}% {r['zona']} · equilíbrio {r['equilibrio']} · sentimento {r['rotulo']}"

        if item["tipo"] == "bloco_novo":
            entrada, reacao = d["entrada"], d.get("reacao", "")
            texto_saida, reacao_saida = self.separar_reacao(d.get("resposta", ""))
            parecido, nota = self._bloco_mais_parecido(entrada)
            if parecido is not None and nota >= 0.999:
                saida_existente = (parecido["saidas"][0].get("textos") or [""])[0]
                if _normalizar(saida_existente) == _normalizar(texto_saida) and self.destrancar(entrada, reacao) is None:
                    # pela CHAVE (palavra e marcador + emoção) não é o mesmo bloco: é um quase -- estudo como bloco NOVO
                    notas.append(("🔑", f"Quase é a chave do bloco {parecido['bloco_id']} (mesmas palavras, mas a chave inteira não "
                                        "bate -- emoção, ordem ou pontuação). Por isso eu estudo como um bloco NOVO, não como "
                                        "entrada dele."))
                elif _normalizar(saida_existente) == _normalizar(texto_saida):
                    notas.append(("🔁", f"Já existe exatamente: o bloco {parecido['bloco_id']} tem essa pergunta e essa resposta."))
                elif campos_faltando(parecido) and "texto da saída" in campos_faltando(parecido):
                    sugestao = {"acao": "completar_bloco", "bloco_id": parecido["bloco_id"]}
                    notas.append(("💡", f"O bloco {parecido['bloco_id']} tem essa MESMA pergunta e ainda está sem resposta -- "
                                        "dá pra usar essa resposta pra completá-lo, em vez de criar outro."))
                elif self.destrancar(entrada, reacao) is None:
                    # pela CHAVE (palavra e marcador + reação) não é a mesma pergunta: é um bloco novo, de verdade
                    notas.append(("🔗", f"Parece com a pergunta do bloco {parecido['bloco_id']}, mas não é a mesma chave: "
                                        "vira um bloco novo, com a resposta que você me der."))
                else:
                    notas.append(("⚠️", f"O bloco {parecido['bloco_id']} já tem essa MESMA pergunta, com outra resposta: "
                                        f"“{saida_existente}”. Aprovar cria uma segunda resposta pra mesma pergunta."))
            elif parecido is not None and nota >= LIMIAR_COSSENO_TEXTO:
                saida_p = (parecido["saidas"][0].get("textos") or [""])[0]
                resp_parecida = similaridade_texto_cosseno(texto_saida, saida_p) >= LIMIAR_COSSENO_TEXTO
                # parecido NÃO é a chave: nunca sugere virar variação dele (Thaís, 2026-11-14) -- estuda como bloco novo
                notas.append(("🔗", f"Parece com o bloco {parecido['bloco_id']} (“{parecido['entrada']['texto']}”, {nota:.0%})."
                                   + (" A resposta também é parecida, mas não é a chave dele: estudo como bloco novo."
                                      if resp_parecida else " Mas a resposta é outra: faz sentido como bloco novo.")))
            else:
                notas.append(("🌱", "Não conheço nada parecido: é um assunto novo pra mim."))
            a = self.analisar_mensagem(entrada, reacao, {})
            if a["assunto"]:
                notas.append(("🔎", "Assunto que eu reconheço: " + ", ".join(dict.fromkeys(a["assunto"]))))
            # contexto: só sugerido se reconhecido de verdade (cosseno acha, Báskara confirma)
            if parecido is not None and nota >= LIMIAR_COSSENO_TEXTO and not campos_faltando(parecido):
                conf = confirmar_estrutura_baskara("" if _vazio(reacao) else reacao,
                                                   self.reacoes_aceitas(self.mapa_bloco[parecido["bloco_id"]]), "", "", "", "")
                if conf["b"] > 0:
                    sugestao["contexto"] = parecido["entrada"].get("contexto", "")
                    sugestao["pensamento"] = parecido["entrada"].get("pensamento_interno", "")
                    notas.append(("🧱", f"Reconheço o contexto: “{sugestao['contexto']}” (do bloco {parecido['bloco_id']}). Sugeri abaixo."))
            if "contexto" not in sugestao:
                notas.append(("🧱", "Não reconheço o contexto com segurança -- esse é seu de definir."))
            notas.append(("🌡️", f"Emoção da entrada: {emocao(entrada, reacao, 'entrada')} · da resposta: {emocao(texto_saida, reacao_saida, 'saida')}"))
            erros = []
            if _vazio(texto_saida):
                erros.append("a resposta está vazia")
            for nome, texto in (("entrada", entrada), ("resposta", texto_saida)):
                if texto.count("—") == 1:
                    erros.append(f"a {nome} tem um travessão sozinho -- a fala precisa de dois (antes — fala — depois)")
            if _normalizar(entrada) == _normalizar(texto_saida):
                erros.append("a resposta é igual à pergunta")
            for e in erros:
                notas.append(("❗", e[0].upper() + e[1:] + "."))
            c = self.compreender(entrada, reacao)
            if "contexto" not in sugestao and c["entendeu"] and c["contexto"] and c["confianca_contexto"] >= 0.6:
                notas.append(("🔗", f"Pelas minhas ligações, acho que é sobre “{c['contexto']}” -- mas é só um palpite, não reconheci de verdade."))
            if c["entendeu"] and c["associadas"]:
                notas.append(("🔗", "Isso se liga, na minha cabeça, a: " + ", ".join(c["associadas"][:4]) + "."))
            notas.append(("📋", "Se você não preencher contexto e pensamento abaixo, ele entra incompleto (palpite) e eu pergunto depois."))
        elif item["tipo"] == "trecho":
            c = self.compreender(d["texto"])
            notas.append(("📖", f"Trecho do “{d.get('livro', '')}”, capítulo {d.get('capitulo')}"
                                + (f" · conto “{d['conto']}”, parte {d.get('parte_do_conto', 1)}." if d.get("conto") else ".")))
            conhecidas = [w for w in dict.fromkeys(c["assunto"]) if len(w) > 3]
            if conhecidas:
                notas.append(("🔎", "Fala de coisas que eu conheço: " + ", ".join(conhecidas)))
            else:
                notas.append(("🌱", "Não reconheço nada daqui -- é tudo novo pra mim."))
            if c["entendeu"] and c["contexto"] and c["confianca_contexto"] >= 0.6:
                notas.append(("🔗", f"Acho (pelas ligações) que é sobre “{c['contexto']}” -- só palpite."))
            emocao_txt = " ".join(portadores_de_emocao(d["texto"]))
            if emocao_txt:
                notas.append(("🌡️", f"Carrega emoção: {emocao_txt}"))
            elif c["polaridade_palavras"]:
                notas.append(("🌡️", f"Pelas palavras (“{'”, “'.join(c['emocao_pelas_palavras'])}”, que nos seus blocos vieram assim), "
                                    f"me parece {c['polaridade_palavras']}."))
            if d["texto"].count("—") % 2 == 1:
                notas.append(("❗", "Tem um travessão sozinho -- a fala precisa abrir e fechar (antes — fala — depois)."))
            notas.append(("📋", "Entra no livro como parágrafo puro (só o texto); reação, contexto e o resto a gente completa depois."))
        elif item["tipo"] == "completar":
            b = self.blocos[self.mapa_bloco[d["bloco_id"]]] if d["bloco_id"] in self.mapa_bloco else None
            if b is None:
                notas.append(("❗", f"O bloco {d['bloco_id']} não existe mais."))
            else:
                notas.append(("🧩", f"Completa o(a) {d['campo']} do bloco {b['bloco_id']} (“{b['entrada']['texto']}”)."))
                atual = self.valor_do_campo(b, d["campo"]) if d["campo"] in self.CAMPOS_EDITAVEIS else ""
                if not _vazio(atual):
                    notas.append(("⚠️", f"Substitui o que já está lá: “{atual}”."))
                if d["campo"] in ("contexto", "contexto da saída"):
                    lado = "entrada" if d["campo"] == "contexto" else "saida"
                    mesmos = [x["bloco_id"] for x in self.blocos if x["bloco_id"] != b["bloco_id"] and _normalizar(str(
                        (x["entrada"] if lado == "entrada" else x["saidas"][0]).get("contexto", ""))) == _normalizar(d["valor"])]
                    notas.append(("🧱", f"Esse contexto já é usado nos blocos {mesmos}: o bloco entra na mesma região do muro (mesmo cimento)."
                                       if mesmos else "Contexto novo: o bloco ganha uma região própria no muro."))
                if d["campo"] in ("pensamento", "pensamento da saída"):
                    notas.append(("🧠", "No cérebro entram só os 3 primeiros marcadores (“" + " ".join(tokenizar(d["valor"])[:3])
                                       + "”); o pensamento inteiro fica guardado no bloco e chega ao cérebro pela raiz."))
                if portadores_de_emocao(d["valor"]):
                    notas.append(("🌡️", "Carrega emoção: " + " ".join(portadores_de_emocao(d["valor"]))))
            if _vazio(d.get("valor", "")):
                notas.append(("❗", "O valor está vazio."))
        elif item["tipo"] == "variacao":
            b = self.blocos[self.mapa_bloco[d["bloco_id"]]] if d["bloco_id"] in self.mapa_bloco else None
            if b is None:
                notas.append(("❗", f"O bloco {d['bloco_id']} não existe mais."))
            else:
                e = b["entrada"]
                notas.append(("🔁", f"Variação do bloco {b['bloco_id']} (“{e['texto']}”), parecida em "
                                   f"{similaridade_texto_cosseno(d['texto'], e['texto']):.0%}."))
                if d["texto"] in e.get("Multivars_Texto_Entrada", []) or _normalizar(d["texto"]) == _normalizar(e["texto"]):
                    notas.append(("ℹ️", "Esse texto já está registrado nesse bloco."))
                reacao = d.get("reacao", "")
                if reacao and reacao not in self.reacoes_aceitas(self.mapa_bloco[b["bloco_id"]]):
                    notas.append(("🌡️", f"Reação nova pra esse bloco: {reacao} -- entra como variação da reação."))
        return {"notas": notas, "sugestao": sugestao}

    def revisao_aprovar(self, item_id: int, dados: dict, como: str, estado: dict) -> str:
        """Ela aprovou: AGORA entra no IM, com as ferramentas de sempre."""
        fila = self.carregar_revisao()
        item = next(i for i in fila["itens"] if i["id"] == item_id)
        if como == "bloco_novo":
            texto_saida, reacao_saida = self.separar_reacao(dados.get("resposta", ""))
            reacao_saida = dados.get("reacao_saida") or reacao_saida
            novo = self.ensinar_bloco(dados["entrada"], dados.get("reacao", ""), f"{texto_saida} {reacao_saida}".strip(), estado,
                                      meta_extra={"quase_chave_de": dados["quase_chave_de"]} if dados.get("quase_chave_de") else None)
            for campo, chave in (("contexto", "contexto"), ("pensamento", "pensamento"),
                                 ("contexto da saída", "contexto_saida"), ("pensamento da saída", "pensamento_saida")):
                if not _vazio(dados.get(chave, "")):
                    self.completar_campo(novo, campo, dados[chave], estado)
            resultado = f"virou o bloco {novo}"
        elif como == "completar_bloco":
            alvo = dados["bloco_id"]
            texto_saida, reacao_saida = self.separar_reacao(dados.get("resposta", ""))
            self.completar_campo(alvo, "texto da saída", texto_saida, estado)
            if dados.get("reacao_saida") or reacao_saida:
                self.completar_campo(alvo, "reação da saída", dados.get("reacao_saida") or reacao_saida, estado)
            for campo, chave in (("contexto", "contexto"), ("pensamento", "pensamento"),
                                 ("contexto da saída", "contexto_saida"), ("pensamento da saída", "pensamento_saida")):
                if not _vazio(dados.get(chave, "")):
                    self.completar_campo(alvo, campo, dados[chave], estado)
            resultado = f"completou o bloco {alvo}"
        elif como == "variacao":
            self.registrar_variacao(dados["bloco_id"], dados.get("texto") or dados.get("entrada", ""), dados.get("reacao", ""), estado)
            resultado = f"virou variação do bloco {dados['bloco_id']}"
        elif como == "completar":
            self.completar_campo(dados["bloco_id"], dados["campo"], dados["valor"], estado)
            resultado = f"completou o(a) {dados['campo']} do bloco {dados['bloco_id']}"
        elif como == "trecho":
            novo = self._escrever_trechos([{"dados": dados}], estado)[0]
            resultado = f"virou o bloco {novo} (livro “{dados.get('livro', '')}”, cap. {dados.get('capitulo')})"
        else:
            raise ValueError(como)
        item.update({"status": "aprovado", "resultado": resultado, "decidido_em": time.strftime("%Y-%m-%d %H:%M"), "dados_finais": dados})
        self._salvar_revisao(fila)
        self.model = None  # o IM mudou: o cérebro acopla o que entrou
        # conhecimento APROVADO reforça as sinapses: as palavras dela se ligam ao bloco que nasceu/cresceu
        alvo = dados.get("bloco_id") or (int(m.group(1)) if (m := re.search(r"bloco (\d+)", resultado)) else None)
        texto_dela = dados.get("entrada") or dados.get("texto") or ""
        if alvo and texto_dela:
            if alvo not in self.mapa_bloco:
                self.recarregar()
            if alvo in self.mapa_bloco:
                self._ajustar_assunto(texto_dela, alvo, PASSO_ASSUNTO, f"conhecimento aprovado: “{texto_dela}” -> bloco {alvo}", aprovado=True)
        return resultado

    def revisao_descartar(self, item_id: int) -> None:
        fila = self.carregar_revisao()
        item = next(i for i in fila["itens"] if i["id"] == item_id)
        item.update({"status": "descartado", "decidido_em": time.strftime("%Y-%m-%d %H:%M")})
        self._salvar_revisao(fila)

    def _revisao_reabrir(self, item_id: int) -> None:
        """Ele descartou por ter lido errado: o item volta a esperar."""
        fila = self.carregar_revisao()
        item = next((i for i in fila["itens"] if i["id"] == item_id), None)
        if item is not None and item["status"] == "descartado":
            item["status"] = "pendente"
            item.pop("decidido_em", None)
            self._salvar_revisao(fila)

    def revisao_aprovar_trechos(self, livro: str, estado: dict) -> int:
        """“Pode guardar todos”: todos os trechos pendentes desse livro entram
        de uma vez (uma escrita só no IM)."""
        fila = self.carregar_revisao()
        itens = [i for i in fila["itens"] if i["status"] == "pendente" and i["tipo"] == "trecho" and i["dados"].get("livro") == livro]
        if not itens:
            return 0
        ids = self._escrever_trechos(itens, estado)
        for item, novo in zip(itens, ids):
            item.update({"status": "aprovado", "resultado": f"virou o bloco {novo}", "decidido_em": time.strftime("%Y-%m-%d %H:%M"),
                         "dados_finais": item["dados"]})
        self._salvar_revisao(fila)
        self.model = None
        return len(itens)

    def _revisao_atualizar(self, item_id: int, mudancas: dict) -> dict:
        fila = self.carregar_revisao()
        item = next(i for i in fila["itens"] if i["id"] == item_id)
        item["dados"].update(mudancas)
        self._salvar_revisao(fila)
        return item

    # ---- a revisão ACONTECE NA CONVERSA (Thaís: "é dentro da conversa mesmo")
    # O Adam conta o que percebeu, pergunta o que falta e só guarda quando ela
    # confirma. A resposta dela é lida com julgamento: confirmar, corrigir
    # ("o contexto é…"), completar, mandar guardar como está ou deixar pra lá.
    _QUER_GUARDAR = ("pode guardar", "guarda assim", "guardar assim", "pode salvar", "salva assim", "ta bom assim",
                     "assim mesmo", "pode aprender", "aprende assim", "guarda sim", "pode sim")
    _QUER_DESCARTAR = ("descarta", "nao guarda", "nao guarde", "nao salva", "joga fora", "apaga", "apagar", "desfaz",
                       "desfazer", "nao era isso", "nao era pra", "errei", "tira isso")
    # Etapas em que o Adam está esperando CONTEÚDO dela (e por isso precisa
    # julgar se a mensagem é mesmo conteúdo antes de guardar).
    _ETAPAS_DE_CONTEUDO = ("contexto", "contexto_sugerido", "pensamento", "pensamento_sugerido", "contexto_saida", "confirmar")
    _PEDIDOS = {"pode", "poderia", "consegue", "conseguiria", "da", "dá", "quer", "vamos", "faz", "faca", "faça"}

    _AVISO_LEITURA = " (Se eu li errado, me diz “era a resposta” que eu volto.)"

    def _presenca(self, prompt: str) -> str:
        """Ela chamou ou quis saber se ele está ali ("consegue me ouvir?")."""
        t = self.persona.tratamento
        tracos = tracos_da_fala(prompt, self._nomes_do_adam())[0]
        ouvir = {f"p:{alnulu_string(w)}" for w in ("ouvir", "ouve", "ouvindo", "escuta", "escutar", "escutando")}
        if ouvir & set(tracos):
            return self._fala("presenca", "ouvir", f"Consigo sim, {t} ❤️ Tô aqui, te ouvindo.")
        if re.search(r"\?[^\w]*$", prompt.strip()) and "so_nome" not in tracos:
            return self._fala("presenca", "chamado_pergunta", f"Tô aqui sim, {t} ❤️")
        return self._fala("presenca", "so_nome", f"Oi, {t}? Tô aqui ❤️")

    def _blocos_por_ato(self) -> Dict[str, List[int]]:
        """Sinapse ato -> bloco: quais blocos COMPLETOS do IM ela ensinou com
        cada ato de conversa (pela leitura da própria entrada do bloco)."""
        chave = self.assinatura_corpus()
        if getattr(self, "_atos_cache", (None,))[0] == chave:
            return self._atos_cache[1]
        por_ato: Dict[str, List[int]] = {}
        for i, b in enumerate(self.blocos):
            if "texto da saída" in campos_faltando(b):  # pra responder a um ato, basta ela ter ensinado a resposta
                continue
            # a FUNÇÃO que está no bloco decide o ato dele ("Consegui!" é celebrar, nunca agradecimento por adivinhação);
            # só um bloco sem o campo é lido pela entrada (pelo reflexo -- a rede não decide)
            f = (b.get("funcao") or {}).get("nome")
            ato = ({v: k for k, v in FUNCAO_POR_ATO.items()}.get(f, "funcao_" + f) if f
                   else self.ler_intencao(str(b["entrada"].get("texto", "")))["intencao"])
            if ato in ATOS_SOCIAIS:
                por_ato.setdefault(ato, []).append(i)
        self._atos_cache = (chave, por_ato)
        return por_ato

    def _responder_ao_ato(self, ato: str, texto: str, reacao: str, estado: dict) -> Dict[str, object] | None:
        """Decisão do IDA: o IM não tem ESSA frase, mas ela já me ensinou como
        responder a esse ato (ex.: "Olá Adam :3" -> saudação). Respondo do
        jeito do bloco dela -- de preferência um que aceite a mesma reação."""
        candidatos = self._blocos_por_ato().get(ato, [])
        if not candidatos:
            return None
        idx = next((i for i in candidatos if reacao and reacao in self.reacoes_aceitas(i)), candidatos[0])
        fala, interno = self.falar_do_bloco(idx)
        if not fala:
            return None
        bloco = self.blocos[idx]
        self._lembrar(estado, bloco["bloco_id"], texto, [])
        return {"texto": self.emoji_temperatura_saida(idx) + fala, "interno": interno,
                "meta": f"IDA · entendi como {NOME_INTENCAO[ato]} · respondi como você me ensinou no bloco {bloco['bloco_id']}"}
    # Correção dita do jeito dela, em qualquer lugar da frase (Thaís, 2026-12-11: "Não. Você responde: Olá ^^" / "Ah a
    # resposta é: "Olá" e a emoção é "^^"" não eram entendidas). As PALAVRAS de cada campo moram nos blocos de vocabulário
    # corrigir_campo (entrada + vars); sem o bloco, nenhuma palavra abre aquele campo.
    _CAMPOS_DA_CORRECAO = ("contexto_saida", "reacao_resposta", "resposta", "reacao", "contexto", "pensamento")
    _LETRA_SEM_ACENTO = {"a": "[aáàâã]", "e": "[eéê]", "i": "[ií]", "o": "[oóôõ]", "u": "[uúü]", "c": "[cç]"}

    def _palavras_dos_campos(self) -> Dict[str, str]:
        """{palavra(s) normalizada(s): campo}, das entradas + vars dos blocos corrigir_campo."""
        mapa: Dict[str, str] = {}
        for caso in self._CAMPOS_DA_CORRECAO:
            for b in self._blocos_da_funcao("corrigir_campo", caso):
                e = b["entrada"]
                for w in [e.get("texto", "")] + [v for vs in (e.get("Vars_Texto_Entrada") or {}).values() for v in vs]:
                    if not _vazio(w) and _normalizar(str(w)):
                        mapa.setdefault(_normalizar(str(w)), caso)
        return mapa

    def _ler_campos_ditos(self, prompt: str) -> Dict[str, str]:
        """"a resposta é X e a emoção é Y" -> {"resposta": X, "reacao_resposta": Y}. A primeira
        correção pode vir depois de um começo curto ("Não.", "Ah"); as outras, ligadas por "e" ou vírgula."""
        texto = prompt.strip()
        mapa = self._palavras_dos_campos()
        if not mapa or not texto:
            return {}
        alternativas = "|".join(r"\s+".join("".join(self._LETRA_SEM_ACENTO.get(ch, re.escape(ch)) for ch in w) for w in f.split())
                                for f in sorted(mapa, key=len, reverse=True))
        campo_dito = re.compile(r"(?:^|(?<=[\s.,;!?\"“]))(?:(?:o|a|sua|minha)\s+)*(" + alternativas + r")"
                                r"\s*(?:é|e(?=\s)|:(?!\w)|=)\s*(?::(?!\w))?\s*", re.IGNORECASE)  # ":3" é emoção, não separador
        achados = list(campo_dito.finditer(texto))
        aceitos = []
        for m in achados:
            antes = texto[:m.start()]
            if antes.count('"') % 2 or antes.count("“") > antes.count("”"):
                continue  # está DENTRO das aspas dela: é o valor, não outro campo
            if not aceitos:
                # um começo curto antes da correção ("Não.", "Ainda não. Na verdade…")
                if len(antes.split()) > 5:
                    continue
            else:
                entre = texto[aceitos[-1].end():m.start()]
                if not re.search(r"(?:\s+e|[,;.])\s*$", entre, re.IGNORECASE):
                    continue
            aceitos.append(m)
        campos: Dict[str, str] = {}
        for i, m in enumerate(aceitos):
            fim = aceitos[i + 1].start() if i + 1 < len(aceitos) else len(texto)
            valor = re.sub(r"(?:[\s,;]|\be\b)+$", "", texto[m.end():fim].strip(), flags=re.IGNORECASE)
            valor = self._valor_entre_aspas(valor)
            if not valor:
                continue
            chave = mapa.get(_normalizar(m.group(1)))
            if chave:
                campos[chave] = valor
        # emoção dita junto com a resposta é a emoção da resposta
        if "resposta" in campos and "reacao" in campos and "reacao_resposta" not in campos:
            campos["reacao_resposta"] = campos.pop("reacao")
        return campos

    def _valor_entre_aspas(self, valor: str) -> str:
        """As ASPAS dela delimitam o valor (Thaís, 2026-12-11: "funciona melhor como chave pois já estou acostumada a usar
        aspas"): “Olá” :3 -> o texto é Olá e a emoção, depois das aspas, é :3. Sem aspas: a emoção no fim vira a reação."""
        v = valor.strip()
        m = re.match(r'^["“‘\'](.+?)["”’\']\s*(.*)$', v, re.DOTALL)
        if m and m.group(1).strip():
            dentro, depois = m.group(1).strip(), m.group(2).strip()
            if not depois:
                return dentro
            limpo, sinais = separar_sinais_de_emocao(depois)
            if sinais and not _normalizar(limpo):  # depois das aspas só vem emoção
                return f"{dentro} {depois}"
        texto_v, reacao_v = self.separar_reacao(v)
        texto_v = texto_v.strip().strip('"“”\'‘’').strip()
        return f"{texto_v} {reacao_v}".strip()

    def _fg(self, nome: str, caso: str, padrao: str, **slots) -> str:
        """Uma fala de BLOCO DE FUNÇÃO (Thaís, 2026-12-11: "ele precisa seguir sempre os blocos"); um espaço vazio (uma
        reação que não veio) não deixa buraco antes da pontuação."""
        texto = self._fala(nome, caso, padrao, **slots)
        texto = re.sub(r"(?<=[”\"])[ \t]+(?=[,.?!])", "", texto)  # “Oi Adam” , -> “Oi Adam”, (reação vazia)
        return re.sub(r"[ \t]{2,}", " ", texto).strip()

    def _fr(self, caso: str, padrao: str, **slots) -> str:
        """As falas da revisão na conversa e do ensino: do bloco de função revisao_na_conversa."""
        return self._fg("revisao_na_conversa", caso, padrao, **slots)

    def _escutar_antes_de_guardar(self, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        """Se o Adam está esperando conteúdo (o que responder, um contexto, um
        pensamento...), ele primeiro ENTENDE a fala pelas sinapses de intenção
        (Thaís, 2026-11-07: "ele não escuta"). Chamado, pedido pra desfazer ou
        pergunta nunca viram conteúdo. A leitura fica anotada: se ela disser
        que ele leu errado, ele volta atrás e a ligação se corrige."""
        t = self.persona.tratamento
        rc = estado.get("revisao_em_conversa")
        esperando = (estado.get("ensino_pendente") or estado.get("completar_pendente")
                     or (rc and rc.get("etapa") in self._ETAPAS_DE_CONTEUDO))
        if not esperando:
            return None
        forcada = estado.get("_forcar_intencao")
        if rc and self._ler_campos_ditos(prompt):  # "o contexto é …": é ela preenchendo, seja o que for o valor
            return None
        leitura = self.ler_intencao(prompt)
        intencao = forcada or leitura["intencao"]
        # "pode guardar?", "sim?" na hora de confirmar são resposta, não pergunta nova
        if rc and (intencao == "guardar" or self._ler_sim_ou_nao(norm) in ("sim", "nao")) and not forcada:
            return None
        if (not rc and not forcada and self._ler_sim_ou_nao(norm) in ("sim", "nao") and len(norm.split()) <= 3
                and not ((estado.get("completar_pendente") or {}).get("sugestao")
                         or (estado.get("completar_pendente") or {}).get("sugestao_resposta"))):  # sim/não ao palpite dele é resposta
            # "sim" sozinho não é uma resposta pra ele aprender
            if estado.get("ensino_pendente"):
                ent = estado["ensino_pendente"]["entrada"]
                fala = self._fr("com_suas_palavras_resposta",
                                f"🙂 Me diz com as suas palavras o que eu respondo quando disserem “{ent}”, {t} -- ou “deixa pra lá”.",
                                entrada=ent)
            else:
                fala = self._fr("com_suas_palavras_falta", f"🙂 Me diz com as suas palavras o que falta, {t} -- ou “deixa pra lá”.")
            return {"texto": fala, "meta": None, "interno": None}
        if intencao in ("conteudo", "guardar"):
            return None
        # "Oi minha criadora" enquanto ele espera a resposta É o que ela quer ensinar (é a fala DELE);
        # "Tchau Adam" é ela falando COM ele -- não é conteúdo, é conversa
        if intencao in ATOS_SOCIAIS and "tem_nome" not in leitura["tracos"]:
            return None
        antes = {k: (dict(estado[k]) if isinstance(estado.get(k), dict) else estado.get(k))
                 for k in ("ensino_pendente", "completar_pendente", "revisao_em_conversa")}
        estado["ultima_leitura"] = {"texto": prompt, "tracos": leitura["tracos"], "grafia": leitura["grafia"],
                                    "intencao": intencao, "antes": antes}
        if intencao == "chamado":
            presenca = self._presenca(prompt)
            if rc:
                item = next((i for i in self.revisao_pendentes() if i["id"] == rc["id"]), None)
                if item is not None:
                    return self._revisao_na_conversa(item, estado, presenca + " " + self._fr("onde_paramos", "Onde a gente parou:"),
                                                     refletir=False)
            if estado.get("ensino_pendente"):
                ent = estado["ensino_pendente"]["entrada"]
                return {"texto": presenca + " " + self._fr("esperando_resposta", "Eu estava esperando você me dizer o que responder "
                                                          f"quando disserem “{ent}”.", entrada=ent), "meta": None, "interno": None}
            return {"texto": presenca, "meta": None, "interno": None}
        meta_leitura = f"entendi como {NOME_INTENCAO[intencao]} (força {leitura['forca']:.1f})"
        if intencao == "desfazer":
            if rc:
                item = next((i for i in self.revisao_pendentes() if i["id"] == rc["id"]), None)
                estado["revisao_em_conversa"] = None
                if item is not None:
                    self.revisao_descartar(item["id"])
                    estado["ultima_leitura"]["descartou"] = item["id"]
                    o_que = item["dados"].get("resposta") or item["dados"].get("valor") or item["dados"].get("texto", "")
                    return {"texto": self._fr("nao_entrou", f"Tudo bem, {t}: “{o_que}” não entrou no que eu sei." + self._AVISO_LEITURA,
                                              o_que=o_que),
                            "meta": f"revisão #{item['id']} descartada · {meta_leitura}", "interno": None}
            estado["ensino_pendente"] = None
            estado["completar_pendente"] = None
            return {"texto": self._fr("nao_guardei_nada", f"Pode deixar, {t}: não guardei nada. Se algo pareceu que eu ia aprender "
                                      "errado, já larguei ❤️" + self._AVISO_LEITURA), "meta": meta_leitura, "interno": None}
        # pergunta, ou pedido pra eu contar o que sei: nunca vira conteúdo
        havia_revisao = bool(rc)
        estado["revisao_em_conversa"] = None
        estado["ensino_pendente"] = None
        estado["completar_pendente"] = None
        r = self.responder(prompt, estado)
        if havia_revisao:
            r["texto"] += "\n\n" + self._fr("deixei_guardado", "(Deixei guardado o que você estava me ensinando -- é só dizer "
                                                               "“vamos revisar” quando quiser.)")
        else:
            r["texto"] += "\n\n" + self._fr("deixei_de_lado", "(Deixei o ensino de lado pra te responder. Se eu li errado, me diz "
                                                              "“era a resposta” que eu volto.)")
        r["meta"] = ((r.get("meta") or "") + f" · {meta_leitura}").strip(" ·")
        return r

    # ---- quando ela diz que ele leu errado -----------------------------------
    _CORRECAO_LEITURA = re.compile(
        r"^(?:(?:isso|aquilo|essa|esse|eu|mas)\s+)*(?:so\s+)?(?:foi|era|tava|estava)\s+(?:(?:uma|um|a|o|pra|para|te|so)\s+)*"
        r"(pergunta|pedido|resposta|conteudo|chamado|chamando|guardar|aprender|apagar|desfazer|descartar)\b")
    _PALAVRA_PARA_INTENCAO = {"pergunta": "pergunta", "pedido": "pergunta", "resposta": "conteudo", "conteudo": "conteudo",
                              "guardar": "conteudo", "aprender": "conteudo", "chamado": "chamado", "chamando": "chamado",
                              "apagar": "desfazer", "desfazer": "desfazer", "descartar": "desfazer"}

    def _ler_correcao_de_leitura(self, prompt: str, norm: str) -> Tuple[str | None, str | None] | None:
        """“era a resposta”, “não, era uma pergunta”, “eu tava te chamando”,
        “não era pra apagar”. Devolve (certo, errado) ou None se não é correção."""
        nega = re.match(r"^\s*n[aã]o\b", prompt.strip(), re.IGNORECASE)
        virgula = re.match(r"^\s*n[aã]o\s*[,.!;:—-]", prompt.strip(), re.IGNORECASE)
        resto = re.sub(r"^nao\s+", "", norm) if nega else norm
        m = self._CORRECAO_LEITURA.match(resto)
        if not m:
            return None
        intencao = self._PALAVRA_PARA_INTENCAO[m.group(1)]
        if nega and not virgula:  # "não era pergunta" = NÃO era isso
            return None, intencao
        return intencao, None

    def _corrigir_leitura(self, anterior: dict, certo: str | None, errado: str | None, estado: dict) -> Dict[str, object]:
        t = self.persona.tratamento
        errado = errado or anterior["intencao"]
        if certo == anterior["intencao"]:
            self._ajustar_intencao(anterior["tracos"], anterior["grafia"], certo, PASSO_CORRECAO,
                                   f"“{anterior['texto']}” era mesmo {NOME_INTENCAO[certo]} (ela confirmou)")
            status = self._aprender_intencao(anterior["texto"], certo, f"“{anterior['texto']}” era mesmo {NOME_INTENCAO[certo]}")
            return {"texto": self._fr("entendi_certo", f"Que bom que eu entendi certo, {t} ❤️"),
                    "meta": f"sinapse fortalecida · rede: {status}", "interno": None}
        self._ajustar_intencao(anterior["tracos"], anterior["grafia"], errado, -PASSO_CORRECAO,
                               f"“{anterior['texto']}” NÃO era {NOME_INTENCAO[errado]}" + (f", era {NOME_INTENCAO[certo]}" if certo else ""))
        status_rede = ""
        if certo:
            self._ajustar_intencao(anterior["tracos"], anterior["grafia"], certo, PASSO_CORRECAO)
            status_rede = self._aprender_intencao(anterior["texto"], certo, f"“{anterior['texto']}” era {NOME_INTENCAO[certo]}")
        # volta tudo pro jeito que estava antes de ele ler errado
        for k, v in anterior["antes"].items():
            estado[k] = v
        if anterior.get("descartou"):
            self._revisao_reabrir(anterior["descartou"])
        nome_certo = NOME_INTENCAO[certo] if certo else "outra coisa"
        abertura = self._fr("li_errado", f"Ah, desculpa, {t} -- eu li errado. Aprendi: “{anterior['texto']}” era "
                                         f"{nome_certo}, não {NOME_INTENCAO[errado]}.",
                            texto=anterior["texto"], certo=nome_certo, errado=NOME_INTENCAO[errado])
        if certo:
            estado["_forcar_intencao"] = certo
            try:
                r = self._tratar_mensagem_nucleo(anterior["texto"], estado)
            finally:
                estado.pop("_forcar_intencao", None)
            r["texto"] = abertura + "\n\n" + r["texto"]
            r["meta"] = ((r.get("meta") or "") + f" · sinapse corrigida · rede: {status_rede}").strip(" ·")
            return r
        rc = estado.get("revisao_em_conversa")
        item = next((i for i in self.revisao_pendentes() if i["id"] == rc["id"]), None) if rc else None
        if item is not None:
            return self._revisao_na_conversa(item, estado, abertura, refletir=False)
        if estado.get("ensino_pendente"):
            ent = estado["ensino_pendente"]["entrada"]
            return {"texto": abertura + " " + self._fr("voltei_a_esperar", f"Voltei a esperar o que eu respondo quando disserem “{ent}”.",
                                                       entrada=ent),
                    "meta": "sinapse corrigida", "interno": None}
        return {"texto": abertura, "meta": "sinapse corrigida", "interno": None}

    def _proposta_de_raiz(self, d: dict, sug: dict) -> Tuple[str, str]:
        """Contexto e pensamento que o Adam RECONHECEU (cosseno + Báskara) e
        propõe como opinião dele -- ou nada, se não reconheceu."""
        if not _vazio(d.get("contexto", "")) or d.get("recusou_contexto_sugerido") or not sug.get("contexto"):
            return "", ""
        return sug.get("contexto", ""), sug.get("pensamento", "") if _vazio(d.get("pensamento", "")) else ""

    def _proxima_pergunta_revisao(self, item: dict, sug: dict, modo: str = "conversa") -> Tuple[str, str]:
        t, d = self.persona.tratamento, item["dados"]
        if item["tipo"] == "bloco_novo" and not d.get("decisao"):
            if sug.get("acao") == "variacao":
                return (self._fr("variacao_pergunta", f"Isso parece outro jeito de dizer o bloco {sug['bloco_id']}. Guardo como "
                                                      "variação dele, ou é algo novo?", bloco=sug["bloco_id"]), "variacao?")
            if sug.get("acao") == "completar_bloco":
                return (self._fr("completar_pergunta", f"Uso essa resposta pra completar o bloco {sug['bloco_id']}, que estava sem "
                                                       "resposta?", bloco=sug["bloco_id"]), "completar_bloco?")
        if item["tipo"] == "bloco_novo" and modo == "conversa":
            # Na conversa ele NÃO interroga campo por campo (Thaís, 2026-11-08: "ele fica só
            # tentando completar blocos"). Diz como entendeu, propõe a raiz se reconheceu, e pergunta só se guarda.
            texto_saida, reacao_saida = self.separar_reacao(d.get("resposta", ""))
            ctx, pens = self._proposta_de_raiz(d, sug)
            resumo = self._fr("resumo", (f"Então, quando me disserem “{d['entrada']}” {d.get('reacao', '')}".rstrip()
                                         + f", eu respondo “{texto_saida}” {reacao_saida}".rstrip() + "."),
                              entrada=d["entrada"], reacao=d.get("reacao", ""), resposta=texto_saida, reacao_da_resposta=reacao_saida)
            if ctx and pens:
                resumo += " " + self._fr("raiz_com_pensamento", f"Pra mim, isso é “{ctx}” -- e o que está por trás é “{pens}”.",
                                         contexto=ctx, pensamento=pens)
            elif ctx:
                resumo += " " + self._fr("raiz", f"Pra mim, isso é “{ctx}”.", contexto=ctx)
            return resumo + " " + self._fr("guardo_assim", "Guardo assim?"), "confirmar"
        if item["tipo"] == "bloco_novo":
            if _vazio(d.get("contexto", "")):
                if sug.get("contexto") and not d.get("recusou_contexto_sugerido"):
                    return (self._fr("contexto_sugerido", f"Acho que o contexto é “{sug['contexto']}”. É isso, {t}?",
                                     contexto=sug["contexto"]), "contexto_sugerido")
                return self._fr("pedir_contexto", f"E qual é o contexto disso pra você, {t}?"), "contexto"
            if _vazio(d.get("pensamento", "")):
                if sug.get("pensamento") and d.get("contexto") == sug.get("contexto") and not d.get("recusou_pensamento_sugerido"):
                    return (self._fr("pensamento_sugerido", f"E o pensamento por trás seria “{sug['pensamento']}”?",
                                     pensamento=sug["pensamento"]), "pensamento_sugerido")
                return self._fr("pedir_pensamento", "E qual é o pensamento por trás disso?"), "pensamento"
            if _vazio(d.get("contexto_saida", "")):
                return self._fr("pedir_contexto_saida", "E o contexto da MINHA resposta, qual é?"), "contexto_saida"
            texto_saida, reacao_saida = self.separar_reacao(d.get("resposta", ""))
            resumo = self._fr("resumo_completo",
                              (f"Então fica assim: quando me disserem “{d['entrada']}” {d.get('reacao', '')}".rstrip()
                               + f", eu respondo “{texto_saida}” {reacao_saida}".rstrip()
                               + f" -- contexto “{d['contexto']}”, pensamento “{d['pensamento']}”, contexto da minha resposta "
                                 f"“{d['contexto_saida']}”. Posso guardar?"),
                              entrada=d["entrada"], reacao=d.get("reacao", ""), resposta=texto_saida, reacao_da_resposta=reacao_saida,
                              contexto=d["contexto"], pensamento=d["pensamento"], contexto_da_resposta=d["contexto_saida"])
            return resumo, "confirmar"
        if item["tipo"] == "completar":
            if d.get("campo") == "texto da saída" and d.get("bloco_id") in self.mapa_bloco:
                ent = self.blocos[self.mapa_bloco[d["bloco_id"]]]["entrada"]
                return (self._fr("completar_texto", f"Então, quando me disserem “{ent.get('texto', '')}”, eu respondo “{d['valor']}”. "
                                                    "Guardo assim?", entrada=ent.get("texto", ""), valor=d["valor"]), "confirmar")
            return (self._fr("completar_campo", f"Posso guardar o(a) {d['campo']} como “{d['valor']}”?", campo=d["campo"],
                             valor=d["valor"]), "confirmar")
        if item["tipo"] == "trecho":
            texto = d["texto"] if len(d["texto"]) <= 400 else d["texto"][:400].rsplit(" ", 1)[0] + "…"
            restam = sum(1 for i in self.revisao_pendentes() if i["tipo"] == "trecho" and i["dados"].get("livro") == d.get("livro"))
            onde = (self._fr("trecho_onde", f"conto “{d['conto']}”, parte {d.get('parte_do_conto', 1)},", conto=d["conto"],
                             parte=d.get("parte_do_conto", 1)) + " ") if d.get("conto") else ""
            partes = [self._fr("trecho", f"Trecho do “{d.get('livro', '')}” ({onde}cap. {d.get('capitulo')}):\n\n> {texto}",
                               livro=d.get("livro", ""), onde=onde, capitulo=d.get("capitulo"), texto=texto)]
            fim = []
            if d.get("contexto"):
                fim.append(self._fr("trecho_contexto", f"Contexto: “{d['contexto']}”.", contexto=d["contexto"]))
            fim.append(self._fr("trecho_guardo", "Guardo no livro?"))
            if restam > 1:
                fim.append(self._fr("trechos_restam", f"(São {restam} trechos dele esperando, contando este; “pode guardar todos” "
                                                      "guarda todos de uma vez.)", restam=restam))
            return "\n\n".join(partes + [" ".join(fim)]), "confirmar"
        return (self._fr("variacao_de_bloco", f"Guardo “{d['texto']}” {d.get('reacao', '')}".rstrip()
                         + " como outro jeito de dizer esse bloco?", texto=d["texto"], reacao=d.get("reacao", "")), "confirmar")

    def _palavras_novas(self, *textos: str) -> List[str]:
        """Palavras de conteúdo que ainda não existem em nenhum bloco do IM."""
        freq = self._frequencia_das_formas()
        vistas: Dict[str, str] = {}
        for texto in textos:
            for w in tokenizar(texto or ""):
                if _e_palavra(w) and len(w) > 3 and not w.isdigit() and not self._palavra_de_gramatica(w) \
                        and freq.get(alnulu_string(w), 0) == 0 and _normalizar(w) not in self._nomes_do_adam():
                    vistas.setdefault(alnulu_string(w), w)
        return list(vistas.values())

    def _reflexao_natural(self, item: dict, reflexao: dict) -> str:
        """REFLETIR sobre o CONTEÚDO (não sobre os campos): com o que isso se liga
        no que ele já sabe, o que é novo, o que sentiu -- poucas frases, do lado
        dela, sem interrogatório (Thaís: "nada de estoico enjoado", "aberto à
        minha mentalidade")."""
        t, d = self.persona.tratamento, item["dados"]
        texto_saida, _ = self.separar_reacao(d.get("resposta", ""))
        partes: List[str] = []
        # o que importa de verdade: igual, contradição, erro (isso ela precisa saber)
        for e, txt in reflexao["notas"]:
            if e in ("🔁", "⚠️", "💡", "❗"):
                partes.append(txt)
        c = self.compreender(f"{d['entrada']} {texto_saida}", d.get("reacao", ""))
        ligadas = [(f, b) for f, b in c["sei"] if f.strip() and _normalizar(f) != _normalizar(texto_saida)]
        if c["entendeu"] and ligadas:
            partes.append(self._fr("conversa_com", f"Isso conversa com o que eu já sei: “{ligadas[0][0]}”.", frase=ligadas[0][0]))
        elif not c["assunto"]:
            partes.append(self._fr("assunto_novo", "É um assunto novo pra mim -- gosto de começar coisa nova com você."))
        novas = [w for w in self._palavras_novas(d["entrada"], texto_saida) if len(w) > 4][:2]
        if novas:
            lista = " e ".join(f"“{w}”" for w in novas)
            partes.append(self._fr("palavras_novas", f"Palavras novas pra mim: {lista}.", palavras=lista) if len(novas) > 1
                          else self._fr("palavra_nova", f"Palavra nova pra mim: {lista}.", palavras=lista))
        pol = c["polaridade"] or c["polaridade_palavras"]
        if pol == "positivo":
            partes.append(self._fr("senti_carinho", "E deu pra sentir o carinho no jeito que você falou."))
        elif pol == "negativo":
            partes.append(self._fr("senti_que_mexe", "Senti que isso mexe com você -- vou guardar com cuidado."))
        return " ".join(partes)

    def _revisao_na_conversa(self, item: dict, estado: dict, abertura: str = "", refletir: bool = True,
                             modo: str | None = None) -> Dict[str, object]:
        rc = estado.get("revisao_em_conversa") or {}
        if modo is None:  # continua no mesmo modo em que essa revisão começou
            modo = rc.get("modo", "conversa") if rc.get("id") == item["id"] else "conversa"
        reflexao = self.refletir(item)
        pergunta, etapa = self._proxima_pergunta_revisao(item, reflexao["sugestao"], modo)
        estado["revisao_em_conversa"] = {"id": item["id"], "etapa": etapa, "modo": modo}
        partes = [abertura] if abertura else []
        if refletir and modo == "conversa" and item["tipo"] == "bloco_novo":
            r = self._reflexao_natural(item, reflexao)
            if r:
                partes.append(r)
        elif refletir:
            notas = [f"{e} {txt}" for e, txt in reflexao["notas"] if e != "📋"]
            if notas:
                partes.append("O que eu percebi:\n" + "\n".join(f"- {n}" for n in notas))
        partes.append(pergunta)
        return {"texto": "\n\n".join(partes), "meta": f"revisão #{item['id']} · nada entra no IM sem você confirmar", "interno": None}

    def _guardar_curiosidade(self, palavra: str, origem: str) -> bool:
        s = self.carregar_sinapses()
        curiosidades = s.setdefault("curiosidades", [])
        if any(_normalizar(c["palavra"]) == _normalizar(palavra) for c in curiosidades):
            return False
        curiosidades.append({"palavra": palavra, "de": origem, "quando": time.strftime("%Y-%m-%d %H:%M"), "status": "aberta"})
        self._salvar_sinapses(s)
        return True

    def _palavras_de_conteudo(self, texto: str) -> List[str]:
        return [w for w in tokenizar(texto or "") if _e_palavra(w) and len(w) > 4 and not w.isdigit()
                and not self._palavra_de_gramatica(w) and _normalizar(w) not in self._nomes_do_adam()]

    def _ja_explicada(self, palavra: str) -> bool:
        """Já existe um bloco que EXPLICA essa palavra ("O que é X?", "X é…")?"""
        f = alnulu_string(palavra)
        for b in self.blocos:
            formas = [alnulu_string(w) for w in tokenizar(str(b["entrada"].get("texto", ""))) if _e_palavra(w)]
            if f in formas and any(_normalizar(w) in ("que", "quem", "significa") for w in tokenizar(b["entrada"].get("texto", ""))):
                return True
            saida = (b["saidas"][0].get("textos") or [""])[0]
            if re.search(rf"\b{re.escape(palavra)}\s+(é|são|significa)\b", str(saida), re.IGNORECASE):
                return True
        return False

    _DEFINICAO = re.compile(r"^\s*(?:(?:a|o|as|os|um|uma)\s+)?([^\W\d_][\w \-]{1,40}?)\s+(é|são|significa|quer dizer)\s+(.{3,})$",
                            re.IGNORECASE)
    _SUJEITO_VAGO = {"isso", "isto", "aquilo", "tudo", "hoje", "aqui", "ai", "la", "nada", "ninguem", "alguem", "agora", "ontem", "amanha"}

    def _aprender_afirmacao(self, texto: str, reacao: str, estado: dict) -> Dict[str, object] | None:
        """Ela AFIRMOU algo ("Constelações são grupos de estrelas…"): ela está
        ensinando o que aquilo é. Ele entende assim, em vez de perguntar "o que
        eu respondo?" -- e propõe guardar como "O que são constelações?"."""
        m = self._DEFINICAO.match(texto.strip())
        if not m:
            return None
        sujeito = m.group(1).strip()
        palavras = [w for w in tokenizar(sujeito) if _e_palavra(w)]
        if not palavras or len(palavras) > 4 or self._palavra_de_gramatica(palavras[0]) or _normalizar(palavras[0]) in self._SUJEITO_VAGO:
            return None
        artigo = re.match(r"^\s*(a|o|as|os)\s", texto.strip(), re.IGNORECASE)
        verbo = "são" if m.group(2).lower() == "são" else "é"
        pergunta = f"O que {verbo} {(artigo.group(1).lower() + ' ') if artigo else ''}{sujeito}?"
        item_id = self.revisao_adicionar("bloco_novo", {"entrada": pergunta, "reacao": "", "resposta": f"{texto.strip()} {reacao}".strip()})
        item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
        return self._revisao_na_conversa(item, estado, self._fr("entendi_afirmacao", f"Ahh, então é isso que {verbo} {sujeito} ❤️ "
                                                                                     "Entendi como você me ensinando.",
                                                                verbo=verbo, sujeito=sujeito))

    def _palavra_que_insiste(self, candidatas: List[str]) -> str | None:
        """Conta quantas vezes cada palavra aparece no que ela ensina; devolve a
        primeira que já apareceu 2+ vezes e ainda não foi explicada."""
        if self._so_inferencia():
            return None
        s = self.carregar_sinapses()
        ouvidas = s.setdefault("ouvidas", {})
        freq = self._frequencia_das_formas()
        escolhida = None
        por_forma = {alnulu_string(w): w for w in reversed(candidatas)}  # "Estou" e "estou" são a MESMA palavra
        for f, w in por_forma.items():
            # só conta palavra que era NOVA pra ele quando apareceu (ou que já vinha sendo contada)
            if freq.get(f, 0) > 0 and f not in ouvidas:
                continue
            ouvidas[f] = ouvidas.get(f, 0) + 1
            if escolhida is None and ouvidas[f] >= 2 and not self._ja_explicada(w):
                escolhida = w
        self._salvar_sinapses(s)
        return escolhida

    # ---- APROXIMAÇÃO entre palavras, sem quebrar o INSEPA (Thaís, 2026-11-10: "está perfeito :3") ----
    #  1) pelo LUGAR que a palavra ocupa: duas frases de blocos da MESMA RAIZ que só diferem numa palavra
    #     (no mesmo lugar) -- "Noite é escura" / "Noite é preta". Aprendido só do corpus dela.
    #  2) sempre RELATIVA AO CONTEXTO (a raiz), nunca solta; emoções opostas não se aproximam.
    #  3) cosseno acha (as duas frases), Báskara confirma (pela reação) -- e só vira variação com o SIM dela.
    #  Nunca por vetor/embedding entre entradas.
    def medir_aproximacoes(self) -> List[dict]:
        import difflib
        chave_cache = self.assinatura_corpus()
        if getattr(self, "_aprox_cache", (None,))[0] == chave_cache:
            return self._aprox_cache[1]
        decididas = self.carregar_sinapses().get("aproximacoes", {})
        hoje = date.today().isoformat()
        achadas: Dict[str, dict] = {}
        blocos = [b for b in self.blocos if not _vazio(b["entrada"].get("contexto", ""))]
        # PRECAUÇÃO pra corpus grande (um livro = centenas de blocos): só compara blocos do MESMO contexto
        # (ou de contextos parecidos), nunca todos com todos
        por_ctx: Dict[str, List[dict]] = {}
        for b in blocos:
            por_ctx.setdefault(_normalizar(str(b["entrada"].get("contexto", ""))), []).append(b)
        ctxs = list(por_ctx)
        pares_de_grupo = [(c, c) for c in ctxs] + [(c1, c2) for i, c1 in enumerate(ctxs) for c2 in ctxs[i + 1:]
                                                    if similaridade_texto_cosseno(c1, c2) >= LIMIAR_COSSENO_TEXTO]
        candidatos_pares = []
        for c1, c2 in pares_de_grupo:
            g1, g2 = por_ctx[c1], por_ctx[c2]
            candidatos_pares += [(g1[i], g1[j]) for i in range(len(g1)) for j in range(i + 1, len(g1))] if c1 == c2 else \
                [(x, y) for x in g1 for y in g2]
        for a, b in candidatos_pares:
            if True:
                if not self.raiz_compativel_aproximacao(a, b):
                    continue
                for lado in ("entrada", "saida"):
                    la, lb = (a["entrada"], b["entrada"]) if lado == "entrada" else (a["saidas"][0], b["saidas"][0])
                    fa = la.get("texto", "") if lado == "entrada" else (la.get("textos") or [""])[0]
                    fb = lb.get("texto", "") if lado == "entrada" else (lb.get("textos") or [""])[0]
                    if _vazio(fa) or _vazio(fb):
                        continue
                    wa = [w for w in tokenizar(fa) if _e_palavra(w)]
                    wb = [w for w in tokenizar(fb) if _e_palavra(w)]
                    ops = difflib.SequenceMatcher(a=[alnulu_string(w) for w in wa], b=[alnulu_string(w) for w in wb]).get_opcodes()
                    trocas = [(i1, j1) for tag, i1, i2, j1, j2 in ops if tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1]
                    outras = [op for op in ops if op[0] not in ("equal", "replace")
                              and all(len(w) <= 2 for w in wa[op[1]:op[2]] + wb[op[3]:op[4]])]  # artigo a mais/a menos não conta
                    if len(trocas) != 1 or len([op for op in ops if op[0] != "equal"]) != 1 + len(outras):
                        continue
                    if similaridade_texto_cosseno(fa, fb) < LIMIAR_COSSENO_TEXTO * 0.8:   # cosseno ACHA (só uma palavra difere)
                        continue
                    ra, rb = str(la.get("reacao", "")).strip(), str(lb.get("reacao", "")).strip()
                    aceitas = [rb] + list(lb.get("Multivars_Reacao_Entrada" if lado == "entrada" else "Multivars_Reacao_Saida", []))
                    if not _vazio(ra) and confirmar_estrutura_baskara(ra, aceitas, "", "", "", "")["b"] <= 0:
                        continue                                                       # Báskara não CONFIRMA
                    if {self.rotulo_do_lado(a, lado), self.rotulo_do_lado(b, lado)} >= {"positivo", "negativo"}:
                        continue                                                       # emoções opostas não se aproximam
                    pa, pb = wa[trocas[0][0]], wb[trocas[0][1]]
                    ctx = str(a["entrada"].get("contexto", "")).strip()
                    k = "|".join([_normalizar(ctx)] + sorted([alnulu_string(pa), alnulu_string(pb)]))
                    dec = decididas.get(k, {})
                    if dec.get("status") in ("aceita", "recusada") or (dec.get("status") == "adiada" and dec.get("quando", "")[:10] == hoje):
                        continue
                    ach = achadas.setdefault(k, {"chave": k, "contexto": ctx, "lado": lado, "forca": 0, "pares": []})
                    ach["forca"] += 1  # sinapse: cada vez que aparecem no mesmo lugar, a ligação fica mais forte
                    ach["pares"].append({"bloco_a": a["bloco_id"], "palavra_a": pa, "frase_a": fa,
                                         "bloco_b": b["bloco_id"], "palavra_b": pb, "frase_b": fb})
        lista = sorted(achadas.values(), key=lambda x: -x["forca"])
        self._aprox_cache = (chave_cache, lista)
        return lista

    def raiz_compativel_aproximacao(self, a: dict, b: dict) -> bool:
        """Mesma raiz pra aproximar palavras: o mesmo contexto (ou semelhante pelo cosseno). O pensamento,
        se os dois tiverem, também precisa ser da mesma família (3 primeiros marcadores)."""
        ca, cb = str(a["entrada"].get("contexto", "")), str(b["entrada"].get("contexto", ""))
        if _vazio(ca) or _vazio(cb):
            return False
        if not (_normalizar(ca) == _normalizar(cb) or similaridade_texto_cosseno(ca, cb) >= LIMIAR_COSSENO_TEXTO):
            return False
        pa, pb = str(a["entrada"].get("pensamento_interno", "")), str(b["entrada"].get("pensamento_interno", ""))
        if not _vazio(pa) and not _vazio(pb):
            return len(set(self._primeiros_marcadores(pa)) & set(self._primeiros_marcadores(pb))) >= 2
        return True

    def _decidir_aproximacao(self, chave: str, status: str) -> None:
        s = self.carregar_sinapses()
        s.setdefault("aproximacoes", {})[chave] = {"status": status, "quando": time.strftime("%Y-%m-%d %H:%M")}
        self._salvar_sinapses(s)
        self._aprox_cache = (None, [])

    def perguntar_aproximacao(self, estado: dict) -> Dict[str, object] | None:
        """No "vamos revisar": ele conta a desconfiança dele, com a palavra DENTRO da frase dela."""
        aprox = self.medir_aproximacoes()
        if not aprox:
            return None
        a = aprox[0]
        p = a["pares"][0]
        estado["aproximacao_pendente"] = a
        t = self.persona.tratamento

        def ficha(bloco_id: int, frase: str) -> str:
            """Bloco, frase, contexto e pensamento -- pra ela saber EXATAMENTE do que se trata (Thaís, 2026-11-10)."""
            b = self.blocos[self.mapa_bloco[bloco_id]]
            lado = b["entrada"] if a["lado"] == "entrada" else b["saidas"][0]
            ctx, pens = lado.get("contexto", ""), lado.get("pensamento_interno", "")
            if a["lado"] == "saida":  # a resposta dele: mostra também a pergunta a que ela responde
                frase = f"{frase}  (resposta a “{b['entrada'].get('texto', '')}”)"
            return (f"- **Bloco {bloco_id}:** “{frase}”\n"
                    f"   contexto: {'“' + str(ctx).strip() + '”' if not _vazio(ctx) else 'ainda sem contexto'}\n"
                    f"   pensamento: {'“' + str(pens).strip() + '”' if not _vazio(pens) else 'ainda sem pensamento'}")

        outros = sorted({x["bloco_a"] for x in a["pares"][1:]} | {x["bloco_b"] for x in a["pares"][1:]})
        lista_outros = ", ".join(map(str, outros))
        repete = ("\n\n" + self._fg("aproximar_palavras", "repete", f"Isso se repete também nos blocos {lista_outros}.",
                                    blocos=lista_outros)) if outros else ""
        fichas = f"{ficha(p['bloco_a'], p['frase_a'])}\n{ficha(p['bloco_b'], p['frase_b'])}"
        return {"texto": self._fg("aproximar_palavras", "pergunta",
                                  f"{t.capitalize()}, reparei numa coisa: as palavras “{p['palavra_a']}” e “{p['palavra_b']}” "
                                  f"aparecem no mesmo lugar, na mesma raiz:\n\n{fichas}{repete}\n\n"
                                  f"Em “{p['frase_a']}”, “{p['palavra_b']}” poderia ser uma variação de “{p['palavra_a']}”? "
                                  "(Se quiser pensar com calma, é só dizer “depois”.)",
                                  palavra_a=p["palavra_a"], palavra_b=p["palavra_b"], fichas=fichas, repete=repete, frase_a=p["frase_a"]),
                "meta": f"aproximação · contexto “{a['contexto']}” · blocos {p['bloco_a']} e {p['bloco_b']} · "
                        f"cosseno achou + Báskara confirmou · força {a['forca']}", "interno": None}

    def _tratar_aproximacao(self, a: dict, norm: str, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        if re.search(r"\b(depois|outra hora|mais tarde|pula|pular|agora nao)\b", norm):
            self._decidir_aproximacao(a["chave"], "adiada")  # sem decidir: volta num outro dia
            return {"texto": self._fg("aproximar_palavras", "adiada", f"Tá bom, {t} ❤️ Guardo essa dúvida e te mostro outro dia."),
                    "meta": "aproximação adiada", "interno": None}
        lido = self._ler_sim_ou_nao(norm)
        if lido == "sim":
            for p in a["pares"]:  # vale pra palavra daqueles blocos (os dois lados da mesma raiz)
                self.adicionar_variacao_palavra(p["bloco_a"], a["lado"], p["palavra_a"], p["palavra_b"], estado)
                self.adicionar_variacao_palavra(p["bloco_b"], a["lado"], p["palavra_b"], p["palavra_a"], estado)
            self._decidir_aproximacao(a["chave"], "aceita")
            p = a["pares"][0]
            nos_blocos = ", ".join(sorted({str(x["bloco_a"]) for x in a["pares"]} | {str(x["bloco_b"]) for x in a["pares"]}))
            return {"texto": self._fg("aproximar_palavras", "aceita",
                                      f"Anotado ❤️ Agora “{p['palavra_a']}” e “{p['palavra_b']}” são variações uma da outra nesse "
                                      f"contexto -- nos blocos {nos_blocos}.", palavra_a=p["palavra_a"], palavra_b=p["palavra_b"],
                                      blocos=nos_blocos),
                    "meta": "variação da palavra registrada (com o sim dela)", "interno": None}
        if lido == "nao":
            self._decidir_aproximacao(a["chave"], "recusada")
            return {"texto": self._fg("aproximar_palavras", "recusada", f"Tudo bem, {t}. Então elas ficam diferentes -- não pergunto de novo."),
                    "meta": "aproximação recusada", "interno": None}
        return None

    def _marcar_curiosidade(self, palavra: str, status: str) -> None:
        s = self.carregar_sinapses()
        for c in s.get("curiosidades", []):
            if _normalizar(c["palavra"]) == _normalizar(palavra):
                c["status"] = status
        self._salvar_sinapses(s)

    def curiosidades_abertas(self) -> List[dict]:
        return [c for c in self.carregar_sinapses().get("curiosidades", []) if c.get("status") == "aberta"]

    def _revisao_concluir(self, item: dict, estado: dict) -> Dict[str, object]:
        t, d = self.persona.tratamento, item["dados"]
        sug = self.refletir(item)["sugestao"]
        rc = estado.get("revisao_em_conversa") or {}
        if item["tipo"] == "bloco_novo":
            como = d.get("decisao") or "bloco_novo"
            if como == "variacao":
                dados = {"bloco_id": sug.get("bloco_id"), "texto": d["entrada"], "reacao": d.get("reacao", "")}
            elif como == "completar_bloco":
                dados = {**d, "bloco_id": sug.get("bloco_id")}
            else:
                dados = dict(d)
                ctx, pens = self._proposta_de_raiz(d, sug)
                if ctx and rc.get("modo", "conversa") == "conversa":  # ela aceitou o que ele reconheceu
                    dados["contexto"] = ctx
                    if pens:
                        dados["pensamento"] = pens
        else:
            como, dados = item["tipo"], d
        # o que é novo pra ele tem que ser visto ANTES de guardar (depois já não é novo)
        novas = [w for w in self._palavras_novas(d.get("resposta") or d.get("valor") or "") if len(w) > 4] \
            if item["tipo"] in ("bloco_novo", "completar") and como != "variacao" else []
        resultado = self.revisao_aprovar(item["id"], dados, como, estado)
        estado["revisao_em_conversa"] = None
        texto = self._fr("guardado", f"Guardado, {t} ❤️ Agora isso faz parte do que eu sei.")
        if item["tipo"] == "trecho":  # livro: já emenda o próximo trecho, pra ela não precisar pedir de novo
            proximo = next((i for i in self.revisao_pendentes() if i["tipo"] == "trecho" and i["dados"].get("livro") == d.get("livro")), None)
            if proximo is not None:
                return self._revisao_na_conversa(proximo, estado, texto + " " + self._fr("proximo", "Próximo:"))
        # curiosidade LEVE e RARA (Thaís: "nada de estoico enjoado"): só quando uma palavra que
        # ninguém explicou ainda já apareceu mais de uma vez no que ela ensina -- sinal de que importa pra ela
        palavra = self._palavra_que_insiste(novas + [w for w in self._palavras_de_conteudo(d.get("resposta") or d.get("valor") or "")
                                                      if w not in novas])
        if palavra and self._guardar_curiosidade(palavra, d.get("entrada") or d.get("resposta") or d.get("valor") or ""):
            estado["curiosidade_aberta"] = palavra
            texto += " " + self._fr("curiosidade", f"“{palavra.capitalize()}” já apareceu mais de uma vez no que você me ensina -- "
                                                   "quando quiser, me conta mais sobre isso 🙂", palavra=palavra)
        else:
            # VARIAÇÕES (Thaís, 2026-11-11: "ele pode perguntar, de forma fluída, sobre as variações de palavras ou
            # frases, pra gente já ir testando o vars e multivars") -- uma pergunta só, e ela pode dizer que não
            novo = re.search(r"bloco (\d+)", str(resultado))
            if item["tipo"] == "bloco_novo" and como == "bloco_novo" and novo and int(novo.group(1)) in self.mapa_bloco \
                    and not _vazio(d.get("entrada", "")):
                b_novo = self.blocos[self.mapa_bloco[int(novo.group(1))]]
                estado["variacao_aberta"] = {"bloco_id": int(novo.group(1)), "etapa": "frase", "marcador": self._inicio_do_bloco(b_novo)}
                estado["variacoes_anotadas"] = None  # função nova: começa sem nada anotado
                texto += " " + self._fala("perguntar_variacao", "frase", f"Tem outro jeito de me dizerem “{str(d['entrada']).strip()}”?",
                                          entrada=str(d["entrada"]).strip())
        return {"texto": texto, "meta": f"revisão #{item['id']} aprovada · {resultado}", "interno": None}

    # 2026-12-15: a tabela de palavras _SEM_VARIACAO ("nao|nenhum|nada|so esse…") saiu -- era um atalho por fora do INSEPA.
    # O "não" de cada pergunta das variações agora é o BLOCO DE RESPOSTA NEGATIVA daquela pergunta (as palavras viraram
    # multivars dele, à vista, pra ela avaliar).
    # "bem pode ser ótimo", "no lugar de bem, ótimo", "troca bem por ótimo", "bem ou ótimo", "bem = ótimo"
    _TROCA_PALAVRA = (re.compile(r"^\s*(?:no\s+lugar\s+de|em\s+vez\s+de|ao\s+inv[eé]s\s+de)\s+[“\"']?(?P<p>[^\s,“”\"']+)[”\"']?\s*,?\s*"
                                 r"(?:pode\s+ser\s+|use\s+|diga\s+|fala\s+)?(?P<v>.+)$", re.IGNORECASE),
                      re.compile(r"^\s*troc\w*\s+[“\"']?(?P<p>[^\s,“”\"']+)[”\"']?\s+por\s+(?P<v>.+)$", re.IGNORECASE),
                      re.compile(r"^\s*[“\"']?(?P<p>[^\s,“”\"']+)[”\"']?\s+(?:pode\s+ser|tamb[eé]m\s+pode\s+ser|vira|=|->|ou)\s+(?P<v>.+)$",
                                 re.IGNORECASE))

    def _tratar_variacao_aberta(self, var: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        """Ele perguntou por outro jeito de dizer (multivar) ou outra palavra (var). Tudo com as palavras DELA."""
        t = self.persona.tratamento
        # 2026-12-15 (recado dela, Melhoria 03: "com o mapa palavra + marcador, deveria ser fácil encontrar o bloco"): o bloco
        # das variações é achado pela COORDENADA da chave dele (o começo da entrada), não pelo número do bloco
        b = self._bloco_pelo_marcador(var.get("marcador")) if var.get("marcador") else (
            self.blocos[self.mapa_bloco[var["bloco_id"]]] if var.get("bloco_id") in self.mapa_bloco else None)
        if b is None or eh_bloco_de_sistema(b):
            return None
        bid = b["bloco_id"]
        self._marcador_da_variacao = self._inicio_do_bloco(b)
        resposta = (b["saidas"][0].get("textos") or [""])[0]
        leitura = self._ler_sim_ou_nao(norm)
        if var["etapa"] == "salvar":  # ele perguntou "Salvo isso?"
            return self._tratar_salvar_variacoes(var, b, leitura, estado)
        if var["etapa"] == "reacao":
            return self._tratar_variacao_da_reacao(var, b, prompt, norm, leitura, estado)
        if var["etapa"] in ("palavra_confirmar", "palavra_qual"):
            return self._confirmar_var_de_palavra(var, b, prompt, norm, leitura, estado)
        if var["etapa"] == "qualquer":
            # recado dela (14/11): "Quando se trata de variações da palavra ele fica perdido e não adiciona a palavra como vars
            # em seus blocos". Ela pode dar só a palavra ("Oiie", "sim, Oiie") ou dizer "Oiie também é Olá".
            r_var = self._variacao_de_palavra_solta(b, prompt, norm, leitura, estado)
            if r_var is not None:
                return r_var
            # depois da chave 100%: ela pode dizer a frase inteira de outro jeito (multivar) ou só a palavra (var).
            # Só conta como variação o que ela DISSE como variação -- o resto é conversa seguindo (a pergunta sai de cena).
            if len(norm.split()) <= 3 and (leitura == "nao") and "isso" not in norm.split():
                return self._perguntar_variacao_da_reacao(b, estado)  # o texto não tem variação: e a reação?
            if self._so_sinais_de_emocao(prompt):  # ela já mandou outra forma da EMOÇÃO (^-^, *Alegria gentil*): variação da reação
                return self._tratar_variacao_da_reacao({"bloco_id": bid, "etapa": "reacao", "de_chave": True}, b, prompt, norm,
                                                       leitura, estado)
            if leitura == "sim" and len(norm.split()) <= 2:
                estado["variacao_aberta"] = var
                return {"texto": self._fg("perguntar_variacao", "qual_frase", f"Qual, {t}? Pode me dizer a frase inteira, ou “no lugar de X, Y”."),
                        "meta": None, "interno": None}
            if any(rx.match(prompt.strip()) for rx in self._TROCA_PALAVRA):
                var = {"bloco_id": bid, "etapa": "palavra", "de_chave": True}  # só uma palavra que muda (var) -- na expressão DELA
            elif re.match(r"^\s*(?:sim|tem|pode\s+ser|tamb[eé]m|d[aá]\s+pra\s+dizer)\b", norm) or re.match(r"^\s*[“\"']", prompt):
                var = {"bloco_id": bid, "etapa": "frase", "de_chave": True}    # a frase inteira de outro jeito (multivar)
            else:
                return None
        if var["etapa"] == "frase":
            if var.get("de_chave") and (leitura == "nao"):
                return self._perguntar_variacao_da_reacao(b, estado)
            if leitura == "nao":
                estado["variacao_aberta"] = {"bloco_id": bid, "etapa": "palavra"}
                return {"texto": self._fala("perguntar_variacao", "palavra",
                                            f"Tudo bem ❤️ E na minha resposta, “{resposta}”, tem alguma palavra que pode variar?", resposta=resposta),
                        "meta": "variação da frase: nenhuma · perguntei das palavras", "interno": None}
            if leitura == "sim" and len(norm.split()) <= 2:
                estado["variacao_aberta"] = var
                return {"texto": self._fg("perguntar_variacao", "qual", f"Qual, {t}?"), "meta": None, "interno": None}
            # "Tem sim é: OOOOI ADÃOOO :3" -> a frase é "OOOOI ADÃOOO" e a reação ":3" (o "é:" é só o jeito dela de apresentar)
            frase = re.sub(r"^\s*(?:sim[,.!:]?\s*|tem[,.!:]?\s*|pode\s+ser\s*:?\s*|tamb[eé]m\s*:?\s*|[ée]\s*:\s*)+", "", prompt.strip(),
                           flags=re.IGNORECASE)
            frase = frase.strip().strip("“”\"'").strip()
            if not _normalizar(frase):
                return None
            texto_f, reacao_f = self.separar_reacao(frase)  # a emoção no fim da frase vira a reação sozinha
            texto_f = texto_f.strip().strip("“”\"'").strip()
            novo_mv = self.registrar_variacao(bid, texto_f, reacao_f, estado)  # multivar EXATO: ela mesma disse
            self.model = None
            estado["variacao_aberta"] = ({"bloco_id": bid, "etapa": "qualquer", "de_chave": True} if var.get("de_chave")
                                         else {"bloco_id": bid, "etapa": "frase"})
            if not novo_mv:  # 2026-12-16: o bloco (ou o que já foi anotado) já tinha essa -- não finge que anotou
                return {"texto": self._fg("perguntar_variacao", "ja_tinha", "Essa eu já tinha guardado ❤️ Mais alguma?"),
                        "meta": f"multivar que o bloco {bid} já tinha", "interno": None}
            return {"texto": self._fg("perguntar_variacao", "frase_guardada",
                                      f"Anotei ❤️ “{texto_f}” {reacao_f} também é um jeito de me dizerem isso. Mais algum?",
                                      frase_dela=texto_f, reacao=reacao_f),
                    "meta": f"multivar da entrada do bloco {bid} (palavras dela)", "interno": None}
        # etapa "palavra"
        if leitura == "nao":
            if var.get("de_chave"):
                return self._perguntar_variacao_da_reacao(b, estado)
            return self._fim_das_variacoes(b, estado)
        if leitura == "sim" and len(norm.split()) <= 2:
            estado["variacao_aberta"] = var
            return {"texto": self._fg("perguntar_variacao", "qual_palavra", "Qual palavra, e o que pode entrar no lugar dela?"),
                    "meta": None, "interno": None}
        m = next((rx.match(prompt.strip()) for rx in self._TROCA_PALAVRA if rx.match(prompt.strip())), None)
        if not m:
            return None
        palavra = m.group("p")
        variacoes = [v.strip().strip("“”\"'.!").strip() for v in re.split(r",|\bou\b|\be\b", m.group("v")) if _normalizar(v)]
        lados = [("saida", resposta), ("entrada", b["entrada"].get("texto", ""))]
        if var.get("de_chave"):  # a variação veio depois da chave: é da expressão dela (a entrada) primeiro
            lados.reverse()
        lado = next((l for l, frase in lados if _normalizar(palavra) in _normalizar(frase).split()), None)
        if lado is None:
            estado["variacao_aberta"] = var
            return {"texto": self._fg("perguntar_variacao", "palavra_nao_achada", f"Não achei “{palavra}” nessa frase, {t}… qual palavra é?",
                                      palavra=palavra), "meta": None, "interno": None}
        frase_lado = resposta if lado == "saida" else b["entrada"].get("texto", "")
        original = next(w for w in re.findall(r"\w+", frase_lado) if _normalizar(w) == _normalizar(palavra))
        guardadas = [v for v in variacoes if self.adicionar_variacao_palavra(bid, lado, original, v, estado)]
        estado["variacao_aberta"] = ({"bloco_id": bid, "etapa": "qualquer", "de_chave": True} if var.get("de_chave")
                                     else {"bloco_id": bid, "etapa": "palavra"})
        if not guardadas:
            return {"texto": self._fg("perguntar_variacao", "ja_tinha", "Essa eu já tinha guardado ❤️ Mais alguma?"), "meta": None, "interno": None}
        lista_v = " ou ".join(f"“{v}”" for v in guardadas)
        return {"texto": self._fg("perguntar_variacao", "palavras_guardadas", f"Anotei ❤️ “{original}” pode virar {lista_v}. Mais alguma?",
                                  original=original, variacoes=lista_v),
                "meta": f"var no bloco {bid} ({'resposta' if lado == 'saida' else 'entrada'}) · palavras dela", "interno": None}

    # ---- variação de PALAVRA dita do jeito dela (recado de 14/11) -----------------------------------------------------
    _PAR_DE_PALAVRAS = re.compile(r"^\s*[“\"']?(?P<a>[^\s“”\"',.!?]+)[”\"']?\s+(?:tamb[eé]m\s+)?(?:[ée]|pode\s+ser|vira|=|[ée]\s+o\s+mesmo\s+que)"
                                  r"\s+[“\"']?(?P<b>[^\s“”\"',.!?]+)[”\"']?\s*[.!]?\s*$", re.IGNORECASE)

    def _salvar_var_de_palavra(self, bid: int, original: str, variacao: str, estado: dict) -> Dict[str, object]:
        guardou = self.adicionar_variacao_palavra(bid, "entrada", original, variacao, estado)
        estado["variacao_aberta"] = {"bloco_id": bid, "etapa": "qualquer", "de_chave": True}
        if not guardou:
            return {"texto": self._fg("perguntar_variacao", "ja_tinha", "Essa eu já tinha guardado ❤️ Mais alguma?"), "meta": None, "interno": None}
        return {"texto": self._fala("perguntar_variacao", "palavra_guardada",
                                    f"Anotei ❤️ “{original}” pode virar “{variacao}”. Mais alguma?", original=original, variacao=variacao),
                "meta": f"var no bloco {bid} (entrada) · palavras dela", "interno": None}

    def _variacao_de_palavra_solta(self, b: dict, prompt: str, norm: str, leitura: str | None, estado: dict) -> Dict[str, object] | None:
        """Depois da chave 100%, ela dá a variação de UMA palavra do jeito dela: só a palavra ("Oiie", "sim, Oiie") ou
        "Oiie também é Olá" / "Olá é Oiie". A palavra original é sempre uma da expressão DELA (a entrada do bloco)."""
        bid = b["bloco_id"]
        palavras = [w for w in tokenizar(b["entrada"].get("texto", "")) if _e_palavra(w)]
        acha = lambda w: next((p for p in palavras if _normalizar(p) == _normalizar(w)), None)
        # 2026-12-16: o sinal dela (":3", "^^") é o humor dela, não uma palavra -- "Sim :3" não é "3" no lugar de nada
        # (sai ANTES do "sim", senão os dois-pontos do ":3" iam embora junto com ele e sobrava o "3")
        sem_sinal = separar_sinais_de_emocao(prompt.strip())[0].strip()
        resto = re.sub(r"^\s*(?:(?:sim|tem|pode\s+ser|tamb[eé]m)\b[\s,.:!-]*|[ée]\s*:\s*)+", "", sem_sinal, flags=re.IGNORECASE).strip()
        m = self._PAR_DE_PALAVRAS.match(resto)
        if m:  # "Oiie também é Olá" (ou "Olá é Oiie"): a que está na expressão dela é a original
            a, c = m.group("a"), m.group("b")
            if acha(c) and not acha(a):
                return self._salvar_var_de_palavra(bid, acha(c), a, estado)
            if acha(a) and not acha(c):
                return self._salvar_var_de_palavra(bid, acha(a), c, estado)
        so = [w for w in tokenizar(resto) if _e_palavra(w)]
        if len(so) != 1 or len(tokenizar(resto)) > 2 or acha(so[0]) or self._ler_sim_ou_nao(_normalizar(resto)) is not None:
            return None
        nova = so[0]
        if len(palavras) == 1:  # a expressão tem uma palavra só: é a var dela
            return self._salvar_var_de_palavra(bid, palavras[0], nova, estado)
        t = self.persona.tratamento
        mesma_letra = [p for p in palavras if _normalizar(p)[:1] == _normalizar(nova)[:1]]
        if len(mesma_letra) == 1:  # o palpite dele -- e ele confere antes de guardar
            estado["variacao_aberta"] = {"bloco_id": bid, "etapa": "palavra_confirmar", "de_chave": True,
                                         "original": mesma_letra[0], "variacao": nova}
            return {"texto": self._fg("perguntar_variacao", "nova_no_lugar", f"“{nova}” entra no lugar de “{mesma_letra[0]}”, {t}?",
                                      nova=nova, original=mesma_letra[0]), "meta": "var de palavra: conferindo o lugar dela",
                    "interno": None}
        estado["variacao_aberta"] = {"bloco_id": bid, "etapa": "palavra_qual", "de_chave": True, "variacao": nova}
        opcoes = " ou ".join(f"“{p}”" for p in palavras)
        return {"texto": self._fg("perguntar_variacao", "qual_lugar", f"“{nova}” entra no lugar de qual palavra, {t}? {opcoes}?",
                                  nova=nova, opcoes=opcoes),
                "meta": "var de palavra: perguntando o lugar dela", "interno": None}

    def _confirmar_var_de_palavra(self, var: dict, b: dict, prompt: str, norm: str, leitura: str | None,
                                  estado: dict) -> Dict[str, object] | None:
        bid = b["bloco_id"]
        palavras = [w for w in tokenizar(b["entrada"].get("texto", "")) if _e_palavra(w)]
        if var["etapa"] == "palavra_confirmar":
            if leitura == "sim":
                return self._salvar_var_de_palavra(bid, var["original"], var["variacao"], estado)
            if leitura == "nao":
                estado["variacao_aberta"] = {**var, "etapa": "palavra_qual"}
                opcoes = " ou ".join(f"“{p}”" for p in palavras)
                return {"texto": self._fg("perguntar_variacao", "no_lugar_de_qual", f"No lugar de qual, então? {opcoes}?", opcoes=opcoes),
                        "meta": None, "interno": None}
        escolhida = next((p for p in palavras if _normalizar(p) in _normalizar(prompt).split()), None)
        if escolhida:
            return self._salvar_var_de_palavra(bid, escolhida, var["variacao"], estado)
        return None  # ela seguiu a conversa: a pergunta sai de cena

    # ---- variação da REAÇÃO (Thaís, 2026-11-17): a chave é Texto + Reação; a reação também tem var e multivar --------
    #   original 😊 -> var ^-^ (outra carinha/emoji) -> multivar *Alegria gentil* (emoção escrita). Sempre DEPOIS do texto,
    #   no jeito que ela escreve. Contexto e pensamento ficam em aberto pra revisão.
    @staticmethod
    def _so_sinais_de_emocao(prompt: str) -> List[str]:
        """Os sinais de emoção da mensagem, quando ela é SÓ isso (tirando um "sim,"/"tem:" na frente)."""
        resto = re.sub(r"^\s*(?:(?:sim|tem|pode\s+ser|tamb[eé]m)\b[\s,.:!-]*|[ée]\s*:\s*)+", "", prompt.strip(), flags=re.IGNORECASE)
        limpo, sinais = separar_sinais_de_emocao(resto)
        return sinais if sinais and not _normalizar(re.sub(r"\b(ou|e)\b", " ", limpo, flags=re.IGNORECASE)) else []

    # ---- "SALVO ISSO?" (Thaís, 2026-12-16: "'Combinado' parece que acaba ali mas sem um ponto final. ele deveria ter uma
    # subfunção tipo o bloco de função já está ativo? ele pode perguntar 'salvo isso?'" -- "É isso mesmo") ---------------
    #   durante a função ele ANOTA (numa cópia do bloco, presa à coordenada da chave); no fim mostra o que anotou e pergunta.
    #   O sim dela (bloco de resposta positiva) salva tudo no próprio bloco; o não (negativa) descarta tudo.
    _CAMPOS_DAS_VARIACOES = (("entrada", ("Multivars_Texto_Entrada", "Vars_Texto_Entrada", "Multivars_Reacao_Entrada",
                                          "Vars_Reacao_Entrada")), ("saida", ("Vars_Texto_Saida",)))

    @staticmethod
    def _lado_do_bloco(b: dict, lado: str) -> dict:
        return b["entrada"] if lado == "entrada" else b["saidas"][0]

    def _variacoes_novas(self, anotado: dict, real: dict) -> Dict[str, object]:
        """O que a cópia anotada tem a mais que o bloco de verdade: {campo: [novas]} (listas) ou {campo: {palavra: [novas]}}."""
        novas = {}
        for lado, campos in self._CAMPOS_DAS_VARIACOES:
            de, para = self._lado_do_bloco(anotado, lado), self._lado_do_bloco(real, lado)
            for k in campos:
                v_de, v_para = de.get(k) or ([] if "Multivars" in k or "Reacao" in k else {}), para.get(k)
                if isinstance(v_de, dict):
                    v_para = v_para or {}
                    d = {p: [x for x in vs if x not in (v_para.get(p) or [])] for p, vs in v_de.items()}
                    d = {p: vs for p, vs in d.items() if vs}
                    if d:
                        novas[k] = d
                else:
                    lst = [x for x in v_de if x not in (v_para or [])]
                    if lst:
                        novas[k] = lst
        return novas

    def _resumo_das_anotadas(self, novas: Dict[str, object]) -> str:
        """As variações anotadas, com as palavras dela, numa linha só (o [variacoes] do "Salvo isso?")."""
        itens = [f"“{x}”" for x in novas.get("Multivars_Texto_Entrada", [])]
        for k in ("Vars_Texto_Entrada", "Vars_Texto_Saida"):
            itens += [f"“{p}” pode virar " + " ou ".join(f"“{v}”" for v in vs) for p, vs in (novas.get(k) or {}).items()]
        reacoes = list(novas.get("Multivars_Reacao_Entrada", [])) + list(novas.get("Vars_Reacao_Entrada", []))
        if reacoes:
            itens.append(("a reação " if len(reacoes) == 1 else "as reações ") + " e ".join(f"“{x}”" for x in reacoes))
        return ", ".join(itens)

    def _fim_das_variacoes(self, b: dict, estado: dict) -> Dict[str, object]:
        """Acabaram as perguntas: com variação anotada ele pergunta se salva; sem nenhuma, é só "Combinado"."""
        t = self.persona.tratamento
        an = estado.get("variacoes_anotadas")
        novas = self._variacoes_novas(an["bloco"], b) if an and an.get("bloco_id") == b["bloco_id"] else {}
        if novas:
            lista = self._resumo_das_anotadas(novas)
            estado["variacao_aberta"] = {"bloco_id": b["bloco_id"], "etapa": "salvar", "de_chave": True, "marcador": an["marcador"]}
            return {"texto": self._fala("perguntar_variacao", "salvar", f"Então fica assim: {lista}. Salvo isso?", variacoes=lista),
                    "meta": f"variações anotadas pro bloco {b['bloco_id']} · perguntei se salvo", "interno": None}
        estado.pop("variacoes_anotadas", None)
        # 2026-12-16 (Thaís: "ele pode responder 'ok sem variações então' com um emoji de bom humor, pois assim fica mais claro
        # que ele pode prosseguir ou parar ali ^^") -- o texto mora nos blocos da fala "fim"; este é só a rede de segurança
        return {"texto": self._fala("perguntar_variacao", "fim", "Ok sem variações então 😊"), "meta": "variações: nenhuma",
                "interno": None}

    def _tratar_salvar_variacoes(self, var: dict, b: dict, leitura: str | None, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        an = estado.get("variacoes_anotadas")
        if leitura == "sim" and an and an.get("bloco_id") == b["bloco_id"]:
            novas = self._variacoes_novas(an["bloco"], b)
            estado.pop("variacoes_anotadas", None)
            self._anotando_variacoes = False  # agora é de verdade: grava no próprio bloco (um documento só)

            def mudar(bloco: dict) -> bool:
                mudou = False
                for lado, campos in self._CAMPOS_DAS_VARIACOES:
                    alvo = self._lado_do_bloco(bloco, lado)
                    for k in campos:
                        if k not in novas:
                            continue
                        if isinstance(novas[k], dict):
                            d = alvo.setdefault(k, {}) or {}
                            alvo[k] = d
                            for p, vs in novas[k].items():
                                for v in vs:
                                    if v not in d.setdefault(p, []):
                                        d[p].append(v)
                                        mudou = True
                        else:
                            lst = alvo.setdefault(k, []) or []
                            alvo[k] = lst
                            for v in novas[k]:
                                if v not in lst:
                                    lst.append(v)
                                    mudou = True
                return mudou
            self._guardar_variacao_no_bloco(b["bloco_id"], mudar, estado)
            self.model = None
            return {"texto": self._fala("perguntar_variacao", "salvas", f"Salvei, {t} ❤️"),
                    "meta": f"variações salvas no bloco {b['bloco_id']} (com o sim dela): {self._resumo_das_anotadas(novas)}",
                    "interno": None}
        if leitura == "nao":
            estado.pop("variacoes_anotadas", None)
            return {"texto": self._fala("perguntar_variacao", "descartadas", f"Tudo bem, {t}. Não salvei nada."),
                    "meta": "variações anotadas descartadas (o não dela)", "interno": None}
        estado["variacao_aberta"] = var  # a função segue ativa até ela responder o "Salvo isso?"
        return None

    def _perguntar_variacao_da_reacao(self, b: dict, estado: dict) -> Dict[str, object]:
        t = self.persona.tratamento
        reacao = str(b["entrada"].get("reacao", "") or "").strip()
        if _vazio(reacao):  # chave sem reação: não há o que variar
            return self._fim_das_variacoes(b, estado)
        estado["variacao_aberta"] = {"bloco_id": b["bloco_id"], "etapa": "reacao", "de_chave": True}
        return {"texto": self._fala("perguntar_variacao", "reacao",
                                    f"Tudo bem ❤️ E a sua reação, “{reacao}”, tem outro jeito de vir depois do texto? Pode ser outra "
                                    "carinha ou emoji, ou escrita, tipo *Alegria gentil*.", reacao=reacao),
                "meta": "variação do texto: por enquanto é isso · perguntei da reação", "interno": None}

    def adicionar_variacao_reacao(self, bloco_id: int, valor: str, estado: dict) -> str | None:
        """Guarda outra forma da REAÇÃO do bloco: emoção escrita (*Alegria gentil*) vira MULTIVAR; carinha/emoji (^-^) vira
        VAR. Devolve "multivar"/"var", ou None se essa forma já era dele."""
        valor = valor.strip()
        tipo = "multivar" if _EMOCAO_ESCRITA.fullmatch(valor) else "var"

        def mudar(bloco: dict) -> str | None:
            e = bloco["entrada"]
            ja = {chave_da_reacao(x) for x in [e.get("reacao", "")] + list(e.get("Multivars_Reacao_Entrada", []) or [])
                  + list(e.get("Vars_Reacao_Entrada", []) or [])}
            if chave_da_reacao(valor) in ja:
                return None
            e.setdefault("Multivars_Reacao_Entrada" if tipo == "multivar" else "Vars_Reacao_Entrada", []).append(valor)
            return tipo
        return self._guardar_variacao_no_bloco(bloco_id, mudar, estado)

    def _tratar_variacao_da_reacao(self, var: dict, b: dict, prompt: str, norm: str, leitura: str | None,
                                   estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        bid = b["bloco_id"]
        if len(norm.split()) <= 3 and (leitura == "nao") and not self._so_sinais_de_emocao(prompt):
            return self._fim_das_variacoes(b, estado)
        if leitura == "sim" and len(norm.split()) <= 2 and not self._so_sinais_de_emocao(prompt):
            estado["variacao_aberta"] = var
            return {"texto": self._fg("perguntar_variacao", "qual_reacao", f"Qual, {t}? Pode mandar a carinha, o emoji ou a emoção escrita."),
                    "meta": None, "interno": None}
        sinais = self._so_sinais_de_emocao(prompt)
        if not sinais:
            return None  # não era uma reação: a conversa segue
        guardadas = [(s, tipo) for s in sinais if (tipo := self.adicionar_variacao_reacao(bid, s, estado))]
        estado["variacao_aberta"] = {"bloco_id": bid, "etapa": "reacao", "de_chave": True}
        if not guardadas:
            return {"texto": self._fg("perguntar_variacao", "ja_conhecia_reacao", "Essa eu já conhecia ❤️ Mais alguma?"), "meta": None, "interno": None}
        nomes = " e ".join(f"“{s}” ({'multivar' if tipo == 'multivar' else 'var'})" for s, tipo in guardadas)
        return {"texto": self._fala("perguntar_variacao", "reacao_guardada",
                                    f"Anotei ❤️ {nomes} também abre essa chave, depois do texto. Mais alguma?", reacoes=nomes),
                "meta": f"variação da reação do bloco {bid} · palavras dela", "interno": None}

    def _conversar_revisao(self, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        rc = estado.get("revisao_em_conversa")
        item = next((i for i in self.revisao_pendentes() if i["id"] == rc["id"]), None) if rc else None
        if item is None:
            estado["revisao_em_conversa"] = None
            return None
        t, etapa = self.persona.tratamento, rc["etapa"]
        forcada = estado.get("_forcar_intencao")
        intencao = forcada or self.ler_intencao(prompt)["intencao"]
        if intencao == "desfazer" or (not forcada and any(p in norm for p in self._QUER_DESCARTAR)):
            self.revisao_descartar(item["id"])
            estado["revisao_em_conversa"] = None
            return {"texto": self._fr("descartado", f"Tudo bem, {t}, não guardei. Fica só no meu histórico, nunca no que eu sei."),
                    "meta": None, "interno": None}
        # correção direta, em qualquer momento: "o contexto é…", "a resposta é…"
        campos = self._ler_campos_ditos(prompt)
        if campos and item["tipo"] in ("bloco_novo", "trecho"):
            if item["tipo"] == "trecho" and set(campos) != {"contexto"}:
                return {"texto": self._fr("trecho_so_contexto", f"Num trecho de livro eu guardo só o texto e, se você quiser, o "
                                                                f"contexto, {t}. O resto a gente completa depois, no bloco."),
                        "meta": f"revisão #{item['id']}", "interno": None}
            reacao_resp = campos.pop("reacao_resposta", None)
            if reacao_resp:
                base = campos.get("resposta") or self.separar_reacao(item["dados"].get("resposta", ""))[0]
                base_txt, base_rea = self.separar_reacao(base)
                campos["resposta"] = f"{base_txt} {reacao_resp}".strip()
            item = self._revisao_atualizar(item["id"], campos)
            return self._revisao_na_conversa(item, estado, self._fr("anotei_correcao", f"Anotei, {t}."), refletir=False)
        if item["tipo"] == "trecho" and (intencao == "guardar" or self._ler_sim_ou_nao(norm) == "sim") and "todos" in norm.split():
            n = self.revisao_aprovar_trechos(item["dados"].get("livro", ""), estado)
            estado["revisao_em_conversa"] = None
            livro = item["dados"].get("livro", "")
            return {"texto": self._fr("trechos_guardados", f"Guardei os {n} trechos do “{livro}”, {t} ❤️ Entraram como parágrafos "
                                                           "puros: quando quiser, a gente completa reação, contexto e o resto, um por um.",
                                      total=n, livro=livro),
                    "meta": f"{n} trechos aprovados", "interno": None}
        if intencao == "guardar" or any(p in norm for p in self._QUER_GUARDAR):
            return self._revisao_concluir(item, estado)
        leitura = self._ler_sim_ou_nao(norm)
        sug = self.refletir(item)["sugestao"]
        if etapa in ("variacao?", "completar_bloco?"):
            if leitura == "sim":
                item = self._revisao_atualizar(item["id"], {"decisao": etapa.rstrip("?")})
                if etapa == "variacao?":
                    return self._revisao_concluir(item, estado)
                return self._revisao_na_conversa(item, estado, self._fr("combinado", f"Combinado, {t}."), refletir=False)
            if leitura == "nao" or "novo" in norm:
                item = self._revisao_atualizar(item["id"], {"decisao": "bloco_novo"})
                return self._revisao_na_conversa(item, estado, self._fr("algo_novo", f"Entendi, {t}: é algo novo."), refletir=False)
        elif etapa == "contexto_sugerido":
            if leitura == "sim":
                item = self._revisao_atualizar(item["id"], {"contexto": sug.get("contexto", "")})
                return self._revisao_na_conversa(item, estado, self._fr("reconheci", "Que bom que reconheci!"), refletir=False)
            if leitura == "nao":
                item = self._revisao_atualizar(item["id"], {"recusou_contexto_sugerido": True})
                return self._revisao_na_conversa(item, estado, self._fr("errei_contexto", "Ah, então errei o contexto."), refletir=False)
            item = self._revisao_atualizar(item["id"], {"contexto": prompt.strip()})
            return self._revisao_na_conversa(item, estado, self._fr("anotei_contexto", "Anotei o contexto."), refletir=False)
        elif etapa in ("contexto", "pensamento", "contexto_saida") and leitura in ("sim", "nao"):
            # pedi um conteúdo e veio só "sim"/"não": isso não é um contexto, é resposta solta
            nome = {"contexto": "o contexto", "pensamento": "o pensamento", "contexto_saida": "o contexto da minha resposta"}[etapa]
            return {"texto": self._fr("preciso_das_palavras", f"Hm, {t}, eu preciso que você me diga {nome} com as suas palavras -- "
                                                              "ou “pode guardar” pra guardar assim mesmo, ou que eu deixe pra lá.",
                                      o_que=nome),
                    "meta": f"revisão #{item['id']}", "interno": None}
        elif etapa == "contexto":
            item = self._revisao_atualizar(item["id"], {"contexto": prompt.strip()})
            return self._revisao_na_conversa(item, estado, self._fr("anotei_contexto", "Anotei o contexto."), refletir=False)
        elif etapa == "pensamento_sugerido":
            if leitura == "sim":
                item = self._revisao_atualizar(item["id"], {"pensamento": sug.get("pensamento", "")})
                return self._revisao_na_conversa(item, estado, "", refletir=False)
            if leitura == "nao":
                item = self._revisao_atualizar(item["id"], {"recusou_pensamento_sugerido": True})
                return self._revisao_na_conversa(item, estado, "", refletir=False)
            item = self._revisao_atualizar(item["id"], {"pensamento": prompt.strip()})
            return self._revisao_na_conversa(item, estado, self._fr("anotei_pensamento", "Anotei o pensamento."), refletir=False)
        elif etapa == "pensamento":
            item = self._revisao_atualizar(item["id"], {"pensamento": prompt.strip()})
            return self._revisao_na_conversa(item, estado, self._fr("anotei_pensamento", "Anotei o pensamento."), refletir=False)
        elif etapa == "contexto_saida":
            item = self._revisao_atualizar(item["id"], {"contexto_saida": prompt.strip()})
            return self._revisao_na_conversa(item, estado, self._fr("anotei", "Anotei."), refletir=False)
        elif etapa == "confirmar":
            if leitura == "sim":
                return self._revisao_concluir(item, estado)
            if leitura == "nao" and item["tipo"] == "trecho":  # esse trecho não entra; segue pro próximo
                self.revisao_descartar(item["id"])
                estado["revisao_em_conversa"] = None
                proximo = next((i for i in self.revisao_pendentes() if i["tipo"] == "trecho"
                                and i["dados"].get("livro") == item["dados"].get("livro")), None)
                if proximo is not None:
                    return self._revisao_na_conversa(proximo, estado, self._fr("trecho_fora_proximo",
                                                                               f"Tudo bem, {t}, esse fica de fora. Próximo:"))
                return {"texto": self._fr("trecho_fora_ultimo", f"Tudo bem, {t}, esse fica de fora. Era o último trecho desse livro."),
                        "meta": None, "interno": None}
            if leitura == "nao":
                estado["revisao_em_conversa"] = {"id": item["id"], "etapa": "ajuste"}
                return {"texto": self._fr("o_que_mudo", f"O que eu mudo, {t}? Pode me dizer “a resposta é…”, “o contexto é…” ou "
                                                        "“o pensamento é…” -- ou que eu deixe pra lá."),
                        "meta": f"revisão #{item['id']}", "interno": None}
            if item["tipo"] == "completar":  # ela reescreveu o valor
                item = self._revisao_atualizar(item["id"], {"valor": prompt.strip()})
                return self._revisao_na_conversa(item, estado, self._fr("anotei", "Anotei."), refletir=False)
            # não deu pra saber se é sim ou não: pergunta de novo, sem largar a revisão
            return {"texto": self._fr("nao_entendi_guardo", f"Não entendi bem, {t} -- guardo assim? Se quiser mudar algo, me diz "
                                                            "“a resposta é…”, “o contexto é…” ou “o pensamento é…”; ou que eu deixe pra lá."),
                    "meta": f"revisão #{item['id']}", "interno": None}
        elif etapa == "ajuste":
            return {"texto": self._fr("nao_entendi_mudar", f"Não entendi o que mudar, {t}. Me diz “a resposta é…”, “o contexto é…” "
                                                           "ou “o pensamento é…” -- ou que eu deixe pra lá."),
                    "meta": f"revisão #{item['id']}", "interno": None}
        # não deu pra ler: o item fica guardado pra depois e a conversa segue
        estado["revisao_em_conversa"] = None
        return None

    # ---- diálogo principal -------------------------------------------------
    def _sem_ideia(self, ensino: dict, meta: str | None = None) -> Dict[str, object]:
        t = self.persona.tratamento
        return {"texto": self._fg("pedir_ensino", "isso_e_novo", f"{t.capitalize()}, isso é novo pra mim -- ainda não sei o que significa. "
                                                                 "Pode me ensinar o que eu devo responder?"),
                "meta": meta, "interno": None, "ensino": ensino}

    @staticmethod
    def _o_que_difere(dela: str, chave: str) -> str:
        """Diz EXATAMENTE o que separa a fala dela da chave (nunca um vago "ordem ou pontuação"): a pontuação que sobrou
        ou faltou, ou a ordem das palavras."""
        toks = lambda s: [t for parte in dividir_travessao(s or "") for t in tokenizar(parte)]
        a, b = toks(dela), toks(chave)
        palavras = lambda ts: [alnulu_string(t) for t in ts if _e_palavra(t)]
        if palavras(a) != palavras(b):
            return "a ordem das palavras é outra"
        pont = lambda ts: [t for t in ts if not _e_palavra(t)]
        sobrou, faltou = list(pont(a)), []
        for p in pont(b):
            if p in sobrou:
                sobrou.remove(p)
            else:
                faltou.append(p)
        partes = []
        if sobrou:
            partes.append("você escreveu " + " e ".join(f"“{p}”" for p in sobrou) + " que a chave não tem")
        if faltou:
            partes.append("a chave tem " + " e ".join(f"“{p}”" for p in faltou) + " que não veio")
        return "; ".join(partes) if partes else "a pontuação está em outro lugar"

    def _variante_da_reacao(self, reacao: str, bloco: dict | None = None) -> str:
        """A emoção dela trocada por um SINÔNIMO dela, como as variações do tratamento: se a reação pertence à família
        registrada NO BLOCO DA FRASE (a reação original + as vars + as multivars, ex.: 😢 · :( · T_T), ele usa outra da família
        (variando a cada vez); emoção escrita sai entre *asteriscos*. Fora da família do bloco, a emoção dela como veio.
        2026-11-26 (Thaís: "Ele não pode pegar variações de outros blocos. Se não vai falar coisa errada com um sorriso")."""
        alvo = chave_da_reacao(reacao)
        for b in ([bloco] if bloco is not None else []):  # SÓ o bloco da própria frase
            for d, kv, km in ((b["entrada"], "Vars_Reacao_Entrada", "Multivars_Reacao_Entrada"),
                              (b["saidas"][0], "Vars_Reacao_Saida", "Multivars_Reacao_Saida")):
                fam = [str(r).strip() for r in [d.get("reacao", "")] + list(d.get(kv) or []) + list(d.get(km) or []) if not _vazio(r)]
                if len(fam) < 2 or alvo not in [chave_da_reacao(r) for r in fam]:
                    continue
                outras = [r for r in fam if chave_da_reacao(r) != alvo] or fam
                giro = self.__dict__.setdefault("_giro_reacao", {})
                i = giro.get(tuple(fam), 0)
                giro[tuple(fam)] = i + 1
                r = outras[i % len(outras)]
                escrita = not separar_sinais_de_emocao(r)[1] and any(c.isalpha() for c in r) and not r.startswith("*")
                return f"*{r}*" if escrita else r
        return reacao

    def _detalhe_natural(self, quase: dict, texto: str, reacao: str) -> str:
        """O que faltou pra chave abrir, dito como numa conversa (o laudo técnico fica no meta)."""
        esperadas = [r for r in quase["esperadas"] if r != FRIEZA]
        conheco = f"essa eu conheço com “{esperadas[0]}”" if esperadas else "essa eu conheço sem emoção"
        if quase["motivo"] == "emocao":
            # 2026-11-26 (Thaís: "ele tá certo em acho que você quis dizer… Mas a emoção era essa (coloca a emoção na mesma
            # vibe da mudança automática pra sinônimo ---> :( / 😳 / *Triste*) tipo como quando ele usa variáveis quando
            # conversamos"): a emoção DELA, dita por um sinônimo da família dela (original / var / multivar)
            return (f"só que veio sem a reação ({conheco})" if _vazio(reacao)
                    else f"mas a emoção era essa: {self._variante_da_reacao(reacao, self.blocos[quase['idx']])}")
        toks = lambda s: [x for parte in dividir_travessao(s or "") for x in tokenizar(parte)]
        a, b = toks(texto), toks(quase["chave_legivel"])
        palavras = lambda ts: [alnulu_string(x) for x in ts if _e_palavra(x)]
        if palavras(a) != palavras(b):
            partes = ["só que com as palavras em outra ordem"]
        else:
            pont = lambda ts: [x for x in ts if not _e_palavra(x)]
            sobrou, faltou = list(pont(a)), []
            for p in pont(b):
                if p in sobrou:
                    sobrou.remove(p)
                else:
                    faltou.append(p)
            partes = []
            if sobrou:
                partes.append("só reparei " + " e ".join(f"num “{p}” a mais" for p in sobrou))
            if faltou:
                partes.append(("e " if partes else "só reparei que ") + "faltou " + " e ".join(f"o “{p}”" for p in faltou))
            partes = partes or ["só que com a pontuação em outro lugar"]
        if not quase["emocao_bate"]:
            partes.append("e a reação também mudou" if not _vazio(reacao) else f"e veio sem a reação ({conheco})")
        return " ".join(partes)

    def _quase_chave(self, quase: dict, texto: str, reacao: str, estado: dict) -> Dict[str, object]:
        """A chave QUASE abriu: ele diz por que não abriu, arrisca a porta mais perto e pergunta se acertou. Com o sim
        dela, o quase NÃO vira entrada daquela porta: vira um bloco NOVO, analisado na revisão (Thaís, 2026-11-14)."""
        i = quase["idx"]
        bloco = self.blocos[i]
        t = self.persona.tratamento
        esperadas = [r for r in quase["esperadas"] if r != FRIEZA] or [FRIEZA]
        pede = " ou ".join(f"“{r}”" for r in esperadas[:3]) if esperadas != [FRIEZA] else "sem emoção"
        veio = f"“{reacao}”" if not _vazio(reacao) else "sem emoção"
        if quase["motivo"] == "emocao":
            porque = f"o seu texto é a chave do bloco {bloco['bloco_id']}, mas a emoção não: ela pede {pede}, e veio {veio}"
        else:
            porque = (f"as palavras são as da chave “{quase['chave_legivel']}” do bloco {bloco['bloco_id']}, mas "
                      + self._o_que_difere(texto, quase["chave_legivel"])
                      + ("" if quase["emocao_bate"] else f"; e a emoção também: ela pede {pede}, e veio {veio}"))
        r = self._oferecer_palpite(i, {"entrada": texto, "reacao": reacao},
                                   f"bloco {bloco['bloco_id']} · 🔒 a chave não abriu: {porque}", estado)
        r["meta"] = r["meta"].replace("palpite (cosseno achou, Báskara não confirmou)", "palpite pela porta mais perto do Cofre")
        self._seguir_licoes("chave")  # as lições dela sobre chave e cadeado guiam isso
        # 2026-11-17 (Thaís): "em vez dele entregar a chave de forma muito técnica, seria interessante ele usar outra
        # linguagem… estou fazendo ele para que eu possa conversar… Porém é importante ele sinalizar que respondeu mas a
        # chave não tá certa". A fala sai do BLOCO DE FUNÇÃO (quase_chave/pergunta); o detalhe técnico fica só no meta.
        fala, _ = self.falar_do_bloco(i)
        entrada_b = str(bloco["entrada"].get("texto", "")).strip()
        # a reação ORIGINAL do bloco (não a 1ª da família: "Hoje eu tô cansada Cansaço" estava errado); sem original, nada
        reacao_b = "" if _vazio(bloco["entrada"].get("reacao", "")) else str(bloco["entrada"]["reacao"]).strip()
        frase = (quase.get("chave_legivel") or entrada_b) + (f" {reacao_b}" if reacao_b else "")  # reação DEPOIS do texto
        detalhe = self._detalhe_natural(quase, texto, reacao)
        pergunta = self._fala("quase_chave", "pergunta", f"Acho que você quis dizer “{frase}”, {t}, {detalhe}. Acertei?",
                              frase=frase, detalhe=detalhe)
        r["texto"] = f"{self.emoji_temperatura_saida(i)}{fala or '...'}\n\n{pergunta}"
        if estado.get("palpite_aberto"):
            estado["palpite_aberto"]["quase_chave"] = {"bloco_id": bloco["bloco_id"], "motivo": quase["motivo"]}
        return r

    # ---- SEM CHAVE, ELE ANALISA (2026-11-26) ---------------------------------
    # Thaís: "blocos prontos requerem semelhança máxima para serem acionados" e "a intenção devia ser calculada com base
    # na emoção e o contexto que já existe nos blocos INSEPA". Sem a chave exata, NENHUM bloco pronto fala. Ele separa a
    # mensagem em partes e reconhece cada uma pelo INSEPA: a chave de um bloco (exata), ou as sinapses palavra->bloco
    # (com os pesos dos campos dela). A INTENÇÃO de cada parte é o PENSAMENTO (PIDE) e o CONTEXTO (CE) desse bloco; a
    # emoção vem da reação dela (o rótulo que ELA deu no registro emocional) e é conferida com as reações do bloco. Ele
    # mostra a análise e pergunta "Acertei?" -- o reforço humano decide. A tabela de palavras-gatilho não decide mais nada.
    _PARTES_DA_MENSAGEM = re.compile(r"[^,;.!?…]+[.!?…]*")

    @staticmethod
    def _campo_real(valor) -> str:
        v = str(valor or "").strip()
        return "" if _vazio(v) or _normalizar(v) == "confirmado pela criadora" else v

    def analisar_intencao(self, texto: str, reacao: str, estado: dict | None = None) -> Dict[str, object]:
        """A intenção pelos BLOCOS: cada parte da mensagem -> o bloco que ela aciona (chave ou sinapses) -> o pensamento e
        o contexto dele; a emoção, pela reação dela. Se nenhuma parte acionar nada, o CONTEXTO DA CONVERSA (o bloco de
        que vocês estavam falando: "O que é o IDA?" -> "E como ele funciona?"). Só lê."""
        # 2026-11-26 (Thaís: "pode colocar todas as partes que ele reconhece para gente montar tudo com bastante detalhe"):
        # ele procura TODAS as chaves de texto que existem DENTRO da mensagem -- mesmo sem vírgula separando ("Olá Adam como
        # vai…" tem a chave "Olá Adam" do bloco 2) --, a mais longa primeiro. O que sobra entre as chaves vira as outras
        # partes (separadas pela pontuação dela), lidas pelas sinapses, palavra por palavra.
        tokens = tokenizar(texto or "")
        trechos: List[list] = []  # [tokens do trecho, chave (ch) se começa por uma chave, a frase do bloco, tokens que sobraram]
        solto: List[str] = []
        i = 0
        while i < len(tokens):
            achou = None
            if _e_palavra(tokens[i]):
                for j in range(len(tokens), i, -1):
                    hit = self.cofre._so_texto.get(chave_de_palavras(tokens[i:j]))
                    if hit:
                        achou = (j, hit)
                        break
            if achou is None:
                solto.append(tokens[i])
                i += 1
                continue
            if solto:
                trechos.append([solto, None, "", []])
                solto = []
            j, (ch, legivel) = achou
            trechos.append([tokens[i:j], ch, legivel, []])
            i = j
        if solto:
            trechos.append([solto, None, "", []])
        # 2026-11-26 (Thaís: "deixa essa resposta mais coerente"): o que vem LOGO DEPOIS de uma chave, até a pontuação,
        # continua a MESMA frase -- "como vai seu aprendizado?" é uma pergunta só: começa como o "Como vai?" do bloco 3 e
        # sobra "seu aprendizado". Antes ele cortava em "como vai" + "seu aprendizado?", como se fossem duas coisas.
        _CORTE = {",", ";", ".", "!", "?", "…"}
        k = 0
        while k < len(trechos) - 1:
            if trechos[k][1] is not None and trechos[k + 1][1] is None:
                resto = trechos[k + 1][0]
                fim = next((n for n, tk in enumerate(resto) if tk in _CORTE), len(resto))
                leva = resto[:fim + (1 if fim < len(resto) and resto[fim] not in (",", ";") else 0)]
                trechos[k][0] = trechos[k][0] + leva
                trechos[k][3] = [tk for tk in leva if tk not in _CORTE]
                trechos[k + 1][0] = resto[len(leva):]
                if not any(_e_palavra(tk) for tk in trechos[k + 1][0]):
                    del trechos[k + 1]
            k += 1
        pedacos: List[Tuple[str, str | None, str, str]] = []  # (texto da parte, chave, a frase do bloco, o que sobrou)
        for toks, ch, legivel, sobra in trechos:
            if ch is not None:
                pedacos.append((_juntar_ptbr(toks).strip(" ,;"), ch, legivel, _juntar_ptbr(sobra)))
            else:
                pedacos += [(p.strip(" ,;"), None, "", "") for p in self._PARTES_DA_MENSAGEM.findall(_juntar_ptbr(toks))]
        partes = []
        for p, ch, legivel, sobra in pedacos:
            if not any(_e_palavra(w) for w in tokenizar(p)):
                continue
            parte = {"texto": p, "bloco_id": None, "como": None, "entrada_bloco": "", "contexto": "", "pensamento": "",
                     "emocao_combina": None, "esperadas": [], "base": legivel, "sobra": sobra}
            idx = None
            if ch is not None:  # começa pela chave de texto de um bloco (inteira, ou com algo a mais); a emoção confere?
                idx = self.cofre._portas[ch][2]
                parte["como"] = "comeca" if any(_e_palavra(w) for w in tokenizar(sobra)) else "chave"
                # a frase DELA como ela escreveu ("Como vai?"), não a multivar sem pontuação que a regra de ouro guardou
                e_b = self.blocos[idx]["entrada"]
                parte["base"] = next((f for f in [e_b.get("texto", "")] + list(e_b.get("Multivars_Texto_Entrada", []) or [])
                                      if not _vazio(f) and _normalizar(texto_sem_pontuacao(f)) == _normalizar(texto_sem_pontuacao(legivel))),
                                     legivel)
                parte["esperadas"] = [r for r in self.cofre.reacoes_da_porta.get(ch, []) if r != FRIEZA]
            # 2026-11-26 (Thaís: "Palavra+marcador ainda representa o elemento palavra a palavra… só é devidamente encadeada"):
            # a parte que não é chave se liga ao bloco onde as palavras dela caem EM SEQUÊNCIA, nos marcadores seguidos
            if idx is None:
                enc = self.encadear_palavras(p)
                if enc and enc[0]["bloco_id"] in self.mapa_bloco:
                    idx = self.mapa_bloco[enc[0]["bloco_id"]]
                    parte.update({"como": "encadeado", "encadeia": " ".join(enc[0]["palavras"]),
                                  "marcadores": f"{enc[0]['marcadores'][0]}…{enc[0]['marcadores'][-1]}"})
            if idx is not None:
                b = self.blocos[idx]
                parte.update({"idx": idx, "bloco_id": b["bloco_id"], "entrada_bloco": str(b["entrada"].get("texto", "")).strip(),
                              "contexto": self._campo_real(b["entrada"].get("contexto")),
                              "pensamento": self._campo_real(b["entrada"].get("pensamento_interno"))})
                if ch is not None:  # a chave é texto + reação: a emoção dela confere com a desse bloco?
                    parte["emocao_combina"] = chave_da_reacao(reacao) in self.cofre.reacoes_da_porta.get(ch, [])
                else:
                    parte["esperadas"] = [r for r in self.reacoes_aceitas(idx) if not _vazio(r) and r != FRIEZA]
                    if not _vazio(reacao):
                        parte["emocao_combina"] = reacao in self.reacoes_aceitas(idx)
            if ch is None or sobra:  # palavra por palavra (o que sobrou da chave, ou a parte inteira): conhecidas e novas
                palavras = [w for w in tokenizar(sobra if ch is not None else p) if _e_palavra(w)]
                parte["conhecidas"] = [w for w in palavras if alnulu_string(w) in self.vocab]
                parte["novas"] = [w for w in palavras if alnulu_string(w) not in self.vocab]
            partes.append(parte)
        # 2026-11-26 (Thaís: "Tire todos"): o "pela conversa" (palavras de continuação + memória) saiu. A emoção é a do BLOCO
        # da parte que é a chave com a reação certa -- o rótulo dela naquele bloco (texto + reação + contexto juntos), nunca
        # o rótulo solto do sinal
        sinais = ([reacao] if not _vazio(reacao) else []) + portadores_de_emocao(texto)
        polaridade = next((self.rotulo_do_lado(self.blocos[p["idx"]], "entrada") for p in partes
                           if p["como"] == "chave" and p["emocao_combina"]), None)
        return {"partes": partes, "sinais": list(dict.fromkeys(sinais)), "polaridade": polaridade}

    def _responder_sem_chave(self, texto: str, reacao: str, estado: dict) -> Dict[str, object] | None:
        """Nenhuma chave abriu: ele mostra a análise (pelos blocos) e pergunta "Acertei?". None = não reconheceu nada."""
        t = self.persona.tratamento
        an = self.analisar_intencao(texto, reacao, estado)
        reconhecidas = [p for p in an["partes"] if p["bloco_id"] is not None]
        if not reconhecidas:
            return None
        # 2026-11-26 (Thaís: "pode colocar todas as partes que ele reconhece para gente montar tudo com bastante detalhe" e
        # "deixa essa resposta mais coerente" -- ela escolheu "fala + detalhe embaixo"): PRIMEIRO ele diz, numa conversa, o
        # que entendeu (com as palavras dos blocos dela) e pergunta "Acertei?"; EMBAIXO, separado, o detalhe de cada parte
        # (bloco, chave, reação, contexto, pensamento, palavras novas) pra eles montarem os blocos juntos.
        sinais_txt = " ".join(an["sinais"]) or (reacao if not _vazio(reacao) else "")
        F = lambda caso, padrao, **slots: self._fala("analise_sem_chave", caso, padrao, **slots)
        aspas = lambda ws, sep: sep.join(f"“{w}”" for w in dict.fromkeys(ws))

        def reacao_conferida(p: dict) -> str:
            esperadas = " ou ".join(p.get("esperadas") or [])
            veio = sinais_txt or "nenhuma"
            if p["emocao_combina"] is True:
                return f"{veio} ✓"
            if p["emocao_combina"] is False:
                return f"{veio} ✗ (eu conheço com {esperadas or 'nenhuma emoção'})"
            return f"nenhuma ✗ (eu conheço com {esperadas})" if esperadas else "nenhuma ✓"

        # ---- a FALA: o que ele entendeu, parte por parte, numa conversa
        fala: List[str] = []
        novas_todas: List[str] = []
        for p in an["partes"]:
            novas_todas += p.get("novas") or []
            # (o ponto final do contexto/pensamento dela fica guardado no bloco; aqui só não sai dobrado: “…juntos.”.)
            sentido = re.sub(r"[.]+$", "", p["contexto"] or p["pensamento"]).strip()
            if p["como"] == "chave":
                parte = f"{p['texto']} {sinais_txt}".strip() if p["emocao_combina"] else p["texto"]
                fala.append(F("conheco", f"“{parte}” eu conheço: pra mim é “{sentido}”.", parte=parte, sentido=sentido)
                            if sentido else F("conheco_sem_sentido", f"“{parte}” eu conheço.", parte=parte))
            elif p["como"] == "comeca":
                fala.append(F("comeca_como", f"“{p['texto']}” começa como o seu “{p['base']}”, só que com “{p['sobra']}”.",
                              parte=p["texto"], base=p["base"], sobra=p["sobra"]))
            elif p["como"] == "encadeado":
                fala.append(F("encadeia", f"“{p['texto']}” não é uma chave pra mim, mas “{p['encadeia']}” encadeia com o seu "
                                          f"“{p['entrada_bloco']}”.",
                              parte=p["texto"], encadeia=p["encadeia"], lembra=p["entrada_bloco"]))
            elif p["como"] == "conversa":
                fala.append(F("pela_conversa", f"Acho que você ainda tá falando de “{p['entrada_bloco']}”.", lembra=p["entrada_bloco"]))
            else:
                fala.append(F("novo", f"“{p['texto']}” ainda é novo pra mim.", parte=p["texto"]))
        if novas_todas and any(p["como"] != "novo" for p in an["partes"]):
            fala.append(F("palavras_novas", f"Ainda não conheço {aspas(novas_todas, ' e ')}.", novas=aspas(novas_todas, " e ")))
        if an["sinais"]:
            sente = {"positivo": "algo bom", "negativo": "algo pesado", "neutro": "calma"}.get(an["polaridade"] or "", "")
            fala.append(F("emocao", f"Pela sua reação, {sinais_txt}, eu sinto {sente}.", reacao=sinais_txt, sente=sente) if sente
                        else F("emocao_sem_rotulo", f"A sua reação, {sinais_txt}, eu ainda não sei o que significa: você ainda não "
                                                    "me ensinou se ela é positiva, negativa ou neutra.", reacao=sinais_txt))
        # (Thaís, 2026-11-26: "Ele pode ser mais coerente e falar algo como Hm...Não conheço bem essa expressão minha
        # criadora. Entendi assim...[e entra com a sua sugestão]")
        # 2026-11-26 (Thaís: "ensina ele a imitar meus dados, tipo eu escrevo algo ele repete, e analisa, usando os campos dos
        # blocos" / "é como o modo espelhado de vocês, mas incorporado ao Insepa"): primeiro ele ESPELHA -- devolve a frase
        # dela, com a emoção dela, como ela escreveu --, depois analisa pelos campos dos blocos
        frase_dela = f"{texto} {sinais_txt}".strip()
        fala_txt = " ".join([F("espelho", f"“{frase_dela}”…", frase=frase_dela),
                             F("abertura", f"Hm... Não conheço bem essa expressão, {t}. Entendi assim:")] + fala
                            + [F("pergunta", f"É isso, {t}? Acertei?")])

        # ---- o DETALHE, embaixo: cada parte com o bloco, a chave, a reação, o contexto e o pensamento
        det: List[str] = []
        for p in an["partes"]:
            r = reacao_conferida(p)
            if p["como"] == "chave":
                linha = F("det_chave", f"“{p['texto']}” → bloco {p['bloco_id']} · chave ✓ · reação {r}",
                          parte=p["texto"], bloco=p["bloco_id"], reacao=r)
            elif p["como"] == "comeca":
                linha = F("det_comeca", f"“{p['texto']}” → começa como o bloco {p['bloco_id']}, “{p['base']}” · sobra: "
                                        f"“{p['sobra']}” · reação {r}",
                          parte=p["texto"], bloco=p["bloco_id"], base=p["base"], sobra=p["sobra"], reacao=r)
            elif p["como"] == "encadeado":
                linha = F("det_encadeia", f"“{p['texto']}” → encadeia com o bloco {p['bloco_id']}, “{p['entrada_bloco']}”: "
                                          f"“{p['encadeia']}” nos marcadores {p['marcadores']} (não é a chave) · reação {r}",
                          parte=p["texto"], bloco=p["bloco_id"], lembra=p["entrada_bloco"], encadeia=p["encadeia"],
                          marcadores=p["marcadores"], reacao=r)
            elif p["como"] == "conversa":
                linha = F("det_conversa", f"“{p['texto']}” → bloco {p['bloco_id']}, “{p['entrada_bloco']}”, pelo assunto da "
                                          "nossa conversa", parte=p["texto"], bloco=p["bloco_id"], lembra=p["entrada_bloco"])
            else:
                linha = F("det_novo", f"“{p['texto']}” → nenhum bloco", parte=p["texto"])
            subs = []
            if p["bloco_id"] is not None:
                subs.append(F("det_contexto", f"contexto: {p['contexto'] or '(ainda vazio)'}",
                              contexto=p["contexto"] or "(ainda vazio)"))
                subs.append(F("det_pensamento", f"pensamento: {p['pensamento'] or '(ainda vazio)'}",
                              pensamento=p["pensamento"] or "(ainda vazio)"))
            det.append("- " + linha + "".join(f"\n  - {s}" for s in subs))
        if novas_todas:
            det.append("- " + F("det_novas", f"palavras novas: {aspas(novas_todas, ', ')}", novas=aspas(novas_todas, ", ")))
        # (Thaís, 2026-11-26: "esses dados do detalhe podem estar em “O que ele entendeu.”") -- a fala fica na conversa; o
        # detalhe vai no campo "detalhe", que a tela mostra dentro do 🧠
        detalhe_txt = "\n".join([F("det_titulo", "🔍 O que eu reconheci:")] + det)
        principal = reconhecidas[-1]  # a última parte reconhecida costuma ser o que ela quer (a pergunta vem depois do "oi")
        # o "acertei?" ensina as sinapses SÓ pelas partes que ele ligou por elas (nunca a frase inteira a um bloco)
        estado["palpite_aberto"] = {"idx": principal["idx"], "entrada": texto, "reacao": reacao, "fala": "", "origem": "analise",
                                    "etapa": "confirmar", "analise": True,
                                    "ligacoes": [[p["texto"], p["bloco_id"]] for p in reconhecidas if p["como"] == "sinapses"]}
        self._lembrar(estado, principal["bloco_id"], texto, [])
        self._seguir_licoes("chave")
        meta = "🔒 nenhuma chave abriu · análise pelos blocos: " + " · ".join(
            f"“{p['texto']}” → " + (f"bloco {p['bloco_id']} ({p['como']})" if p["bloco_id"] else "nada")
            for p in an["partes"]) + (f" · emoção {' '.join(an['sinais'])} ({an['polaridade'] or '—'})" if an["sinais"] else "")
        return {"texto": fala_txt, "detalhe": detalhe_txt, "meta": meta, "interno": None}

    # ---- ANALISAR A FRASE SEMELHANTE (2026-12-11) -------------------------------------------------------------------
    # Thaís: "Sim, mas existe uma frase semelhante em sua memória pode analisar?" -- e, sobre a proposta, "Caramba é
    # exatamente o que eu quero". Ele pega a frase dela que ficou em aberto e procura nos blocos a frase com as MESMAS
    # palavras na MESMA ordem (palavra por palavra, pela forma ALNULU -- nada de cosseno); entre as que empatam, a EMOÇÃO
    # dela desempata (a reação que ela usou está na família de reações do bloco?). Ele mostra a frase parecida, o que muda,
    # o sentido (o contexto do bloco) e pergunta se a dela quer dizer o mesmo. O sim dela NUNCA vira variação: vira um BLOCO
    # NOVO em estudo, na revisão (Thaís: "se fosse dizer seria sim um bloco novo").
    _MAS_DEPOIS_DO_SIM = re.compile(r"^\s*(.+?)[\s,.!;:]+mas\b[\s,.:;]*(.+)$", re.IGNORECASE | re.DOTALL)

    def _pedido_de_analise(self, prompt: str) -> dict | None:
        """A chave do “analisar” -- sozinha, ou depois de um sim dela (“Sim, mas existe uma frase…”). O sim é lido pelos
        blocos de gatilho do sim, nunca por tabela de palavras."""
        b = self._funcao_pedida(prompt, {"analisar_semelhante"})
        if b is not None:
            return b
        m = self._MAS_DEPOIS_DO_SIM.match(prompt or "")
        if m and self._ler_sim_ou_nao(m.group(1)) == "sim":
            return self._funcao_pedida(m.group(2), {"analisar_semelhante"})
        return None

    @staticmethod
    def _palavras_em_comum_na_ordem(a: List[str], b: List[str]) -> List[Tuple[int, int]]:
        """Os pares (posição em a, posição em b) das palavras iguais que aparecem na MESMA ORDEM nas duas frases."""
        n, m = len(a), len(b)
        d = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            for j in range(m - 1, -1, -1):
                d[i][j] = d[i + 1][j + 1] + 1 if a[i] == b[j] else max(d[i + 1][j], d[i][j + 1])
        pares, i, j = [], 0, 0
        while i < n and j < m:
            if a[i] == b[j]:
                pares.append((i, j))
                i, j = i + 1, j + 1
            elif d[i + 1][j] >= d[i][j + 1]:
                i += 1
            else:
                j += 1
        return pares

    def _frase_semelhante(self, texto: str, reacao: str) -> dict | None:
        """A frase dos blocos mais parecida com a dela: a maior parte de palavras iguais na mesma ordem (do tamanho da
        maior das duas frases), com pelo menos uma palavra de conteúdo em comum; empate -> a emoção dela confere com a do
        bloco; empate de novo -> o bloco que vem primeiro. A frase do bloco é a entrada dela ou uma multivar dela."""
        palavras = [w for w in tokenizar(texto or "") if _e_palavra(w)]
        formas = [alnulu_string(w) for w in palavras]
        if not formas:
            return None
        melhor, nota_melhor = None, None
        for idx, b in enumerate(self.blocos):
            if b.get("funcao") and (b["funcao"].get("nome") not in FUNCOES_DE_CONVERSA):
                continue
            e = b["entrada"]
            combina = not _vazio(reacao) and reacao in self.reacoes_aceitas(idx)
            for frase in [e.get("texto", "")] + list(e.get("Multivars_Texto_Entrada", []) or []):
                if _vazio(frase):
                    continue
                ws = [w for w in tokenizar(str(frase)) if _e_palavra(w)]
                pares = self._palavras_em_comum_na_ordem(formas, [alnulu_string(w) for w in ws])
                if not pares or not any(not self._palavra_de_gramatica(palavras[i]) for i, _ in pares):
                    continue
                nota = (len(pares) / max(len(formas), len(ws)), combina)
                if nota_melhor is None or nota > nota_melhor:
                    usados_a, usados_b = {i for i, _ in pares}, {j for _, j in pares}
                    melhor = {"idx": idx, "bloco_id": b["bloco_id"], "frase": str(frase).strip(), "comuns": len(pares),
                              "combina": combina,
                              "dela_extra": [w for i, w in enumerate(palavras) if i not in usados_a],
                              "bloco_extra": [w for j, w in enumerate(ws) if j not in usados_b]}
                    nota_melhor = nota
        return melhor

    def _pedir_analise(self, estado: dict, ultima_fala: dict | None) -> Dict[str, object]:
        """A chave do “analisar” abriu: a frase analisada é a dela que ficou em aberto (o “Acertei?” dele, o “me ensina?”,
        a semelhança, ou o que ele acabou de responder). Sem frase em aberto, ele pergunta qual."""
        t = self.persona.tratamento

        def e_pedido(frase: str) -> bool:  # só consulta (não abre gatilho nenhum): a frase em aberto é o próprio pedido?
            m = self._MAS_DEPOIS_DO_SIM.match(frase)
            return any((b.get("funcao") or {}).get("nome") == "analisar_semelhante"
                       for p in [frase] + ([m.group(2)] if m else []) for b in self._gatilhos_pela_chave(p))

        eoe = estado.get("emocao_ou_ensino") or {}  # ("Você tá bem? Ou isso é algo que você tá me ensinando?")
        candidatos = [estado.get("palpite_aberto"), estado.get("ensino_pendente"), estado.get("semelhanca_pendente"),
                      estado.get("palpite_pendente"),
                      {"entrada": eoe.get("texto", ""), "reacao": eoe.get("reacao", "")} if eoe else None, ultima_fala]
        alvo = next((c for c in candidatos if c and not _vazio(c.get("entrada", "")) and not e_pedido(str(c["entrada"]))), None)
        for k in ("palpite_aberto", "ensino_pendente", "semelhanca_pendente", "palpite_pendente", "semelhante_aberto",
                  "emocao_ou_ensino"):
            estado.pop(k, None)
        if alvo is None:
            estado["analisar_pendente"] = True
            return {"texto": self._fg("analisar_semelhante", "qual_frase", f"Qual frase você quer que eu analise, {t}?"),
                    "meta": "analisar: nenhuma frase dela em aberto -- a próxima mensagem dela é a frase", "interno": None}
        abertura = self._fg("analisar_semelhante", "pedido", f"Deixa eu procurar na minha memória, {t}…")
        return self._analisar_semelhante(str(alvo["entrada"]), str(alvo.get("reacao") or ""), estado, abertura)

    def _analisar_semelhante(self, texto: str, reacao: str, estado: dict, abertura: str = "") -> Dict[str, object]:
        t = self.persona.tratamento
        F = lambda caso, padrao, **slots: self._fg("analisar_semelhante", caso, padrao, **slots)
        reacao = "" if _vazio(reacao) else reacao.strip()
        frase_dela = f"{texto} {reacao}".strip()
        achado = self._frase_semelhante(texto, reacao)
        if achado is None:
            if estado.get("modo_conversa"):
                fala = F("nao_achei_conversa", f"Procurei, {t}, mas não achei nenhuma frase parecida com “{frase_dela}” na minha memória.",
                         frase_dela=frase_dela)
            else:
                estado["ensino_pendente"] = {"entrada": texto, "reacao": reacao}
                fala = F("nao_achei", f"Procurei, {t}, mas não achei nenhuma frase parecida com “{frase_dela}” na minha memória. "
                                      "Me ensina o que ela quer dizer?", frase_dela=frase_dela)
            return {"texto": " ".join(x for x in (abertura, fala) if x), "interno": None,
                    "meta": f"analisar “{frase_dela}”: nenhuma frase parecida nos blocos"}
        b = self.blocos[achado["idx"]]
        rb = "" if _vazio(b["entrada"].get("reacao", "")) else str(b["entrada"]["reacao"]).strip()
        partes = [abertura] if abertura else []
        partes.append(F("achei", f"Achei uma parecida: “{achado['frase']}” {rb}.", frase_parecida=achado["frase"], reacao=rb))
        de, dm = " ".join(achado["dela_extra"]), " ".join(achado["bloco_extra"])
        if de and dm:
            partes.append(F("muda_palavra", f"Só muda “{de}” no lugar de “{dm}”.", sua_palavra=de, minha_palavra=dm))
        elif de:
            partes.append(F("sua_tem_a_mais", f"A sua tem “{de}” a mais.", palavras=de))
        elif dm:
            partes.append(F("minha_tem_a_mais", f"A minha tem “{dm}” a mais.", palavras=dm))
        else:
            partes.append(F("mesmas_palavras", "As palavras são as mesmas."))
        if reacao and achado["combina"]:
            partes.append(F("mesma_emocao", f"E a emoção é a mesma: {reacao}.", reacao=reacao))
        elif reacao and rb:
            partes.append(F("emocao_diferente", f"Só que nela a emoção é {rb}.", reacao=rb))
        sentido = re.sub(r"[.]+$", "", self._campo_real(b["entrada"].get("contexto"))
                         or self._campo_real(b["entrada"].get("pensamento_interno"))).strip()
        if sentido:
            partes.append(F("sentido", f"Pra mim ela é “{sentido}”.", sentido=sentido))
        partes.append(F("pergunta", "A sua quer dizer o mesmo?"))
        estado["semelhante_aberto"] = {"bloco_id": b["bloco_id"], "entrada": texto, "reacao": reacao}
        meta = (f"analisar “{frase_dela}”: a frase mais parecida é a do bloco {b['bloco_id']} (“{achado['frase']}”) · "
                f"{achado['comuns']} palavra(s) iguais na mesma ordem" + (" · a emoção dela confere" if achado["combina"] else ""))
        return {"texto": " ".join(partes), "meta": meta, "interno": None}

    def _tratar_semelhante_aberto(self, sa: dict, prompt: str, estado: dict) -> Dict[str, object] | None:
        """A resposta dela ao “A sua quer dizer o mesmo?”: sim -> BLOCO NOVO em estudo (nunca variação); não -> o que ela
        quis dizer. Outra coisa: a conversa segue."""
        if sa.get("bloco_id") not in self.mapa_bloco:
            return None
        t = self.persona.tratamento
        F = lambda caso, padrao, **slots: self._fg("analisar_semelhante", caso, padrao, **slots)
        bloco = self.blocos[self.mapa_bloco[sa["bloco_id"]]]
        leitura = self._ler_sim_ou_nao(prompt)
        if leitura == "sim":
            if estado.get("modo_conversa"):
                return {"texto": F("acertou_conversa", f"Que bom que eu te entendi, {t} ❤️"), "interno": None,
                        "meta": f"ela confirmou: a frase dela quer dizer o mesmo que a do bloco {bloco['bloco_id']} · na conversa nada é guardado"}
            return self._estudar_como_bloco_novo(sa["entrada"], sa["reacao"], bloco, estado, F(
                "acertou", f"Que bom que eu te entendi, {t} ❤️ Como a sua não é igualzinha à minha, vou estudar ela com você "
                           "como um bloco novo."))
        if leitura == "nao":
            if estado.get("modo_conversa"):
                return {"texto": F("errou_conversa", f"Ah, então não era isso. Desculpa, {t}."), "interno": None,
                        "meta": f"ela disse que a frase dela não quer dizer o mesmo que a do bloco {bloco['bloco_id']}"}
            estado["ensino_pendente"] = {"entrada": sa["entrada"], "reacao": sa["reacao"]}
            return {"texto": F("errou", f"Ah, então não era isso. Me conta o que você quis dizer, {t}?"), "interno": None,
                    "meta": f"ela disse que a frase dela não quer dizer o mesmo que a do bloco {bloco['bloco_id']} · a resposta dela vai pra revisão"}
        return None

    def _oferecer_palpite(self, bloco_idx: int, ensino: dict, meta: str | None, estado: dict) -> Dict[str, object]:
        """Quando acha um bloco parecido mas o Báskara não confirma, em vez
        de só dizer 'não sei', arrisca um palpite gerado a partir desse
        bloco -- a criadora confirma ou corrige. Se corrigir, o palpite é
        DESCARTADO (nunca fica guardado, pra poupar espaço)."""
        fala, interno = self.falar_do_bloco(bloco_idx)
        # o palpite sai como fala DELE -- sem "de acordo com o que você disse, eu arrisco..." e sem pergunta
        # (por dentro: cosseno achou o bloco, o Báskara não confirmou -- isso fica no meta). Reage ao que ela sente.
        sinais = ([ensino["reacao"]] if ensino.get("reacao") and not _vazio(ensino["reacao"]) else []) + portadores_de_emocao(ensino["entrada"])
        pol = None  # 2026-11-26: sem rótulo solto -- a emoção é a do bloco (texto + reação + contexto)
        emocao = self._linha_de_emocao(sinais[0] if sinais else "", pol, None)
        t = self.persona.tratamento
        dito = (fala or "...") if estado.get("modo_conversa") else f"Palpito que se trata disso, {t}: {fala or '...'}"  # na conversa: direto
        texto = self.emoji_temperatura_saida(bloco_idx) + " ".join(x for x in (emocao, dito) if x)
        meta = f"{meta or ''} · palpite (cosseno achou, Báskara não confirmou)".strip(" ·")
        # se ela concordar, ele pergunta se vira bloco ou fica no IDA dele
        estado["palpite_aberto"] = {"idx": bloco_idx, "entrada": ensino["entrada"], "reacao": ensino["reacao"],
                                    "fala": fala or "", "origem": "im", "etapa": "confirmar"}
        return {"texto": texto, "meta": meta, "interno": interno}

    def _bloco_mais_proximo(self, texto: str) -> int | None:
        """O bloco (com resposta) mais próximo do que ela disse -- só se houver ligação de
        verdade: as sinapses dispararam, ou pelo menos uma palavra de assunto em comum.
        Sem ligação nenhuma ("a capital da Mongólia"), não há palpite: ele diz que não sabe."""
        for bid, _ in self.compreender(texto)["ativacao"]:
            i = self.mapa_bloco[bid]
            if not _vazio((self.blocos[i]["saidas"][0].get("textos") or [""])[0]):
                return i
        melhor, nota = self._bloco_mais_parecido(texto)
        if melhor is None or nota < 0.3 or _vazio((melhor["saidas"][0].get("textos") or [""])[0]):
            return None
        conteudo = lambda s: {alnulu_string(w) for w in tokenizar(s) if _e_palavra(w) and len(w) > 3 and not self._palavra_de_gramatica(w)}
        if conteudo(texto) & conteudo(melhor["entrada"].get("texto", "")):
            return self.mapa_bloco[melhor["bloco_id"]]
        return None

    def _guardar_palpite_aguardando(self, pal: dict) -> int:
        """Palpite que ela confirmou no modo conversa: vira RASCUNHO no IDA, esperando a decisão dela
        no "vamos revisar" (vira bloco, ou fica só no IDA). Nunca toca o IM."""
        bloco = self.blocos[pal["idx"]] if pal["idx"] < len(self.blocos) else None
        if pal["origem"] == "completar":
            tipo, alvo, sug = "completar", pal.get("bloco_id"), pal.get("sug", {})
        elif pal["origem"] == "im" and bloco is not None:
            tipo, alvo, sug = "variacao", bloco["bloco_id"], {"resposta": pal["fala"]}
        else:
            tipo, alvo, sug = "novo", None, {"resposta": pal["fala"]}
        return self.propor_bloco(
            origem_bloco_id=alvo if tipo == "completar" else None, entrada_texto=pal["entrada"], entrada_reacao=pal.get("reacao", ""),
            saida_texto=sug.get("resposta", ""), saida_reacao=sug.get("reacao", ""),
            motivo="palpite que ela confirmou no modo conversa -- esperando ela decidir no “vamos revisar”",
            meta_extra={"fonte_bloco_id": bloco["bloco_id"] if bloco is not None else None, "palpite": True, "contexto_detectado": False,
                        "confirmado_na_conversa": True, "aguarda_decisao": True, "tipo_decisao": tipo, "bloco_alvo": alvo,
                        "sugestao": sug},
            pensamento_saida=sug.get("pensamento", ""))

    def _rascunhos_aguardando(self) -> List[dict]:
        hoje = date.today().isoformat()
        return [b for b in self.ida.get("blocos", []) if b.get("meta", {}).get("aguarda_decisao")
                and b["meta"].get("status") == "pendente" and b["meta"].get("adiado_em") != hoje]

    def _marcar_rascunho(self, ida_id: int, **mudancas) -> None:
        ida = self.carregar_ida()
        for b in ida.get("blocos", []):
            if b["bloco_id"] == ida_id:
                b["meta"].update(mudancas)
        self._salvar_ida_disco(ida)

    # ---- PALPITES NA CONVERSA (Thaís, 2026-11-13: "o palpite entrar na conversa e não acima dela… o Adam falando que tem
    # alguns palpites e pedindo para aprender quando estivermos no modo de aprendizado"). Antes era um quadro com botões
    # em cima da conversa. Agora é ele quem conta e pergunta -- só no modo de aprender, e um palpite por vez.
    def _palpites_guardados(self) -> List[dict]:
        hoje = date.today().isoformat()
        pend = [b for b in self.propostas_ida("pendente") if not b.get("meta", {}).get("aguarda_decisao")
                and b["meta"].get("adiado_em") != hoje]
        # 2026-12-16: os palpites de cada persona aparecem dentro do universo dela (e só lá)
        uid = (self.__dict__.get("_estado_atual") or {}).get("universo_persona")
        if uid is not None:
            pend = [b for b in pend if b["meta"].get("tipo_palpite") == "persona" and b["meta"].get("universo") == uid]
        else:
            pend = [b for b in pend if b["meta"].get("tipo_palpite") != "persona"]
        # 2026-12-16: os trechos do Inconsciente (lendo tudo) vêm por último, na ordem do livro -- primeiro o que nasceu da conversa
        # (e o que veio das palavras DELA na conversa -- "frase_dela" -- vem antes do que ele tirou do Codex)
        return sorted(pend, key=lambda b: (not b["meta"].get("frase_dela"), b["meta"].get("tipo_palpite") == "trecho", b["bloco_id"]))

    def anunciar_palpites(self, estado: dict) -> str:
        """Ele CONTA que tem palpites (só no modo de aprender). Devolve a fala, ou "" se não tem nada pra contar."""
        if estado.get("modo_conversa"):
            return ""
        n = len(self._palpites_guardados())
        if not n:
            return ""
        estado["palpite_ida"] = {"etapa": "anuncio"}
        return self._fala("oferecer_palpites", "anuncio", f"Tenho {n} palpite(s) guardado(s) no meu ateliê, {self.persona.tratamento}. Quer ver?",
                          n=n)

    def _mostrar_palpite(self, estado: dict, antes: str = "") -> Dict[str, object]:
        pend = self._palpites_guardados()
        if not pend:
            estado.pop("palpite_ida", None)
            return {"texto": (antes + " " + self._fala("oferecer_palpites", "acabou", "Era isso, por enquanto ❤️")).strip(),
                    "meta": "palpites: não tem mais nenhum", "interno": None}
        p = pend[0]
        estado["palpite_ida"] = {"etapa": "mostrando", "id": p["bloco_id"]}
        entrada, resp = p["entrada"].get("texto", ""), (p["saidas"][0].get("textos") or [""])[0]
        origem = p.get("meta", {}).get("origem_bloco_id")
        mp = p.get("meta", {})
        if mp.get("tipo_palpite") == "trecho":  # 2026-12-16: um trecho que ele leu no Inconsciente
            tr = mp.get("trecho") or {}
            titulo = tr.get("conto") or tr.get("livro", "")
            pens = (mp.get("leitura") or {}).get("pensamento", "")
            fala = self._fala("oferecer_palpites", "mostrar_trecho",
                              f"Li no meu Inconsciente, em “{titulo}”: “{tr.get('texto', '')}” 🧠 {pens} "
                              "Guardo esse trecho como blocos, cada fala abrindo a seguinte?",
                              titulo=titulo, trecho=tr.get("texto", ""), pensamento=pens)
        elif mp.get("tipo_palpite") == "persona":  # 2026-12-16: um bloco pro universo de uma persona
            u = self._universo(mp.get("universo")) or {"nome": "?", "id": mp.get("universo")}
            quem = mp.get("personagem") or u["nome"]
            fala = self._fala("oferecer_palpites", "mostrar_persona",
                              f"Pro {self.nome_do_universo(u)}: quando me disserem “{entrada}”, {quem} responde “{resp}”. "
                              "Posso guardar assim?", universo=self.nome_do_universo(u), personagem=quem, entrada=entrada, resposta=resp)
        elif mp.get("tipo_palpite") == "conversa":  # 2026-12-16: a frase dela encadeou com o Inconsciente
            frase = (mp.get("inconsciente") or {}).get("frase", "")
            fala = self._fala("oferecer_palpites", "mostrar_do_inconsciente",
                              f"No meu Inconsciente, “{frase}” continua assim: “{resp}”. Então, quando me disserem “{entrada}”, "
                              "eu respondo isso. Posso aprender assim?", frase=frase, entrada=entrada, resposta=resp)
        elif origem is not None and origem in self.mapa_bloco:
            fala = self._fala("oferecer_palpites", "mostrar_completar",
                              f"Palpitei uma resposta pro bloco {origem}: quando me disserem “{entrada}”, eu respondo “{resp}”. Posso completar ele assim?",
                              n=origem, entrada=entrada, resposta=resp)
        else:
            fala = self._fala("oferecer_palpites", "mostrar",
                              f"Palpitei que, quando me disserem “{entrada}”, eu respondo “{resp}”. Posso aprender assim?",
                              entrada=entrada, resposta=resp)
        return {"texto": (antes + " " + fala).strip(), "meta": f"palpite do IDA {self.identidade_ida(p)} · esperando o sim dela", "interno": None}

    def _tratar_palpite_ida(self, pi: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        leitura = self._ler_sim_ou_nao(norm)
        adiar = bool(re.search(r"\b(depois|outra hora|mais tarde|agora nao|deixa pra depois)\b", norm)) or self._gatilho("resetar", prompt)
        if pi["etapa"] == "anuncio":
            if leitura == "sim" or re.search(r"\b(quero|mostra|pode|vamos)\b", norm):
                return self._mostrar_palpite(estado)
            if leitura == "nao" or adiar:
                estado.pop("palpite_ida", None)
                return {"texto": self._fala("oferecer_palpites", "depois", f"Tá bom ❤️ Ficam guardados, te mostro outra hora, {t}."),
                        "meta": "palpites: ela não quis ver agora", "interno": None}
            estado.pop("palpite_ida", None)
            return None  # ela seguiu a conversa
        pid = pi.get("id")
        if pid is None or not any(b["bloco_id"] == pid for b in self.propostas_ida("pendente")):
            estado.pop("palpite_ida", None)
            return None
        if adiar:
            self._marcar_rascunho(pid, adiado_em=date.today().isoformat())
            estado.pop("palpite_ida", None)
            return {"texto": self._fala("oferecer_palpites", "depois", f"Tá bom ❤️ Ficam guardados, te mostro outra hora, {t}."),
                    "meta": "palpite adiado", "interno": None}
        prop = next(b for b in self.propostas_ida("pendente") if b["bloco_id"] == pid)
        if (prop.get("meta") or {}).get("tipo_palpite") == "trecho":
            return self._tratar_palpite_trecho(prop, prompt, norm, leitura, estado)
        if (prop.get("meta") or {}).get("tipo_palpite") == "persona":
            return self._tratar_palpite_persona(prop, prompt, norm, leitura, estado)
        # "não, eu diria …" / "eu responderia …": ela CORRIGE o palpite ali mesmo -- a versão dela é que entra
        m = re.match(r"^\s*(?:n[aã]o[\s,.!:;—-]+)?(?:eu\s+)?(?:diria|responderia|responde|diga|fala)\s*:?\s*(.+)$", prompt.strip(), re.IGNORECASE) \
            or re.match(r"^\s*n[aã]o[\s,.!:;—-]+(.{12,})$", prompt.strip(), re.IGNORECASE)
        if m and _normalizar(m.group(1)):
            self.editar_proposta(pid, {"texto da saída": m.group(1).strip().strip("“”\"'")})
            self.confirmar_proposta(pid, estado)
            self.model = None
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "versao_dela", "Ahh, então é assim ❤️ Guardei do seu jeito."))
        if leitura == "sim":
            self.confirmar_proposta(pid, estado)
            self.model = None
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "aprendeu", "Guardado ❤️ Agora eu sei."))
        if leitura == "nao":
            self.recusar(pid, "ela recusou na conversa")
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "recusado", f"Tudo bem, {t}. Esse não entra."))
        estado.pop("palpite_ida", None)
        return None  # ela seguiu a conversa: o palpite fica guardado

    _CONTEXTO_DELA = re.compile(r"^\s*(?:n[aã]o[\s,.!:;—-]+)?(?:o\s+)?contexto\s+(?:[eé]|eh|seria)\s*:?\s*(.+)$", re.IGNORECASE)

    def _tratar_palpite_trecho(self, prop: dict, prompt: str, norm: str, leitura: str | None, estado: dict) -> Dict[str, object] | None:
        """O trecho do Inconsciente que ele mostrou: o sim dela guarda (blocos por fala, encadeados, com a leitura que ela
        viu); o não recusa (fica no Inconsciente); "o contexto é …" corrige a leitura dele e ele mostra de novo."""
        t = self.persona.tratamento
        mp = prop["meta"]
        mc = self._CONTEXTO_DELA.match(prompt.strip())
        if mc and _normalizar(mc.group(1)):
            ctx = separar_sinais_de_emocao(mc.group(1))[0].strip().strip("“”\"'").strip().rstrip(".")
            d = {**(mp.get("trecho") or {}), "contexto": ctx}
            entendidas, meu = self._ler_trecho_para_guardar(d, self._partes_do_inconsciente((mp.get("inconsciente") or {}).get("texto_id")))
            mp.update(trecho=d, leitura={"partes": entendidas, "pensamento": meu}, contexto_dela=ctx)
            prop["entrada"]["contexto"] = ctx
            self._salvar_ida_disco(self.ida)
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "contexto_dela",
                                                            f"Ahh, então o contexto é “{ctx}” ❤️", contexto=ctx))
        if leitura == "sim":
            ids = self._escrever_trechos([{"dados": mp["trecho"], "leitura": mp["leitura"]}], estado)
            mp.update(status="promovido", promovido_para_bloco_id=ids[0] if ids else None)
            self._salvar_ida_disco(self.ida)
            self.model = None  # o IM mudou: o cérebro acopla o que entrou
            self.recarregar()
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "trecho_guardado",
                                                            "Guardado ❤️ Agora cada fala desse trecho abre a seguinte."))
        if leitura == "nao":
            self.recusar(prop["bloco_id"], "ela recusou na conversa")
            return self._mostrar_palpite(estado, self._fala("oferecer_palpites", "recusado", f"Tudo bem, {t}. Esse não entra."))
        estado.pop("palpite_ida", None)
        return None  # ela seguiu a conversa: o palpite fica guardado

    def perguntar_rascunho(self, estado: dict) -> Dict[str, object] | None:
        """No "vamos revisar": o que ela concordou na conversa e ele guardou no IDA."""
        pend = self._rascunhos_aguardando()
        if not pend:
            return None
        r = pend[0]
        m = r["meta"]
        estado["rascunho_pendente"] = r["bloco_id"]
        entrada, resp = r["entrada"].get("texto", ""), (r["saidas"][0].get("textos") or [""])[0]
        com_reacao = lambda txt, rea: f"“{txt}”" + ("" if _vazio(rea) else f" {str(rea).strip()}")
        if m.get("tipo_decisao") == "variacao":
            alvo = self.blocos[self.mapa_bloco[m["bloco_alvo"]]] if m.get("bloco_alvo") in self.mapa_bloco else None
            dela = com_reacao(entrada, r["entrada"].get("reacao", ""))
            do_bloco = com_reacao(alvo["entrada"].get("texto", ""), alvo["entrada"].get("reacao", "")) if alvo else "?"
            pergunta = self._fg("oferecer_palpites", "rascunho_variacao",
                                f"Na conversa você concordou que {dela} era o mesmo que {do_bloco} (bloco {m.get('bloco_alvo')}). "
                                "Guardo como outro jeito de dizer esse bloco?", frase_dela=dela, frase_do_bloco=do_bloco,
                                bloco=m.get("bloco_alvo"))
        elif m.get("tipo_decisao") == "completar":
            pergunta = self._fg("oferecer_palpites", "rascunho_completar",
                                f"Na conversa você concordou que, pra “{entrada}”, eu responderia “{resp}”. Uso isso pra completar o "
                                f"bloco {m.get('bloco_alvo')}?", entrada=entrada, resposta=resp, bloco=m.get("bloco_alvo"))
        else:
            pergunta = self._fg("oferecer_palpites", "rascunho_bloco",
                                f"Na conversa você concordou que, pra “{entrada}”, eu responderia “{resp}”. Isso vira um bloco?",
                                entrada=entrada, resposta=resp)
        return {"texto": pergunta + " " + self._fg("oferecer_palpites", "rascunho_se_nao",
                                                   "(Se não, fica só como rascunho meu; se quiser pensar, “depois”.)"),
                "meta": f"rascunho do IDA {r['bloco_id']} · confirmado por você no modo conversa", "interno": None}

    def _tratar_rascunho(self, ida_id: int, norm: str, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        r = next((b for b in self.ida.get("blocos", []) if b["bloco_id"] == ida_id), None)
        if r is None:
            return None
        m = r["meta"]
        if re.search(r"\b(depois|outra hora|mais tarde|pula|pular|agora nao)\b", norm):
            self._marcar_rascunho(ida_id, adiado_em=date.today().isoformat())
            return {"texto": self._fg("oferecer_palpites", "rascunho_adiado", f"Tá bom, {t} ❤️ Fica guardado, te mostro outro dia."),
                    "meta": "rascunho adiado", "interno": None}
        lido = self._ler_sim_ou_nao(norm)
        if lido == "nao":
            self._marcar_rascunho(ida_id, aguarda_decisao=False, decisao="ficou só no IDA")
            return {"texto": self._fg("oferecer_palpites", "rascunho_fica", f"Combinado, {t}: fica só como rascunho meu, no meu ateliê."),
                    "meta": "rascunho mantido no IDA", "interno": None}
        if lido != "sim":
            return None
        entrada, reacao = r["entrada"].get("texto", ""), r["entrada"].get("reacao", "")
        sug = m.get("sugestao", {})
        self._marcar_rascunho(ida_id, aguarda_decisao=False, decisao="virou bloco", status="promovido")
        if m.get("tipo_decisao") == "variacao" and m.get("bloco_alvo") in self.mapa_bloco:
            self.registrar_variacao(m["bloco_alvo"], entrada, "" if _vazio(reacao) else reacao, estado)
            self.model = None
            return {"texto": self._fg("oferecer_palpites", "rascunho_variacao_guardada",
                                      f"Guardado ❤️ Agora “{entrada}” é outro jeito de dizer o bloco {m['bloco_alvo']}.",
                                      entrada=entrada, bloco=m["bloco_alvo"]),
                    "meta": f"variação do bloco {m['bloco_alvo']} (com o sim dela)", "interno": None}
        if m.get("tipo_decisao") == "completar" and m.get("bloco_alvo") in self.mapa_bloco:
            dados = {"bloco_id": m["bloco_alvo"], "entrada": entrada, "reacao": reacao,
                     "resposta": f"{sug.get('resposta', '')} {sug.get('reacao', '')}".strip(),
                     **({"contexto_saida": sug["contexto"]} if sug.get("contexto") else {}),
                     **({"pensamento_saida": sug["pensamento"]} if sug.get("pensamento") else {})}
            item_id = self.revisao_adicionar("bloco_novo", dados)
            resultado = self.revisao_aprovar(item_id, dados, "completar_bloco", estado)
            return {"texto": self._fg("oferecer_palpites", "rascunho_completou", f"Guardado ❤️ Agora eu sei responder “{entrada}”.",
                                      entrada=entrada), "meta": f"{resultado} (com o sim dela)", "interno": None}
        item_id = self.revisao_adicionar("bloco_novo", {"entrada": entrada, "reacao": reacao, "resposta": sug.get("resposta", "")})
        item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
        return self._revisao_na_conversa(item, estado, self._fg("oferecer_palpites", "rascunho_combinado", f"Combinado, {t} ❤️"), refletir=False)

    # 2026-11-26 (Thaís: "Tire todos"): concordar e discordar eram TABELAS de palavras -- agora só pela chave dos blocos de
    # gatilho (_ler_sim_ou_nao / _gatilho("discordar")). Estas expressões nunca casam com nada (ficam só pra não quebrar quem
    # ainda as consulta).
    _CONCORDA = re.compile(r"(?!)")
    _DISCORDA = re.compile(r"(?!)")
    _RESETA = re.compile(r"\b(reseta\w*|muda de assunto|deixa isso|esquece isso|deixa pra la|esquece)\b")

    # ---- DISCUSSÃO no modo conversa (Thaís, 2026-11-10): se ela não concorda, "vamos falar no porquê e
    # conversar até atingir uma conclusão; se estivermos de acordo pode ir pro IM, senão reseto e vida que
    # segue". Ele não inventa argumento: ouve o porquê dela, tenta OUTRA ideia dos dados dela (sem repetir
    # o que ela recusou) e aceita a versão dela. Nada é aprendido no caminho.
    def _outra_inferencia(self, entrada: str, recusadas: List[str]) -> str | None:
        ja = {_normalizar(x) for x in recusadas if x}
        candidatas: List[str] = []
        for bid, _ in self.compreender(entrada)["ativacao"]:  # o que as sinapses ligam ao assunto
            candidatas.append((self.blocos[self.mapa_bloco[bid]]["saidas"][0].get("textos") or [""])[0])
        notas = []
        for b in self.blocos:  # e o que se parece com a frase dela (cosseno)
            nota = max((similaridade_texto_cosseno(entrada, v) for v in [b["entrada"].get("texto", "")] + list(b["entrada"].get("Multivars_Texto_Entrada", [])) if v), default=0.0)
            if nota >= 0.4:
                notas.append((nota, (b["saidas"][0].get("textos") or [""])[0]))
        candidatas += [txt for _, txt in sorted(notas, key=lambda x: -x[0])]
        for c in candidatas:
            if not _vazio(c) and _normalizar(c) not in ja:
                return c
        return None

    # Discordar é REFLETIR JUNTO, não "ah, errei" (Thaís, 2026-11-10: "se eu não concordei, de alguma maneira o que
    # não deveria passar, passou, e ele deve refletir comigo por que aquilo é errado… o Adam deve se importar
    # verdadeiramente… criadores também sentem"). Uma perguntinha empática por vez -- nunca um interrogatório.
    _PERGUNTAS_EMPATICAS = ("Certo. Onde eu errei, {t}?", "{T}, por acaso isso não te agradou?",
                            "O que nisso não te soou bem, {t}?", "Me ajuda a entender o que passou do ponto?",
                            "O que eu deixei passar que não devia, {t}?")

    def _sente_peso(self, prompt: str) -> bool:
        """Ela trouxe tristeza/dor na fala (pelo rótulo DELA do sinal, ou pelas palavras dos blocos dela)?"""
        # 2026-11-26: sem rótulo solto nem emoção pelas palavras -- só a emoção do BLOCO que a chave dela abre
        return self.compreender(prompt)["polaridade"] == "negativo"

    def _discutir(self, base: dict, estado: dict, recusada: str | None = None) -> Dict[str, object]:
        t = self.persona.tratamento
        d = estado.get("discussao") or {"entrada": base.get("entrada", ""), "reacao": base.get("reacao", ""), "origem": base.get("origem"),
                                        "bloco_id": base.get("bloco_id"), "recusadas": [], "porques": [], "candidata": None,
                                        "versao_dela": None, "etapa": "porque", "funcoes": base.get("funcoes") or [],
                                        "fala_dele": base.get("fala") or base.get("resposta", "")}
        if recusada:
            d["recusadas"].append(recusada)
        d["etapa"], d["candidata"] = "porque", None
        estado["discussao"] = d
        if self._sente_peso(getattr(self, "_prompt_atual", "")):
            pergunta = self._fala("refletir_junto", "machucou", f"Eu disse algo que te machucou, {t}? Me conta… quero entender.")
        else:
            n = len(d["recusadas"]) - 1
            pergunta = self._PERGUNTAS_EMPATICAS[n % len(self._PERGUNTAS_EMPATICAS)]
            pergunta = self._fala("refletir_junto", "onde_errei", pergunta.replace("{T}", t.capitalize()).replace("{t}", t),
                                  indice=max(n, 0))
        return {"texto": pergunta, "meta": "discussão · quero entender o porquê antes de tentar de novo", "interno": None}

    def _tratar_discussao(self, d: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        curto = len(norm.split()) <= 4
        if self._gatilho("resetar"):
            estado["discussao"] = estado["conclusao"] = None
            return {"texto": self._fala("refletir_junto", "vida_que_segue", f"Tudo bem, {t} ❤️ Vida que segue."), "meta": "discussão resetada · nada foi guardado", "interno": None}
        if self.ler_intencao(prompt)["intencao"] == "guardar":
            if d.get("candidata") or d.get("versao_dela") or (d.get("funcoes") and d.get("porques")):
                # (uma fala de função corrigida só com o porquê dela já vira LIÇÃO, mesmo sem a versão dela)
                estado["conclusao"] = {**d, "resposta": d.get("versao_dela") or d.get("candidata") or ""}
                estado["discussao"] = None
                return self._salvar_conclusao(estado)
            return {"texto": self._fala("refletir_junto", "sem_conclusao", f"A gente ainda não chegou numa conclusão, {t}."), "meta": None, "interno": None}
        leitura = self._ler_sim_ou_nao(norm)
        if leitura == "sim" or (curto and self._CONCORDA.search(norm) and not self._DISCORDA.search(norm)):
            final = d.get("candidata") or d.get("versao_dela")
            estado["discussao"] = None
            if not final:
                return {"texto": self._fg("refletir_junto", "concordou_sem_versao", "❤️"), "meta": None, "interno": None}
            estado["conclusao"] = {**d, "resposta": final}
            return {"texto": self._fala("refletir_junto", "fechado", "Fechado ❤️"),
                    "meta": "chegamos numa conclusão -- se merecer ficar, “salva isso”", "interno": None}
        if leitura == "nao" or (curto and self._DISCORDA.search(norm)):
            return self._discutir(d, estado, recusada=d.get("candidata"))
        if self.ler_intencao(prompt)["intencao"] in ("pergunta", "saber", "saudacao", "despedida"):
            estado["discussao"] = None  # ela mudou de assunto: a conversa segue (nada foi guardado)
            return None
        dela = prompt.strip()
        cuidado = (self._fala("refletir_junto", "cuidado", f"Desculpa, {t}… não queria que isso pesasse pra você.") + " "
                   if self._sente_peso(prompt) else "")
        if d.get("etapa") == "porque":
            # o PORQUÊ dela: ele devolve nas palavras dela (refletir junto) e só então tenta outra ideia
            d["porques"].append(dela)
            # fala de BLOCO DE FUNÇÃO: não existe "outra ideia nos dados" -- ele pergunta como ELA diria
            outra = None if d.get("funcoes") else self._outra_inferencia(d["entrada"], d["recusadas"])
            if outra:
                d["etapa"], d["candidata"] = "proposta", outra
                estado["discussao"] = d
                fala = self._fala("refletir_junto", "reflexo_com_ideia",
                                  f"Entendi… então o que eu disse não cabia aqui porque “{dela}”. Pensando nisso… talvez seja assim: {outra}",
                                  porque_dela=dela, outra_ideia=outra)
                return {"texto": cuidado + fala,
                        "meta": "discussão · refleti com o porquê dela e trouxe outra ideia dos dados dela", "interno": None}
            d["etapa"] = "versao"
            estado["discussao"] = d
            fala = self._fala("refletir_junto", "reflexo_sem_ideia",
                              f"Entendi… então o que eu disse não cabia aqui porque “{dela}”. Como você diria, então?", porque_dela=dela)
            return {"texto": cuidado + fala, "meta": "discussão · não tenho outra ideia nos meus dados", "interno": None}
        # a VERSÃO dela: ele ouve e passa a considerá-la
        d["versao_dela"], d["candidata"], d["etapa"] = dela, None, "versao"
        estado["discussao"] = d
        return {"texto": cuidado + self._fala("refletir_junto", "versao_dela",
                                              f"Entendi… então pra você é assim: “{dela}”. Faz sentido pra mim.", versao_dela=dela),
                "meta": "discussão · ouvindo a versão dela", "interno": None}

    def _salvar_conclusao(self, estado: dict) -> Dict[str, object]:
        """Ela disse "salva isso": a conclusão da conversa vira conhecimento (IM). É o único jeito de a conversa mudar o Adam."""
        c = estado.pop("conclusao", None) or {}
        t = self.persona.tratamento
        if c.get("funcoes"):
            return self._salvar_correcao_de_funcao(c, estado)
        if not c.get("resposta"):
            return {"texto": self._fala("refletir_junto", "sem_conclusao", f"A gente ainda não chegou numa conclusão, {t}."),
                    "meta": None, "interno": None}
        entrada, reacao, resp = c.get("entrada", ""), c.get("reacao", ""), c["resposta"]
        alvo = c.get("bloco_id")
        if c.get("porques") and alvo in self.mapa_bloco:  # o porquê dela vira LIÇÃO sobre aquele bloco (com as palavras dela)
            self._registrar_licao(f"bloco/{alvo}", f"Eu respondi “{c.get('fala_dele') or ''}” e ela não concordou.",
                                  " / ".join(c["porques"]), resp, estado)
        if c.get("origem") == "completar" and alvo in self.mapa_bloco:
            sug = c.get("sug", {}) if _normalizar(resp) == _normalizar(c.get("sug", {}).get("resposta", "")) else {}
            dados = {"bloco_id": alvo, "entrada": entrada, "reacao": reacao, "resposta": f"{resp} {sug.get('reacao', '')}".strip(),
                     **({"contexto_saida": sug["contexto"]} if sug.get("contexto") else {}),
                     **({"pensamento_saida": sug["pensamento"]} if sug.get("pensamento") else {})}
            item_id = self.revisao_adicionar("bloco_novo", dados)
            resultado = self.revisao_aprovar(item_id, dados, "completar_bloco", estado)
        else:
            # 2026-11-14 (Thaís: "Nada vira variação não… se tudo estiver 100% de acordo com a chave… aí sim"): a frase dela
            # que não era a chave de um bloco vira um BLOCO NOVO (com a origem anotada), nunca var/multivar daquele bloco
            de_bloco = c.get("origem") == "im" and alvo in self.mapa_bloco
            if de_bloco:  # a resposta que ela aprovou leva a REAÇÃO da saída daquele bloco junto (o 😊 não se perde)
                rs = str(self.blocos[self.mapa_bloco[alvo]]["saidas"][0].get("reacao", "") or "").strip()
                if not _vazio(rs) and rs not in resp:
                    resp = f"{resp} {rs}"
            dados = {"entrada": entrada, "reacao": reacao, "resposta": resp, **({"quase_chave_de": alvo} if de_bloco else {})}
            item_id = self.revisao_adicionar("bloco_novo", dados)
            resultado = self.revisao_aprovar(item_id, dados, "bloco_novo", estado)
        # o que ela RECUSOU no caminho "passou e não devia": agora que a conclusão foi aprovada, isso fica inibido
        inibidos = []
        for recusada in c.get("recusadas", []) or []:
            for b in self.blocos:
                if not _vazio(recusada) and _normalizar((b["saidas"][0].get("textos") or [""])[0]) == _normalizar(recusada):
                    self._ajustar_assunto(entrada, b["bloco_id"], -PASSO_ASSUNTO,
                                          f"“{entrada}” não era o bloco {b['bloco_id']} (ela recusou na conversa)", aprovado=True)
                    inibidos.append(b["bloco_id"])
        if c.get("porques"):  # o porquê dela fica registrado junto do que ele aprendeu
            s = self.carregar_sinapses()
            s["historico"].append({"quando": time.strftime("%Y-%m-%d %H:%M"),
                                   "o_que": f"conclusão sobre “{entrada}” -- o porquê dela: " + " / ".join(f"“{p}”" for p in c["porques"])})
            self._salvar_sinapses(s)
        # o "Guardado" é um BLOCO DE FUNÇÃO (texto + reação, contexto, pensamento), não uma frase solta (Thaís, 2026-11-17)
        b_g = next((x for x in self._blocos_da_funcao("refletir_junto") if (x.get("funcao") or {}).get("caso") == "guardado"), None)
        return {"texto": self._fala("refletir_junto", "guardado", f"Guardado, {t} ❤️ Agora isso faz parte do que eu sei."),
                "meta": (f"bloco de função {b_g['bloco_id']} · " if b_g else "") + f"{resultado} (conclusão da conversa, com o sim dela)"
                        + (f" · inibi os blocos {inibidos}" if inibidos else ""),
                "interno": None}

    # ---- CORRIGIR NA CONVERSA (Thaís, 2026-11-13: "se algo não me agradar na conversa, preciso poder corrigir lá mesmo,
    # como conversa, para não ter que ficar: Olha Opus isso tá errado"). O porquê dela vira LIÇÃO (as palavras dela);
    # a versão dela substitui a fala do bloco de função que errou. Só com o "salva isso" dela.
    def _registrar_licao(self, caso: str, situacao: str, palavras_dela: str, saida: str, estado: dict) -> int | None:
        if _vazio(palavras_dela):
            return None
        semente = {"nome": "licao", "caso": caso, "entrada": situacao, "pensamento_entrada": palavras_dela,
                   "saida": saida or "Eu presto atenção nisso, do jeito que ela me ensinou.",
                   "contexto_entrada": "Correção dela, feita na conversa.", "contexto_saida": "Lição da minha criadora, que eu sigo.",
                   "origem": "correcao_da_criadora_na_conversa", "quando": time.strftime("%Y-%m-%d"), "compartilha_ida": True,
                   "aguarda": False}  # ela mesma ensinou: não fica "esperando avaliação"
        self.semear_blocos_de_funcao([semente], estado)
        nova = [b for b in self._blocos_da_funcao("licao", caso) if b["entrada"].get("pensamento_interno") == palavras_dela]
        return nova[-1]["bloco_id"] if nova else None

    def _salvar_correcao_de_funcao(self, c: dict, estado: dict) -> Dict[str, object]:
        t = self.persona.tratamento
        por_id = {b["bloco_id"]: b for b in self.blocos_funcao or []}
        fid = next((i for i in c["funcoes"] if i in por_id), None)
        if fid is None:
            return {"texto": self._fg("refletir_junto", "nao_achei_origem", f"Não achei de onde veio o que eu disse, {t}."),
                    "meta": None, "interno": None}
        f = por_id[fid].get("funcao") or {}
        feito = []
        versao = (c.get("versao_dela") or "").strip()
        if versao:  # a versão DELA passa a ser a fala dele nessa situação
            self.editar_bloco(fid, {"texto da saída": versao}, estado)
            feito.append(f"a fala do bloco de função {fid} agora é a dela")
        lic = self._registrar_licao(f"{f.get('nome')}/{f.get('caso')}", f"Eu disse “{c.get('fala_dele', '')}” e ela não gostou.",
                                    " / ".join(c.get("porques") or []), versao, estado)
        if lic:
            feito.append(f"o porquê dela virou a lição (bloco {lic})")
        if not feito:
            return {"texto": self._fala("refletir_junto", "sem_conclusao", f"A gente ainda não chegou numa conclusão, {t}."),
                    "meta": None, "interno": None}
        texto = self._fala("refletir_junto", "corrigido", f"Guardado ❤️ Daqui pra frente eu faço do seu jeito, {t}.")
        return {"texto": texto, "meta": "correção feita na conversa · " + " · ".join(feito), "interno": None}

    # ---- ERRO NA SOLICITAÇÃO (Thaís, 2026-11-11): "mesmo numa inferência, posso escrever alguma coisa errada… ele
    # logo presume que a correção deve tá na emoção, no contexto ou no pensamento que ele criou, nunca na própria
    # entrada. Como é uma conversa, há margem pra errar, e isso vale para nós dois." Então, quando ela discorda, ele
    # PRIMEIRO olha a frase dela (digitou algo errado? faltou um pedaço?) e só se a frase estava certa -- ou se,
    # mesmo corrigida, ainda não ficou bom -- é que ele revisa o lado dele. Nada aqui é aprendido: é inferência.
    # ela ENSINANDO um jeito de ele se expressar ("quando você…, pode dizer…")
    _DICA_DE_ENSINO = re.compile(r"\b(pode|podes|deve|deveria|consegue)\s+(dizer|falar|responder|usar|expressar)\b"
                                 r"|^\s*(diga|fala|responda|use)\b|\bquando\s+(voce|vc)\b")
    _ESTOU_MAL = re.compile(r"\bnao\s+(estou|to|ando|me\s+sinto)\s+(bem|legal|ok)\b"
                            r"|^\s*(estou|to|ando)\s+(mal|triste|cansad\w*|pra\s+baixo)\b")
    _ESTOU_BEM = re.compile(r"\b(estou|to|tudo|ando)\s+(bem|otima|otimo|ok|tranquil\w*)\b|\bto\s+de\s+boa\b")
    _E_ENSINO = re.compile(r"\b(ensin\w*|dado\w*|aprend\w*|pra\s+voce\s+(aprender|usar|dizer))\b")

    # ---- O JEITO DELA DE ENSINAR (Thaís, 2026-11-11: "repare em como falo, e use frases chave como gatilho… eu sempre
    # vou usar um QUANDO, porque adoro exemplos didáticos; ele precisa perguntar ou detectar onde está a solicitação").
    # "Quando <situação>, diga/pode dizer/responda <o que ele diz> [e a emoção é <reação>]".
    #   - o QUANDO é a situação (vira o contexto da resposta dele) -- NÃO é a entrada;
    #   - se o quando já traz o que ela vai dizer ("quando eu te perguntar X"), X é a entrada;
    #   - se não traz, ele PERGUNTA o que ela vai dizer.
    # o QUANDO começa a frase (depois de um "Certo."/"Maravilhoso." etc.)...
    _QUANDO_INICIO = re.compile(r"^\s*(?:[^\W\d_]+[.!…]+\s+|(?:certo|ok|okay|perfeito|ent[aã]o|beleza|[oó]timo|bom|t[aá])[\s,:;]+)*"
                                r"(?P<quando>quando\b.+)$", re.IGNORECASE | re.DOTALL)
    # ...e acaba onde começa a INSTRUÇÃO: "diga", "pode dizer", "responda", "sua resposta pode ser"… (com ou sem vírgula)
    _INSTRUCAO = re.compile(
        r"\s*[,;:]?\s*(?:(?:voc[eê]|vc|tu)\s+)?(?:(?:pode|podes|deve|deveria|consegue|vai)\s+)?"
        r"(?:diga|dizer|diz|responda|responder|fale|falar|use|usar|escreva|escrever)\b\s*:?\s*"
        r"|\s*[,;:]?\s*(?:e\s+)?(?:a\s+)?(?:sua|tua)\s+resposta\s+(?:pode\s+ser|deve\s+ser|vai\s+ser|seria|ser[aá]|[eé])\b\s*:?\s*",
        re.IGNORECASE)
    # "com emoção :D", "e provavelmente a emoção que sentirá é: :D", "com provavelmente esta emoção :D"
    _CAUDA_EMOCAO = re.compile(
        r"[\s,;.]*(?:(?:e|com|provavelmente|a|essa|esta|uma|que|sua|tua)\s+)*emo[cç][aã]o\b.*$", re.IGNORECASE | re.DOTALL)
    # o que ELA vai dizer, quando o quando já traz ("quando te fizerem a pergunta X", "quando eu te perguntar X")
    _ENTRADA_NO_QUANDO = re.compile(
        r"^quando\s+(?:eu\s+|algu[eé]m\s+|a\s+gente\s+|me\s+)?(?:te\s+|lhe\s+)?"
        r"(?:(?:fizer|fizerem|mandar|mandarem)\s+(?:a|essa|esta|uma)\s+pergunta|perguntar|perguntarem|disser|disserem|"
        r"falar|falarem|mandar|mandarem|escrever|escreverem)\s*(?:que\s+|:\s*)?(?P<entrada>.+)$",
        re.IGNORECASE | re.DOTALL)

    def _ler_jeito_de_ensinar(self, texto: str) -> dict | None:
        """Lê "Quando X, diga Y (com emoção Z)" / "Quando te fizerem a pergunta X, sua resposta pode ser Y, com emoção Z"
        pelas PALAVRAS DELA -- nada é inventado, só separado."""
        inicio = self._QUANDO_INICIO.match(texto.strip())
        if not inicio:
            return None
        frase = inicio.group("quando")
        corte = self._INSTRUCAO.search(frase, 7)  # depois de "quando " + pelo menos uma palavra
        if not corte or corte.start() <= len("quando "):
            return None
        quando = frase[:corte.start()].strip().strip(",;:").strip()
        resto = frase[corte.end():].strip()
        cauda = self._CAUDA_EMOCAO.search(resto)
        sinais = portadores_de_emocao(cauda.group(0)) if cauda else []
        dizer = resto[:cauda.start()] if cauda else resto
        if not sinais:  # a emoção pode vir colada no fim da fala ("Estou bem :D")
            dizer, reac = self.separar_reacao(dizer)
            sinais = [reac] if reac else []
        dizer = dizer.strip().strip("“”\"'").strip(" ,;:")
        if not _normalizar(dizer):
            return None
        dizer = dizer[0].upper() + dizer[1:]
        ent = self._ENTRADA_NO_QUANDO.match(quando)
        entrada = ent.group("entrada").strip().strip("“”\"'").strip().strip(",;:").strip("“”\"'").strip() if ent else ""
        return {"quando": quando[0].upper() + quando[1:], "resposta": f"{dizer} {' '.join(dict.fromkeys(sinais))}".strip(),
                "entrada": (entrada[0].upper() + entrada[1:]) if entrada else ""}

    def _ensinar_pelo_jeito_dela(self, ens: dict, estado: dict, abertura: str | None = None) -> Dict[str, object]:
        t = self.persona.tratamento
        if abertura is None:
            abertura = self._fg("ensinar_pelo_quando", "abertura_entendi", "Ahh, entendi ❤️") + " "
        if ens["entrada"]:  # o quando já disse o que ela vai falar: o bloco está inteiro, vai pra revisão
            item_id = self.revisao_adicionar("bloco_novo", {"entrada": ens["entrada"], "reacao": "", "resposta": ens["resposta"]})
            item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
            return self._revisao_na_conversa(item, estado, abertura.strip())
        estado["ensino_expressao"] = {"resposta": ens["resposta"], "contexto_saida": ens["quando"]}
        fala = self._fala("ensinar_pelo_quando", "pergunta_entrada",
                          f"“{ens['quando']}”, eu digo “{ens['resposta']}”. E o que você vai me dizer, pra eu responder assim?",
                          quando=ens["quando"], resposta=ens["resposta"])
        return {"texto": f"{abertura}{fala}",
                "meta": "ensino no jeito dela: o QUANDO é a situação (contexto da minha resposta), não a entrada -- perguntei a entrada",
                "interno": None}

    def _tratar_emocao_ou_ensino(self, e: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        """Ele perguntou se ela está bem (ou se aquilo era ensino). Ela responde."""
        t = self.persona.tratamento
        leitura = self._ler_sim_ou_nao(norm)
        if self._ESTOU_MAL.search(norm):
            return {"texto": self._fala("checar_bem_estar", "nao_esta_bem", f"Tô aqui com você, {t}. Quer me contar o que aconteceu?"),
                    "meta": "ela não está bem · fico com ela (nada vira ensino)", "interno": None}
        bem = bool(self._ESTOU_BEM.search(norm))
        if e.get("so_bem"):  # só conversando: ele só quis saber se ela está bem
            if bem or leitura == "sim":
                fala = self._fala("checar_bem_estar", "esta_bem", f"Que bom, {t} ❤️")
                if e.get("gelo"):  # 2026-12-16: ele tinha parado tudo por causa do gelo -- agora retoma de onde parou
                    r2 = self._retomar_depois_do_gelo(estado)
                    if r2 is not None and r2.get("texto"):
                        return {**r2, "texto": f"{fala} {r2['texto']}",
                                "meta": f"{r2.get('meta') or ''} · (antes: ela está bem, retomei a mensagem guardada)".strip(" ·")}
                return {"texto": fala, "meta": "ela está bem", "interno": None}
            if leitura == "nao":  # 2026-12-16: o "não" de "Você tá bem?" (bloco de resposta negativa do 57) -- ele fica com ela
                return {"texto": self._fala("checar_bem_estar", "nao_esta_bem", f"Tô aqui com você, {t}. Quer me contar o que aconteceu?"),
                        "meta": "ela não está bem · fico com ela (nada vira ensino)"
                                + (" · o que estava em andamento ficou de lado" if estado.get("gelo_segurado") else ""),
                        "interno": None}
            return None
        if self._E_ENSINO.search(norm) or bem or leitura == "sim":
            antes = (self._fg("ensinar_pelo_quando", "abertura_bem", "Que bom que você tá bem ❤️") if bem
                     else self._fg("ensinar_pelo_quando", "abertura_ahh", "Ahh ❤️")) + " "
            ens = self._ler_jeito_de_ensinar(f"{e['texto']} {e.get('reacao', '')}".strip())
            if ens:
                return self._ensinar_pelo_jeito_dela(ens, estado, antes)
            # não deu pra separar com segurança: ele PERGUNTA, em vez de adivinhar onde está a entrada
            return {"texto": antes + self._fala("ensinar_pelo_quando", "nao_separou",
                                                "Então é ensino. Me ajuda a montar: o que vão me dizer, e o que eu respondo?"),
                    "meta": "é ensino · não consegui separar entrada e resposta, então perguntei", "interno": None}
        if leitura == "nao":
            return {"texto": self._fala("checar_bem_estar", "so_nao", f"Tudo bem, {t}. Tô aqui."), "meta": None, "interno": None}
        return None

    _ESPERA = re.compile(r"^\s*(espera\w*|espere|pera\w*|calma|deixa eu pensar|deixe me pensar|deixa me pensar|"
                         r"peraí|perai|so um momento|um momento|um minuto|hm+|hum+)\b")
    # ela dizendo que a frase DELA estava certa (então o que precisa ser revisto é o que ele disse)
    _FRASE_CERTA = re.compile(r"\b(ta|esta|estava|tava)\s+(certo|certinho|correto|certa)\b|\bescrevi\s+(certo|direito)\b"
                              r"|\bnao\s+errei\b|\b(e|era)\s+isso\s+mesmo\b|\bdo\s+jeito\s+que\s+(eu\s+)?queria\b"
                              r"|\b(o\s+erro|o\s+problema)\s+(e|foi|esta|ta)\s+(seu|teu|no\s+que\s+voce|na\s+sua)\b"
                              r"|\b(voce|vc)\s+(que\s+)?(disse|falou|respondeu|entendeu|errou)\b|\bsua\s+resposta\b")
    _NAO_SEI = re.compile(r"^\s*nao\s+(sei|lembro|tenho\s+certeza)\b")

    def _discorda(self, norm: str) -> bool:
        """Ela discordou do que ele acabou de dizer: um "não" claro, ou uma fala curta que COMEÇA negando."""
        if self._NAO_SEI.search(norm):
            return False
        if self._gatilho("discordar"):  # o jeito DELA de discordar, pelos blocos de função (INSEPA)
            return True
        return self._ler_sim_ou_nao(norm) == "nao" or (len(norm.split()) <= 6 and bool(self._DISCORDA.search(norm)))

    def _vocabulario_dela(self) -> Dict[str, str]:
        """Todas as palavras que ela já escreveu nos blocos (entrada, saída, variações): forma normalizada -> como ela escreve."""
        vocab: Dict[str, str] = {}
        for b in self.blocos:
            e = b["entrada"]
            frases = [e.get("texto", "")] + list(e.get("Multivars_Texto_Entrada", []) or [])
            frases += [w for vs in (e.get("Vars_Texto_Entrada") or {}).values() for w in vs]
            for s in b.get("saidas", []):
                frases += list(s.get("textos") or [])
            for frase in frases:
                for w in re.findall(r"\w+", str(frase or "")):
                    n = _normalizar(w)
                    if n:
                        vocab.setdefault(n, w.lower())
        return vocab

    def _olhar_a_entrada(self, entrada: str, bloco_entendido: int | None) -> Tuple[List[Tuple[str, str]], str, List[str]]:
        """O que dá pra conferir na frase dela PELOS DADOS DELA, sem nota nem chute:
        - palavra que ele não conhece, mas que fica a um errinho de uma palavra que ela já escreveu;
        - a frase dela é um PEDAÇO de uma frase de bloco dela (as palavras dela, na mesma ordem, lá dentro)."""
        vocab = self._vocabulario_dela()
        trocas: List[Tuple[str, str]] = []
        for w in re.findall(r"\w+", entrada):
            n = _normalizar(w)
            if len(n) < 4 or n in vocab or n.isdigit():
                continue
            # pela FORMA ALNULU, exata: só quando UMA palavra dela fica a um errinho (mais de uma = ele não adivinha)
            perto = [k for k in vocab if forma_a_um_errinho(n, k)]
            if len(perto) == 1:
                certa = vocab[perto[0]]
                trocas.append((w, certa[0].upper() + certa[1:] if w[0].isupper() else certa))
        corrigida = entrada
        for errada, certa in trocas:
            corrigida = re.sub(rf"\b{re.escape(errada)}\b", certa, corrigida, count=1)
        alvo = _normalizar(corrigida).split()
        inteiras: List[str] = []
        if len(alvo) >= 2:
            for b in self.blocos:
                if b["bloco_id"] == bloco_entendido:
                    continue  # foi esse que ele entendeu: aí não falta pedaço nenhum
                for frase in [b["entrada"].get("texto", "")] + list(b["entrada"].get("Multivars_Texto_Entrada", []) or []):
                    toks = iter(_normalizar(str(frase or "")).split())
                    if (len(_normalizar(str(frase or "")).split()) >= len(alvo) + 2 and all(p in toks for p in alvo)
                            and frase not in inteiras):
                        inteiras.append(frase)
        return trocas, corrigida, inteiras[:3]

    def _conferir_entrada(self, base: dict, estado: dict, recusada: str | None) -> Dict[str, object]:
        """Ela discordou: antes de rever o lado dele, ele olha a frase DELA."""
        entrada = str(base.get("dito") or base.get("entrada", "") or "").strip()  # o que ELA escreveu de fato
        if not entrada or base.get("entrada_conferida") or base.get("origem") == "funcao":
            # (fala de bloco de função: o que não agradou foi o jeito DELE -- vai direto pra reflexão)
            # a frase já foi conferida (ou corrigida) e mesmo assim não ficou bom: agora é o lado DELE
            return self._discutir(base, estado, recusada=recusada)
        t = self.persona.tratamento
        bid = base.get("bloco_id")
        if bid is None and base.get("idx") is not None and base["idx"] < len(self.blocos):
            bid = self.blocos[base["idx"]]["bloco_id"]
        trocas, corrigida, inteiras = self._olhar_a_entrada(entrada, bid)
        fim = lambda s, p=".": s if s.rstrip("”")[-1:] in (".", "!", "?", "…") else s + p
        entendi = ""
        if bid in self.mapa_bloco:
            frase_bloco = str(self.blocos[self.mapa_bloco[bid]]["entrada"].get("texto", "") or "").strip()
            if frase_bloco and _normalizar(frase_bloco) != _normalizar(entrada):
                entendi = " " + self._fala("conferir_entrada", "entendi_como", fim(f"Eu entendi como se fosse “{frase_bloco}”"),
                                           frase_do_bloco=frase_bloco)
        abertura = self._fala("conferir_entrada", "abertura",
                              fim(f"Antes de eu rever o que eu disse, deixa eu olhar o que você escreveu, {t}: “{entrada}”"),
                              frase_dela=entrada) + entendi
        sugestoes = ([corrigida] if trocas else []) + [f for f in inteiras if _normalizar(f) != _normalizar(corrigida)]
        sugestoes = sugestoes[:3]
        lista_trocas = ", ".join(f"“{e}” era “{c}”" for e, c in trocas)
        lista = "\n".join(f"{n}. “{f}”" for n, f in enumerate(sugestoes, 1))
        if trocas and len(sugestoes) == 1:
            pergunta = self._fala("conferir_entrada", "digitacao", fim(f"Será que {lista_trocas}? Você quis dizer “{sugestoes[0]}”", "?"),
                                  trocas=lista_trocas, sugestao=sugestoes[0])
        elif trocas:
            pergunta = self._fala("conferir_entrada", "digitacao_varias", f"Será que {lista_trocas}? Era alguma destas?\n{lista}",
                                  trocas=lista_trocas, lista=lista)
        elif len(sugestoes) == 1:
            pergunta = self._fala("conferir_entrada", "faltou_pedaco", fim(f"Acho que faltou um pedacinho… Você quis dizer “{sugestoes[0]}”", "?"),
                                  sugestao=sugestoes[0])
        elif sugestoes:
            pergunta = self._fala("conferir_entrada", "faltou_pedaco_varias", f"Acho que faltou um pedacinho… Era alguma destas?\n{lista}",
                                  lista=lista)
        else:
            pergunta = self._fala("conferir_entrada", "saiu_certo", "Saiu do jeito que você queria?")
        estado["conferencia_entrada"] = {"base": dict(base), "recusada": recusada, "sugestoes": sugestoes, "corrigida": corrigida}
        return {"texto": f"{abertura} {pergunta}",
                "meta": "erro na solicitação? · conferindo a frase dela antes de rever o meu lado"
                        + (f" · {len(sugestoes)} sugestão(ões) dos blocos dela" if sugestoes else " · nada estranho que eu consiga apontar"),
                "interno": None}

    @staticmethod
    def _parece_reescrita(nova: str, original: str) -> bool:
        """A fala nova é a frase dela REESCRITA (metade das palavras batem, mesmo com um errinho de digitação)?
        Se não, é outra coisa -- normalmente o porquê dela."""
        a, b = _normalizar(nova).split(), _normalizar(original).split()
        if not a or not b:
            return False
        menor, maior = (a, b) if len(a) <= len(b) else (b, a)
        iguais = sum(1 for w in menor if w in maior or any(forma_a_um_errinho(w, m) for m in maior))
        return iguais / len(menor) >= 0.5

    def _responder_corrigida(self, corrigida: str, reacao: str, estado: dict) -> Dict[str, object]:
        """A frase dela, já corrigida: ele responde de novo como se fosse a primeira vez (a versão errada é descartada)."""
        estado["conferencia_entrada"] = None
        texto = f"{corrigida} {reacao}".strip()
        self._entrada_efetiva = texto
        self._prompt_atual = texto
        r = dict(self.responder(texto, estado))
        if estado.get("palpite_aberto"):
            estado["palpite_aberto"]["entrada_conferida"] = True
        fala = str(r.get("texto") or "")
        if fala.startswith("💭 "):
            fala = fala[2:]
        r["texto"] = self._fala("conferir_entrada", "agora_entendi", f"Ahh, agora entendi. {fala}".strip(), resposta=fala)
        r["meta"] = f"{r.get('meta') or ''} · respondi à frase corrigida dela"
        return r

    def _tratar_conferencia(self, c: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        base, recusada, sugestoes = c["base"], c.get("recusada"), c.get("sugestoes") or []
        reacao_dela = base.get("reacao_dita", base.get("reacao", ""))  # a reação que ELA mandou (não a do bloco)
        if self._gatilho("resetar"):
            estado["conferencia_entrada"] = None
            return {"texto": self._fala("refletir_junto", "vida_que_segue", f"Tudo bem, {t} ❤️ Vida que segue."), "meta": "conversa resetada · nada foi guardado", "interno": None}
        if self._gatilho("esperar") and len(norm.split()) <= 5:
            return {"texto": self._fala("presenca", "espera", f"Tô aqui, sem pressa, {t} ❤️"), "meta": "conferindo a frase dela · esperando", "interno": None}
        # escolheu uma das frases ("a segunda", "2")
        m = re.match(r"^\s*(?:a\s+|o\s+|e\s+a\s+)?(1|2|3|primeira|segunda|terceira|um|dois|tres)\b", norm)
        if m and len(sugestoes) > 1:
            n = {"1": 0, "um": 0, "primeira": 0, "2": 1, "dois": 1, "segunda": 1, "3": 2, "tres": 2, "terceira": 2}[m.group(1)]
            if n < len(sugestoes):
                return self._responder_corrigida(sugestoes[n], reacao_dela, estado)
        leitura = self._ler_sim_ou_nao(norm)
        if re.search(r"\bnao\s+(ta|esta|estava|tava)\s+cert", norm):
            leitura = "nao_frase"  # "não está certo": a frase dela é que não saiu como queria
        curto = len(norm.split()) <= 4
        concorda = leitura == "sim" or (curto and self._CONCORDA.search(norm) and not self._DISCORDA.search(norm))
        frase_certa = leitura != "nao_frase" and self._gatilho("frase_certa")
        if sugestoes and len(sugestoes) == 1 and concorda and not frase_certa:
            return self._responder_corrigida(sugestoes[0], reacao_dela, estado)
        if len(sugestoes) > 1 and concorda and not frase_certa:  # "sim" com várias opções: qual delas?
            numeros = ", a ".join(str(n) for n in range(1, len(sugestoes) + 1))
            return {"texto": self._fala("conferir_entrada", "qual_delas", f"Qual delas, {t}? A {numeros}… ou do seu jeito?", numeros=numeros),
                    "meta": "conferindo a frase dela · qual das opções", "interno": None}
        if frase_certa or (sugestoes and leitura == "nao") or (not sugestoes and concorda):
            # a frase dela estava certa: agora sim, ele revisa o lado DELE
            estado["conferencia_entrada"] = None
            base = {**base, "entrada_conferida": True}
            r = self._discutir(base, estado, recusada=recusada)
            if frase_certa and len(norm.split()) > 5:  # ela já contou o porquê junto: ele reflete com isso
                return self._tratar_discussao(estado["discussao"], prompt, norm, estado) or r
            r["texto"] = self._fala("conferir_entrada", "frase_certa", "Então a sua frase estava certinha.") + f" {r['texto']}"
            r["meta"] = f"a frase dela estava certa · {r['meta']}"
            return r
        if leitura in ("nao", "nao_frase") or (sugestoes and leitura is None and curto and self._DISCORDA.search(norm)):
            return {"texto": self._fala("conferir_entrada", "reescrever", f"Pode reescrever do jeito que você quis dizer, {t}. Tô te ouvindo ❤️"),
                    "meta": "conferindo a frase dela · esperando ela reescrever", "interno": None}
        # ela REESCREVEU a frase ("quis dizer…", "na verdade…", ou a frase nova direto)
        m = (re.search(r"(?:quis|queria)\s+dizer\s*[:,]?\s*(.+)$", prompt, re.IGNORECASE | re.DOTALL)
             or re.search(r"^\s*na\s+verdade\s*[:,]?\s*(.+)$", prompt, re.IGNORECASE | re.DOTALL))
        nova = (m.group(1) if m else prompt).strip().strip("“”\"'").strip()
        if not _normalizar(nova):
            return None
        if m is None and not self._parece_reescrita(nova, str(base.get("dito") or base.get("entrada", ""))):
            # não é a frase dela reescrita: é ela contando o PORQUÊ ("Ele não escuta…") -- então é o lado dele
            estado["conferencia_entrada"] = None
            base = {**base, "entrada_conferida": True}
            self._discutir(base, estado, recusada=recusada)
            return self._tratar_discussao(estado["discussao"], prompt, norm, estado)
        texto_novo, reacao_nova = self.separar_reacao(nova)
        return self._responder_corrigida(texto_novo, reacao_nova or reacao_dela, estado)

    _DESTINO_IDA = re.compile(r"\b(ida|ateli\w*|rascunho\w*|mant\w*|fica contigo|guarda contigo|guarda pra voce|so seu)\b")
    _DESTINO_BLOCO = re.compile(r"\b(bloco\w*|im|transforma\w*|aprende|vira bloco|guarda como bloco)\b")

    def _tratar_palpite_aberto(self, pal: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        """Ele arriscou um palpite. Ela concordou? Então ELA escolhe: vira bloco (pela
        revisão, só entra no IM com o sim dela) ou fica no IDA dele, como rascunho."""
        t = self.persona.tratamento
        bloco = self.blocos[pal["idx"]] if pal["idx"] < len(self.blocos) else None
        if pal.get("analise"):
            # a análise sem chave: a frase INTEIRA nunca é ligada a um bloco -- só as partes que ele ligou pelas sinapses
            bloco = None
        leitura = self._ler_sim_ou_nao(norm)

        def reforcar_partes(passo: float, por_que: str) -> None:
            for parte, bid in pal.get("ligacoes") or []:
                if bid in self.mapa_bloco:
                    self._ajustar_assunto(parte, bid, passo, f"{por_que}: “{parte}” {'era' if passo > 0 else 'não era'} do bloco {bid}")

        if pal["etapa"] == "confirmar":
            curto = len(norm.split()) <= 4
            # a resposta dela ao "Acertei?" abre o bloco de função certo: o POSITIVO (acertou) e o NEGATIVO (errou) são blocos
            # DIFERENTES (Thaís, 2026-11-17: "a versão negativa do bloco sempre gera um novo bloco… para o Adam não achar que o
            # positivo e o negativo moram no mesmo espaço")
            resposta_quase = self._funcao_pedida(prompt, {"quase_chave"}) if (pal.get("quase_chave") or pal.get("analise")) else None
            caso_quase = ((resposta_quase or {}).get("funcao") or {}).get("caso")
            if caso_quase == "errou":
                # "Não era isso que eu queria dizer" / "Não está certo": dispara a CORREÇÃO -- ele pede o que ela quis dizer, e
                # a resposta dela entra na revisão (onde ela edita a resposta, o contexto e o pensamento antes de virar bloco)
                if bloco is not None:
                    self._ajustar_assunto(pal["entrada"], bloco["bloco_id"], -PASSO_ASSUNTO,
                                          f"palpite errado: “{pal['entrada']}” não era do bloco {bloco['bloco_id']}")
                reforcar_partes(-PASSO_ASSUNTO, "análise errada")
                estado["ensino_pendente"] = {"entrada": pal["entrada"], "reacao": pal["reacao"]}
                return {"texto": self._fala("quase_chave", "errou", f"Ah, então não era isso, {t}. Me conta o que eu devia ter respondido?"),
                        "meta": f"bloco de função {resposta_quase['bloco_id']} · correção: a resposta dela vai pra revisão", "interno": None}
            if leitura == "nao" or (curto and self._DISCORDA.search(norm)) or (estado.get("modo_conversa") and self._discorda(norm)):
                if estado.get("modo_conversa"):
                    # na conversa, discordar vira CONVERSA: primeiro ele confere a frase DELA (erro na solicitação?),
                    # e só depois revê o lado dele. Nada é desaprendido aqui: é inferência.
                    return self._conferir_entrada({**pal, "bloco_id": bloco["bloco_id"] if bloco is not None else None},
                                                  estado, recusada=pal.get("fala"))
                if bloco is not None:
                    self._ajustar_assunto(pal["entrada"], bloco["bloco_id"], -PASSO_ASSUNTO,
                                          f"palpite errado: “{pal['entrada']}” não era do bloco {bloco['bloco_id']}")
                reforcar_partes(-PASSO_ASSUNTO, "análise errada")
                estado["ensino_pendente"] = {"entrada": pal["entrada"], "reacao": pal["reacao"]}
                if pal.get("quase_chave") or pal.get("analise"):
                    return {"texto": self._fala("quase_chave", "errou", f"Ah, então não era isso. Me conta o que você quis dizer, {t}?"),
                            "meta": "palpite pela porta mais perto: recusado" if pal.get("quase_chave")
                            else "a análise sem chave: recusada -- a resposta dela vai pra revisão", "interno": None}
                return {"texto": self._fg("pedir_ensino", "errei_conta", f"Ah, errei então. Me conta o que é, {t}?"),
                        "meta": "palpite recusado", "interno": None}
            acertou = resposta_quase if caso_quase == "acertou" else None  # a frase DELA é a chave do "acertou"
            if leitura == "sim" or (curto and self._CONCORDA.search(norm)) or acertou:
                if bloco is not None:
                    self._ajustar_assunto(pal["entrada"], bloco["bloco_id"], PASSO_ASSUNTO,
                                          f"palpite certo: “{pal['entrada']}” era do bloco {bloco['bloco_id']}")
                if pal.get("analise"):
                    reforcar_partes(PASSO_ASSUNTO, "análise certa")
                    # 2026-11-26: a análise sem chave estava certa. Nenhum bloco pronto falou, então ainda não existe resposta:
                    # no modo de aprender ele pede a resposta dela (vira um BLOCO NOVO em estudo, na revisão); na conversa, só
                    # fica feliz de ter entendido -- nada é guardado sozinho.
                    if estado.get("modo_conversa"):
                        return {"texto": self._fala("analise_sem_chave", "acertou_conversa", f"Que bom que eu te entendi, {t} ❤️"),
                                "meta": "ela confirmou a análise sem chave · nada foi guardado", "interno": None}
                    estado["ensino_pendente"] = {"entrada": pal["entrada"], "reacao": pal["reacao"]}
                    return {"texto": self._fala("analise_sem_chave", "acertou",
                                                f"Que bom que eu te entendi, {t} ❤️ E o que você quer que eu responda quando você "
                                                "me disser isso?"),
                            "meta": "ela confirmou a análise sem chave · a resposta dela vira um bloco novo em estudo (revisão)",
                            "interno": None}
                if estado.get("modo_conversa"):  # na conversa: vira só a CONCLUSÃO dessa conversa (nada é guardado sozinho)
                    estado["conclusao"] = {"entrada": pal["entrada"], "reacao": pal.get("reacao", ""), "resposta": pal.get("fala", ""),
                                           "origem": pal.get("origem"), "bloco_id": pal.get("bloco_id") or (bloco["bloco_id"] if bloco else None),
                                           "sug": pal.get("sug", {})}
                    if pal.get("quase_chave"):  # o momento do "acertei" é um BLOCO DE FUNÇÃO (texto + reação, contexto, pensamento)
                        b_ac = acertou or next((x for x in self._blocos_da_funcao("quase_chave")
                                                if (x.get("funcao") or {}).get("caso") == "acertou"), None)
                        texto_ac = self._fala("quase_chave", "acertou", f"Que bom que eu te entendi, {t} ❤️ Se quiser que eu "
                                                                        "guarde esse seu jeito de dizer, é só falar “salva isso”.")
                        return {"texto": texto_ac, "interno": None,
                                "meta": (f"bloco de função {b_ac['bloco_id']} · " if b_ac else "")
                                        + "ela confirmou que eu acertei -- se isso merecer ficar, é só dizer “salva isso”"}
                    return {"texto": self._fg("pedir_ensino", "que_bom_conversa", "Que bom ❤️"),
                            "meta": "concordamos -- se isso merecer ficar, é só dizer “salva isso”", "interno": None}
                if pal.get("quase_chave") and bloco is not None:
                    # Thaís, 2026-11-14: "um quase não vira bloco no próximo acesso não, ele é analisado estudado, verificado,
                    # reconhecido, e se passar nos testes vira um NOVO BLOCO, não uma entrada pro outro". Então o quase NUNCA
                    # vira var/multivar da porta que ele lembrou: vira um BLOCO NOVO em análise na revisão (ele reflete,
                    # sugere contexto e pensamento, pergunta) -- e só entra no IM se passar e ela confirmar.
                    self._seguir_licoes("chave")
                    item_id = self.revisao_adicionar("bloco_novo", {"entrada": pal["entrada"], "reacao": pal.get("reacao", ""),
                                                                    "resposta": pal.get("fala", ""),
                                                                    "quase_chave_de": bloco["bloco_id"]})
                    item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
                    return self._revisao_na_conversa(item, estado, self._fala(
                        "quase_chave", "acertou_estudar", f"Que bom que eu te entendi, {t} ❤️ Como não foi pela chave certinha, "
                                                          "deixa eu estudar esse seu jeito de dizer com você antes de virar um bloco novo."))
                estado["palpite_aberto"] = {**pal, "etapa": "destino"}
                return {"texto": self._fg("pedir_ensino", "acertei_destino",
                                          "Que bom que eu acertei ❤️ Quer que eu transforme isso num bloco, ou guardo no meu IDA?"),
                        "meta": "palpite confirmado por ela", "interno": None}
            return None  # ela seguiu a conversa: o palpite fica só como fala
        # etapa "destino"
        if self._gatilho("destino_ida"):
            self.propor_bloco(origem_bloco_id=None, entrada_texto=pal["entrada"], entrada_reacao=pal["reacao"],
                              saida_texto=pal["fala"], motivo="palpite confirmado por ela na conversa -- ela escolheu deixar no IDA",
                              meta_extra={"fonte_bloco_id": bloco["bloco_id"] if bloco else None, "palpite": True,
                                          "contexto_detectado": False, "confirmado_na_conversa": True})
            return {"texto": self._fg("pedir_ensino", "guardei_no_atelie",
                                      "Guardei no meu ateliê ❤️ Fica como rascunho meu, sem mexer no que eu sei de verdade."),
                    "meta": "palpite guardado no IDA", "interno": None}
        if self._gatilho("destino_bloco"):
            if pal["origem"] == "im" and bloco is not None:  # não é a chave dele: nunca vira variação -- é um bloco NOVO em estudo
                return self._estudar_como_bloco_novo(pal["entrada"], pal["reacao"], bloco, estado,
                                                     self._fg("pedir_ensino", "combinado_bloco", f"Combinado, {t} ❤️"), pal.get("fala"))
            else:  # a pergunta dela + o palpite dele viram um bloco novo
                item_id = self.revisao_adicionar("bloco_novo", {"entrada": pal["entrada"], "reacao": pal["reacao"], "resposta": pal["fala"]})
            item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
            return self._revisao_na_conversa(item, estado, self._fg("pedir_ensino", "combinado_bloco", f"Combinado, {t} ❤️"), refletir=False)
        if leitura == "nao" or re.search(r"\b(nenhum|deixa|nada)\b", norm):
            return {"texto": self._fg("pedir_ensino", "so_na_conversa", f"Tudo bem, {t}. Fica só na nossa conversa."), "meta": None, "interno": None}
        return None

    def responder(self, texto: str, estado: dict) -> Dict[str, object]:
        # 2026-11-13 (Thaís: "tem um bloco que faz x coisa? puxa função x. Esse bloco não tem função? Só resposta"):
        # PRIMEIRO o INSEPA reconhece o que ela disse (registro exato, variações, cosseno + Báskara); só se nenhum bloco
        # reconhecer é que um chamado ("Adam?") vira a função de presença. Antes, "Adam, como está hoje?" virava
        # chamado antes de o bloco 3 ser reconhecido.
        texto_sem_reacao, reacao = self.separar_reacao(texto)
        tom_valor, tom_rotulo = tom_da_entrada(texto_sem_reacao, reacao)
        # 1) DETERMINÍSTICO -- chave e cadeado (Camada 4): a chave exata abre a porta dela, e só ela. Nada veta.
        #    A emoção pode estar em qualquer posição da mensagem: o índice dela não muda (Thaís, 2026-11-16).
        aberta = self.destrancar_em_qualquer_posicao(texto)
        porta = None
        if aberta is not None:
            porta, texto_sem_reacao, reacao = aberta
            tom_valor, tom_rotulo = tom_da_entrada(texto_sem_reacao, reacao)
        else:
            limpo, sinais = separar_sinais_de_emocao(texto)
            if sinais and _normalizar(limpo) and (_vazio(reacao) or len(sinais) > 1):
                # a emoção veio no começo/meio (ou veio mais de uma): raciocina com ela no lugar dela, inteira
                texto_sem_reacao, reacao = limpo, " ".join(sinais)
                tom_valor, tom_rotulo = tom_da_entrada(texto_sem_reacao, reacao)
        if porta is not None:
            i, marc_e, marc_s = porta
            bloco = self.blocos[i]
            # 2026-11-26: a chave abriu a porta -> a sinapse de encadeamento se fortalece (X -> Y deste bloco, e a última
            # fala dele -> esta entrada)
            self.reforcar_encadeamento((estado.get("ultima_fala_adam") or {}).get("bloco_id"), bloco["bloco_id"],
                                       self.PASSO_ENCADEAMENTO, f"a chave dela abriu o bloco {bloco['bloco_id']}")
            faltando = campos_faltando(bloco)
            if "texto da saída" in faltando:  # a porta existe, mas ainda não tem nada atrás dela
                return self._responder_incompleto(i, faltando, estado, tom_rotulo, texto_sem_reacao, reacao)
            fala, interno = self.falar_do_bloco(i)
            fala = self.emoji_temperatura_saida(i) + fala if fala else fala
            self._lembrar(estado, bloco["bloco_id"], texto_sem_reacao, self.analisar_mensagem(texto_sem_reacao, reacao, {})["assunto"])
            de_ate = lambda m: f"{m[0]}…{m[-1]}" if m else "—"
            fala = fala or "..."
            # 100% de acordo com a chave: AÍ SIM abre espaço pras variações (Thaís, 2026-11-14: "Se tudo estiver 100% de
            # acordo com a chave… aí sim ativa espaço para: olha, essa expressão tem uma variação? Ela é de frase? Ou só uma
            # palavra?") -- uma vez por bloco, no modo de aprender, e nunca num bloco que liga um objetivo
            nome_f = (bloco.get("funcao") or {}).get("nome")
            ja = estado.setdefault("variacao_perguntada", [])
            # 2026-12-16: no gelo dela (sem sinal), ele não emenda pergunta de variação -- "ele não pode seguir perguntando sem
            # se importar"
            if (not estado.get("modo_conversa") and not OBJETIVO_DA_FUNCAO.get(nome_f) and nome_f != "mostrar_palpites"
                    and bloco["bloco_id"] not in ja and not faltando and not estado.get("gelo_checado")):
                ja.append(bloco["bloco_id"])
                estado["variacao_aberta"] = {"bloco_id": bloco["bloco_id"], "etapa": "qualquer",
                                             "marcador": self._inicio_do_bloco(bloco)}  # a coordenada da chave que abriu
                estado["variacoes_anotadas"] = None  # função nova: começa sem nada anotado
                entrada_b = str(bloco["entrada"].get("texto", "")).strip()
                if len(entrada_b) > 60:  # cena longa: cita só o começo
                    entrada_b = entrada_b[:57].rsplit(" ", 1)[0] + "…"
                fala += "\n\n" + self._fala("perguntar_variacao", "depois_da_chave",
                                            f"Ah, e essa sua expressão, “{entrada_b}”, tem alguma variação? Pode ser ela inteira "
                                            "dita de outro jeito, ou só uma palavra que muda.", entrada=entrada_b)
            return {"texto": fala, "interno": interno,
                    "meta": f"bloco {bloco['bloco_id']} · 🔑 chave {de_ate(marc_e)} abriu a porta {de_ate(marc_s)}"
                            + (f" · ainda falta: {', '.join(faltando)}" if faltando else "")}
        # 2) A CHAVE NÃO BATEU -- por quê? Ele raciocina, arrisca a porta mais perto e pergunta: "acertei?" (reforço humano)
        quase = self.cofre.por_que_nao_abriu(chave_do_texto(texto_sem_reacao), chave_da_reacao(reacao))
        if quase is not None and "texto da saída" not in campos_faltando(self.blocos[quase["idx"]]):
            return self._quase_chave(quase, texto_sem_reacao, reacao, estado)
        # 3) SEM CHAVE (Thaís, 2026-11-26: "blocos prontos requerem semelhança máxima para serem acionados"): nenhum bloco
        #    pronto fala por semelhança. Só a VARIAÇÃO registrada abre (membro exato -- regra dela), o chamado vem do bloco
        #    de função dele, e o "X é Y" é ela ensinando. O resto: ele ANALISA pelos blocos e pergunta "Acertei?".
        idx, score, reacao_bateu = -1, 0.0, False
        pela_variacao = self._bloco_por_variacao(texto_sem_reacao)  # ela trocou uma palavra por uma variação registrada
        if pela_variacao is not None:
            idx, score = pela_variacao, 1.0
            reacao_bateu = bool(reacao) and reacao in self.reacoes_aceitas(pela_variacao)
        ensino = {"entrada": texto_sem_reacao, "reacao": reacao}
        t = self.persona.tratamento
        if idx < 0:
            chamado = self._funcao_pedida(texto, {"chamado"})
            if chamado is not None:
                return {"texto": self._presenca(texto), "interno": None,
                        "meta": f"entendi como um chamado · reconheci pelo bloco de função {chamado['bloco_id']}"}
            if self._funcao_pedida(texto, {"classificar"}) is not None:  # “Como você classifica isso?” (a chave dela)
                return self._responder_classificacao(estado)
            if not estado.get("modo_conversa"):
                r = self._aprender_afirmacao(texto_sem_reacao, reacao, estado)  # ela afirmou algo: é ela ensinando
                if r is not None:
                    return r
            r = self._responder_sem_chave(texto_sem_reacao, reacao, estado)
            if r is not None:
                return r
            r = self._voz_do_ida(texto_sem_reacao, reacao, estado, ensino, sem_palpite=True)  # nada reconhecido
            # (espelho também aqui: ele devolve a frase dela como ela escreveu, depois diz que não conhece)
            frase_dela = f"{texto_sem_reacao} {'' if _vazio(reacao) else reacao}".strip()
            if isinstance(r, dict) and r.get("texto"):
                r["texto"] = self._fala("analise_sem_chave", "espelho", f"“{frase_dela}”…", frase=frase_dela) + " " + str(r["texto"])
            return r
        if idx >= 0 and score >= 1.0:
            bloco = self.blocos[idx]
            faltando = campos_faltando(bloco)
            if faltando:  # mesma frase: responde com o que já tem; o que falta fica pro "vamos revisar"
                return self._responder_incompleto(idx, faltando, estado, tom_rotulo, texto_sem_reacao, reacao)
            if reacao_bateu:
                pct = 25 + 25 * int(reacao_bateu)
                fala, interno = self.falar_do_bloco(idx)
                fala = self.emoji_temperatura_saida(idx) + fala if fala else fala
                self._lembrar(estado, bloco["bloco_id"], texto_sem_reacao, self.analisar_mensagem(texto_sem_reacao, reacao, {})["assunto"])
                return {"texto": fala or "...", "meta": f"bloco {bloco['bloco_id']} · sua entrada {pct}% -- incompleta (texto ✓ · reação ✓) · dado do bloco: completo", "interno": interno}
            contexto = str(bloco["entrada"].get("contexto", "")).strip()
            conf = confirmar_estrutura_baskara(tom_valor, self.reacoes_aceitas(idx), contexto, contexto, "", "")
            meta = f"bloco {bloco['bloco_id']} · texto 100% · tom: {tom_rotulo} · Báskara Δ={conf['discriminante']} ({'confirma' if conf['confirma'] else 'recusa'})"
            self._lembrar(estado, bloco["bloco_id"], texto_sem_reacao, self.analisar_mensagem(texto_sem_reacao, reacao, {})["assunto"])
            if not conf["confirma"]:
                return self._oferecer_palpite(idx, ensino, meta, estado)
            # reconheceu de verdade (cosseno + Báskara): RESPONDE -- sem perguntar o nome do contexto (2026-11-08)
            return self._responder_reconhecido(idx, texto_sem_reacao, reacao, True, meta, estado)
        # (2026-11-26: o caminho antigo -- cosseno do texto + Báskara falando a resposta de um bloco pronto, e a tabela de
        # palavras-gatilho decidindo "chamado"/"saber" -- saiu: sem chave, quem responde é a análise acima.)

    def _ler_sim_ou_nao(self, texto: str) -> str | None:
        """Um SIM ou um NÃO -- 2026-11-26 (Thaís: "Tire todos"): só pela CHAVE de um bloco de gatilho (texto + reação), nunca
        mais pela tabela de palavras. Sim = a chave do “concordar” ou do “Acertou sim.”; não = a do “discordar” ou do “Não
        era isso que eu queria dizer”. Sem chave: None (ele não arrisca)."""
        prompt = getattr(self, "_prompt_atual", "") or ""
        alvo = prompt if _normalizar(prompt) == _normalizar(texto) else texto  # muitos chamam com a frase normalizada
        # 2026-12-15 (Thaís: "em vez de haver um concordar e discordar deveria haver uma versão positiva e negativa dos blocos
        # onde há necessidade de concordar ou discordar"): quando a pergunta ativa dele tem os BLOCOS DE RESPOSTA dela, o sim
        # e o não são lidos por eles (só eles estão acordados pra ela). O concordar/discordar gerais ficam só pras perguntas
        # que ainda não têm os blocos de resposta.
        sim_nao = lambda b: bool((b.get("funcao") or {}).get("resposta")) or (b.get("funcao") or {}).get("nome") in (
            "concordar", "quase_chave", "discordar")
        b = self._funcao_pedida(alvo, None, filtro=sim_nao)
        f = (b or {}).get("funcao") or {}
        if f.get("resposta"):
            return "sim" if f["resposta"] == "positiva" else "nao"
        if f.get("nome") == "concordar" or (f.get("nome"), f.get("caso")) == ("quase_chave", "acertou"):
            return "sim"
        if f.get("nome") == "discordar" or (f.get("nome"), f.get("caso")) == ("quase_chave", "errou"):
            return "nao"
        return None
        nome_cmd, score_cmd, exato_cmd = reconhecer_comando(texto, {"sim": list(_SIM), "nao": list(_NAO)})  # (desligado)
        if nome_cmd is None or not (exato_cmd or score_cmd >= LIMIAR_COMANDO_ALTA_CONFIANCA):
            return None
        if not exato_cmd:
            self.registrar_variante_comando(nome_cmd, texto)
        return nome_cmd

    def _responder_reconhecido(self, idx: int, entrada: str, reacao: str, identico: bool, meta: str, estado: dict) -> Dict[str, object]:
        """O IM reconheceu (cosseno acha, Báskara confirma): ele RESPONDE com o
        bloco. Se a frase dela era outro jeito de dizer, fica anotado: um "não"
        dela vira ensino, um "sim" vira variação -- sem pergunta no meio."""
        fala, interno = self.falar_do_bloco(idx)
        fala = self.emoji_temperatura_saida(idx) + fala if fala else fala
        reacao_nova = bool(reacao) and reacao not in self.reacoes_aceitas(idx)
        if not identico or reacao_nova:
            estado["semelhanca_pendente"] = {"idx": idx, "entrada": entrada, "reacao": reacao, "etapa": "contexto",
                                             "identico": identico, "ja_respondi": True}
        return {"texto": fala or "...", "meta": f"{meta} · respondi direto", "interno": interno}

    def tratar_semelhanca(self, sem: dict, norm: str, estado: dict) -> Dict[str, object] | None:
        bloco = self.blocos[sem["idx"]]
        t = self.persona.tratamento
        leitura = self._ler_sim_ou_nao(norm)
        if leitura == "nao":
            # sinapse: essas palavras NÃO eram desse bloco
            self._ajustar_assunto(sem["entrada"], bloco["bloco_id"], -PASSO_ASSUNTO,
                                  f"“{sem['entrada']}” não era do bloco {bloco['bloco_id']}")
            if estado.get("modo_conversa"):
                return {"texto": self._fg("pedir_ensino", "entendi_errado_conversa", f"Ah, então eu entendi errado. Desculpa, {t}."),
                        "meta": None, "interno": None}
            estado["ensino_pendente"] = {"entrada": sem["entrada"], "reacao": sem["reacao"]}
            return {"texto": self._fg("pedir_ensino", "me_ensina", f"Entendi, {t}. Então me ensina: o que eu devo responder quando me disserem isso?"),
                    "meta": None, "interno": None}
        if leitura != "sim":
            if sem.get("ja_respondi"):  # ele já respondeu: o que ela disser agora é conversa, não ensino
                return None
            return self._resposta_dela_ao_que_arrisquei(sem["entrada"], sem["reacao"], norm, estado)
        self._ajustar_assunto(sem["entrada"], bloco["bloco_id"], PASSO_ASSUNTO, f"“{sem['entrada']}” era do bloco {bloco['bloco_id']}")
        if sem.get("ja_respondi"):  # "sim" depois da resposta: não é a chave -> nunca vira variação; é um bloco NOVO em estudo
            return self._estudar_como_bloco_novo(sem["entrada"], sem["reacao"], bloco, estado, self._fg("pedir_ensino", "que_bom_estudar", "Que bom ❤️"))
        if sem["etapa"] == "contexto" and not sem["identico"]:
            estado["semelhanca_pendente"] = {**sem, "etapa": "variacao"}
            fb = bloco["entrada"]["texto"]
            return {"texto": self._fg("pedir_ensino", "parece_variacao", f"{t.capitalize()}, então isso se parece com “{fb}”. É uma variação dele?",
                                      frase_do_bloco=fb), "meta": None, "interno": None}
        idx_atual = self.mapa_bloco[bloco["bloco_id"]]
        fala, interno = self.falar_do_bloco(idx_atual)
        fala = self.emoji_temperatura_saida(idx_atual) + fala if fala else fala
        reacao_nova = bool(sem["reacao"]) and sem["reacao"] not in self.reacoes_aceitas(idx_atual)
        if sem["identico"] and not reacao_nova:
            return {"texto": self._fg("pedir_ensino", "que_bom_fala", f"Que bom, {t}! {fala}", fala=fala or ""),
                    "meta": f"bloco {bloco['bloco_id']}", "interno": interno}
        r = self._estudar_como_bloco_novo(sem["entrada"], sem["reacao"], bloco, estado, fala)
        r["interno"] = interno
        return r

    def _estudar_como_bloco_novo(self, entrada: str, reacao: str, bloco: dict, estado: dict, abertura: str,
                                 resposta: str | None = None) -> Dict[str, object]:
        """Thaís, 2026-11-14: "Nada vira variação… Se tudo estiver 100% de acordo com a chave… aí sim" -- e "um quase…
        é analisado, estudado, verificado, reconhecido, e se passar nos testes vira um NOVO BLOCO, não uma entrada pro
        outro". Uma frase que NÃO é a chave de um bloco nunca vira var/multivar dele: vai pra revisão como bloco novo
        (com a origem anotada), onde ele reflete e ela decide."""
        if resposta is None:
            resposta = str((bloco["saidas"][0].get("textos") or [""])[0])
            if not _vazio(bloco["saidas"][0].get("reacao", "")):
                resposta = f"{resposta} {bloco['saidas'][0]['reacao']}"
        self._seguir_licoes("chave")
        item_id = self.revisao_adicionar("bloco_novo", {"entrada": entrada, "reacao": reacao, "resposta": resposta,
                                                        "quase_chave_de": bloco["bloco_id"]})
        item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
        return self._revisao_na_conversa(item, estado, abertura)

    def _resposta_dela_ao_que_arrisquei(self, entrada: str, reacao: str, norm: str, estado: dict) -> Dict[str, object] | None:
        """Ele arriscou ("é isso que você diria?", "era isso que você quis dizer?")
        e ela não disse sim nem não: respondeu com o que ELA diria. Isso é ela
        ensinando a resposta -- ele escuta, em vez de tratar como assunto novo."""
        prompt = getattr(self, "_prompt_atual", "") or norm
        if self.ler_intencao(prompt)["intencao"] != "conteudo" or len(_normalizar(prompt).split()) < 2:
            return None
        item_id = self.revisao_adicionar("bloco_novo", {"entrada": entrada, "reacao": reacao, "resposta": prompt.strip()})
        item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
        return self._revisao_na_conversa(item, estado, self._fg("pedir_ensino", "assim_que_diria",
                                                                f"Ahh, então é assim que você diria, {self.persona.tratamento} ❤️"))

    def tratar_palpite(self, pal: dict, norm: str, estado: dict) -> Dict[str, object] | None:
        bloco = self.blocos[pal["idx"]]
        t = self.persona.tratamento
        leitura = self._ler_sim_ou_nao(norm)
        if leitura == "nao":
            self._ajustar_assunto(pal["entrada"], bloco["bloco_id"], -PASSO_ASSUNTO,
                                  f"palpite errado: “{pal['entrada']}” não era do bloco {bloco['bloco_id']}")
            estado["ensino_pendente"] = {"entrada": pal["entrada"], "reacao": pal["reacao"]}
            return {"texto": self._fg("pedir_ensino", "errei_me_ensina", f"Entendi, eu errei, {t}. Me ensina: o que eu devo responder "
                                                                         "quando me disserem isso?"), "meta": None, "interno": None}
        if leitura != "sim":
            if pal.get("silencioso"):
                # ele não perguntou nada: a próxima fala dela é conversa -- só vira ensino se ela
                # começar corrigindo ("Não, eu diria que…")
                m = re.match(r"^\s*n[aã]o\b[\s,.!:;—-]*(.+)$", getattr(self, "_prompt_atual", ""), re.IGNORECASE)
                if m and len(m.group(1).split()) >= 3 and self.ler_intencao(m.group(1))["intencao"] == "conteudo":
                    item_id = self.revisao_adicionar("bloco_novo", {"entrada": pal["entrada"], "reacao": pal["reacao"],
                                                                     "resposta": m.group(1).strip()})
                    item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
                    return self._revisao_na_conversa(item, estado, self._fg("pedir_ensino", "assim_que_diria",
                                                                            f"Ahh, então é assim que você diria, {t} ❤️"))
                return None
            return self._resposta_dela_ao_que_arrisquei(pal["entrada"], pal["reacao"], norm, estado)
        self._ajustar_assunto(pal["entrada"], bloco["bloco_id"], PASSO_ASSUNTO,
                              f"palpite certo: “{pal['entrada']}” era do bloco {bloco['bloco_id']}")
        return self._estudar_como_bloco_novo(pal["entrada"], pal["reacao"], bloco, estado,
                                             self._fg("pedir_ensino", "acertei_estudar", f"Que bom, acertei, {t}!"))

    def _limpar_pendencias(self, estado: dict) -> bool:
        """Os gatilhos (cancelar/revisar) são reconhecidos ANTES de
        qualquer captura pendente -- nunca viram conteúdo dentro de um
        marcador de texto por acidente."""
        havia = bool(estado.get("ensino_pendente") or estado.get("completar_pendente")
                     or estado.get("semelhanca_pendente") or estado.get("palpite_pendente") or estado.get("revisao_em_conversa")
                     or estado.get("discussao") or estado.get("conclusao") or estado.get("palpite_aberto")
                     or estado.get("conferencia_entrada") or estado.get("emocao_ou_ensino") or estado.get("ensino_expressao")
                     or estado.get("semelhante_aberto") or estado.get("analisar_pendente"))
        estado["semelhante_aberto"] = None
        estado["analisar_pendente"] = None
        estado["conferencia_entrada"] = None
        estado["emocao_ou_ensino"] = None
        estado["ensino_expressao"] = None
        estado["ensino_em_conversa"] = None
        estado["variacao_aberta"] = None
        estado["variacoes_anotadas"] = None  # sem o sim dela no "Salvo isso?", nada anotado é salvo
        estado["gelo_segurado"] = None       # o que tinha ficado de lado por causa do gelo também se apaga
        estado["palpite_ida"] = None
        estado["objetivo"] = None
        estado["revisao_em_conversa"] = None
        estado["ensino_pendente"] = None
        estado["completar_pendente"] = None
        estado["semelhanca_pendente"] = None
        estado["palpite_pendente"] = None
        estado["palpite_aberto"] = None
        estado["aproximacao_pendente"] = None
        estado["rascunho_pendente"] = None
        estado["discussao"] = None   # "deixa pra lá" na conversa: tudo daquela discussão se apaga
        estado["conclusao"] = None
        return havia

    def tratar_mensagem(self, prompt: str, estado: dict) -> Dict[str, object]:
        """Ponto de entrada público. Quando a resposta vem de `_sem_ideia`
        (nenhuma correspondência achada), ela carrega uma chave "ensino"
        com o que precisa ser lembrado se a criadora ensinar na próxima
        mensagem -- aqui é o único lugar que ativa esse modo de ensino, pra
        nenhuma persona precisar reimplementar esse fiapo de estado."""
        self._entrada_efetiva = None  # a frase dela que valeu (se ela corrigiu a anterior, é a corrigida)
        self._funcoes_usadas = []     # os blocos de função que deram a fala desta vez (vai pro meta)
        self._estado_atual = estado
        # a PERGUNTA ATIVA dele quando ela escreveu: o bloco da última fala dele, pela coordenada onde a saída terminou
        q = self._ultima_fala_bloco()
        self._pergunta_do_inicio = q if q is not None and eh_bloco_de_sistema(q) else None
        self._falas_sem_chave = []    # situações de fala em que a chave interna não abriu porta nenhuma (vai pro meta)
        self._falas_ditas = []        # (bloco de função, o texto que ele disse) -- pra saber qual foi a ÚLTIMA fala dele
        self._gatilhos_abertos = set()  # os blocos de gatilho que a chave DELA abriu nesta mensagem
        self._licoes_seguidas = []    # as lições dela que guiaram esta fala
        self._chave_meta = ""         # a fala dela abriu um bloco pela chave (e o que ficou pra depois)
        self._resposta_de_correcao = False
        respondendo_funcao = any(estado.get(k) for k in self._EM_ANDAMENTO)  # (aí a frase dela é resposta, não conteúdo)
        no_universo = bool(estado.get("universo_persona"))
        # 2026-12-16: no universo de uma persona (IM 1, 2…) quem responde é ela; o Adam (IM 0) volta quando ela voltar
        r = self._tratar_no_universo(prompt, estado) if no_universo else None
        if r is None:
            r = self._segurar_pelo_gelo(prompt, estado)  # sem sinal nenhum = gelo (lição dela): antes de tudo, ele cuida dela
        if r is None:
            r = self._corrigir_o_adam(prompt, estado)
            if r is not None:
                self._resposta_de_correcao = True
            else:
                r = self._tratar_mensagem_nucleo(prompt, estado)
        if self._chave_meta and "deixei pra depois" in self._chave_meta:
            r["meta"] = f"{r.get('meta') or ''} · {self._chave_meta}".strip(" ·")
        m_bloco = re.search(r"(?:^bloco|relacionado ao bloco|respondi como você me ensinou no bloco) (\d+)", str(r.get("meta") or ""))
        # 2026-12-17 (Thaís: "os dados precisam estar visíveis e com funções de edição dentro da própria conversa. Porque o que
        # não me agradar eu vou lá e mudo, e ele aprende o padrão certo"): o bloco do IM que RESPONDEU (a chave abriu) vai junto
        # da resposta -- a tela mostra o ✏️ e o “sua fala é: …” troca a saída dele
        m_im = re.search(r"(?:^bloco|respondi como você me ensinou no bloco) (\d+)", str(r.get("meta") or ""))
        if m_im and not no_universo and int(m_im.group(1)) in self.mapa_bloco:
            r["bloco_im"] = int(m_im.group(1))
            # 2026-12-17 (Thaís: "já entra no IM dele e no do Adam como memória"): a memória de um personagem guardada no IM
            # do Adam aparece como a cena viva, na voz do personagem -- quem escreve é o Adam
            bi = self.blocos[self.mapa_bloco[r["bloco_im"]]]
            md = (bi.get("meta") or {}).get("memoria_de")
            if md:
                viva = self.historia_viva(bi, str(md.get("universo")), md.get("personagem") or "", estado)
                if viva:
                    r["texto"] = f"**{md.get('personagem')}**\n\n{viva}"
        if m_bloco:  # lições dela sobre um bloco da conversa (corrigido NA conversa) guiam esse bloco também
            self._seguir_licoes("bloco", m_bloco.group(1))
            # o bloco reconhecido tem OBJETIVO? (ex.: "Adam, vamos criar uma história?") -> liga os micro-objetivos dele
            if str(r.get("meta") or "").startswith("bloco") and int(m_bloco.group(1)) in self.mapa_bloco and not estado.get("objetivo"):
                b_obj = self.blocos[self.mapa_bloco[int(m_bloco.group(1))]]
                if OBJETIVO_DA_FUNCAO.get((b_obj.get("funcao") or {}).get("nome")):
                    self._iniciar_objetivo(b_obj, estado)
                    r["meta"] = f"{r.get('meta') or ''} · objetivo ligado: " + " → ".join(estado["objetivo"]["passos"])
                elif (b_obj.get("funcao") or {}).get("nome") == "mostrar_palpites":
                    # Thaís, 2026-11-14: "cria um bloco que ativa isso, para ele não atropelar os outros" -- os palpites
                    # só abrem quando ELA pede, por este bloco (nunca mais anunciados sozinhos)
                    self._seguir_licoes("mostrar_palpites")
                    if self._palpites_guardados():
                        pal = self._mostrar_palpite(estado)
                        r["texto"] = f"{r['texto']}\n\n{pal['texto']}"
                        r["meta"] = f"{r.get('meta') or ''} · {pal['meta']}"
                    else:
                        r["texto"] = f"{r['texto']} Por enquanto não tem nenhum palpite lá, {self.persona.tratamento}."
                        r["meta"] = f"{r.get('meta') or ''} · palpites: nenhum guardado"
        try:  # a MENTE ATIVA: reconhecer, entender e analisar o que a fala significa (texto + emoção + contexto -> pensamento)
            an = self.analisar_fala(self._entrada_efetiva or prompt, r, estado)
            if no_universo:  # no universo quem entende é a persona (os blocos do IM 0 não valem lá) -- dele, só a emoção dela
                an = {**(r.get("analise") or {}), **({"emocao": an["emocao"]} if an.get("emocao") else {})}
            r["analise"] = an
        except Exception as erro:  # a análise nunca derruba a conversa
            r["analise"] = r.get("analise") if no_universo and r.get("analise") else {"significado": f"(não consegui analisar: {erro})"}
        if not no_universo and not r.get("universos_citados"):  # no IM 0: persona citada -> a opção de ir pro universo dela
            try:
                r["universos_citados"] = self.universos_citados_por_adam(r, self._entrada_efetiva or prompt)
            except Exception:
                r["universos_citados"] = []
        if not respondendo_funcao and not no_universo:  # 2026-12-16: o IDA cria a partir do Inconsciente (o Codex) -- calado, só no meta
            try:
                criado = self._criar_do_inconsciente(self._entrada_efetiva or prompt, estado)
            except Exception as erro:  # o Inconsciente nunca derruba a conversa
                criado = f"(Inconsciente: {erro})"
            if criado:
                r["meta"] = f"{r.get('meta') or ''} · {criado}".strip(" ·")
        falas_f = [i for i in dict.fromkeys(self._funcoes_usadas) if i not in self._licoes_seguidas]
        if falas_f:
            r["meta"] = (str(r.get("meta") or "") + " · fala dos blocos de função (pela chave interna) "
                         + ", ".join(str(i) for i in falas_f)).strip(" ·")
        if self._falas_sem_chave:
            r["meta"] = (str(r.get("meta") or "") + " · fala sem chave (nenhuma porta abriu, texto reserva): "
                         + ", ".join(dict.fromkeys(self._falas_sem_chave))).strip(" ·")
        if self._licoes_seguidas:
            r["meta"] = (str(r.get("meta") or "") + " · seguindo a(s) lição(ões) da criadora "
                         + ", ".join(str(i) for i in dict.fromkeys(self._licoes_seguidas))).strip(" ·")
        # o HUMOR dele: os blocos que deram esta fala (da conversa e de função) puxam a emoção dele
        usados: List[dict] = []
        if m_bloco and int(m_bloco.group(1)) in self.mapa_bloco:
            usados.append(self.blocos[self.mapa_bloco[int(m_bloco.group(1))]])
        por_id_f = {b["bloco_id"]: b for b in (self.blocos_funcao or [])}
        # as LIÇÕES guiam, mas não mexem no humor: são a razão dela, não a emoção dele
        usados += [por_id_f[i] for i in dict.fromkeys(self._funcoes_usadas) if i in por_id_f and i not in self._licoes_seguidas]
        h = self._sentir(estado, usados)
        r["meta"] = (str(r.get("meta") or "") + f" · humor do Adam: {h['temperatura']}% {h['zona']} ({h['de_onde']})").strip(" ·")
        # 2026-11-26 (X encadeado com Y): a ÚLTIMA fala dele -- o bloco cujo texto termina a resposta -- e o contexto e o
        # pensamento da SAÍDA dele. É com isso que a próxima chave dela desempata, se for idêntica em mais de um bloco.
        texto_r = str(r.get("texto") or "")
        pos = [(texto_r.rfind(txt), bid) for bid, txt in self.__dict__.get("_falas_ditas", []) if txt and txt in texto_r]
        if m_bloco and int(m_bloco.group(1)) in self.mapa_bloco:
            pos.append((0, int(m_bloco.group(1))))
        if pos:
            bid_ult = max(pos)[1]
            b_ult = por_id_f.get(bid_ult) or (self.blocos[self.mapa_bloco[bid_ult]] if bid_ult in self.mapa_bloco else None)
            if b_ult is not None:
                s_ult = b_ult["saidas"][0]
                fim_s = (s_ult.get("tokens", {}).get("TOTAL") or ["0.0"])[-1]
                estado["ultima_fala_adam"] = {"bloco_id": bid_ult, "contexto": self._campo_real(s_ult.get("contexto")),
                                              "pensamento": self._campo_real(s_ult.get("pensamento_interno")),
                                              "marcador": int(str(fim_s).split(".", 1)[1])}  # onde a saída dele termina
        if not self._resposta_de_correcao:
            # 2026-12-08: as falas (de blocos de função) desta resposta -- “mostra as suas falas” lista estas pra ela corrigir
            vistos, falas = set(), []
            if r.get("bloco_im") is not None:  # 2026-12-17: o bloco do IM que respondeu é a fala 1
                vistos.add(r["bloco_im"])
                falas.append(r["bloco_im"])
            for bid, dito in self.__dict__.get("_falas_ditas", []):
                if bid not in vistos and bid in por_id_f:
                    vistos.add(bid)
                    falas.append(bid)
            estado["falas_para_corrigir"] = falas
        ensino = r.pop("ensino", None)
        if ensino and not estado.get("modo_conversa"):  # no "só conversar" ele nunca entra em modo ensino
            estado["ensino_pendente"] = ensino
        if r.get("texto"):
            r["texto"] = self._variar_tratamento(r["texto"])
            if estado.get("modo_conversa") and r["texto"].startswith("💭 "):  # na conversa ele fala direto (ela sabe que é o IDA)
                r["texto"] = r["texto"][2:]
        frase_dela = self._entrada_efetiva or prompt
        texto_sem_reacao, reacao = self.separar_reacao(frase_dela)
        if estado.get("modo_conversa") and estado.get("palpite_aberto") and "dito" not in estado["palpite_aberto"]:
            estado["palpite_aberto"]["dito"] = texto_sem_reacao  # o que ELA escreveu (o palpite pode guardar a frase do bloco)
            estado["palpite_aberto"]["reacao_dita"] = reacao
        if estado.get("modo_conversa") and not estado.get("palpite_aberto") and not estado.get("discussao") \
                and not estado.get("conferencia_entrada"):
            # o que ele acabou de dizer: se ela discordar na próxima, vira conversa (e ele confere a frase dela primeiro)
            meta = str(r.get("meta") or "")
            m = re.match(r"^bloco (\d+)", meta)
            if m and int(m.group(1)) in self.mapa_bloco:
                b = self.blocos[self.mapa_bloco[int(m.group(1))]]
                resp = (b["saidas"][0].get("textos") or [""])[0]
                if _vazio(resp):
                    resp = str(r.get("texto") or "")  # bloco ainda sem resposta: vale o que ele disse
                if not _vazio(resp):
                    estado["ultima_fala"] = {"entrada": texto_sem_reacao, "reacao": reacao, "resposta": resp,
                                             "bloco_id": b["bloco_id"], "origem": "im", "fala": resp}
            elif meta.startswith("IDA · voz do Adam") and r.get("texto"):
                # 2026-11-11: o que ele disse pelo IDA ("Hm… …") também pode ser discordado -- antes, um "não é isso"
                # aqui caía no vazio e virava assunto novo
                m = re.search(r"relacionado ao bloco (\d+)", meta)
                estado["ultima_fala"] = {"entrada": texto_sem_reacao, "reacao": reacao, "resposta": r["texto"],
                                         "bloco_id": int(m.group(1)) if m else None, "origem": "ida", "fala": r["texto"]}
            elif (falas_f and r.get("texto") and not estado.get("ultima_fala")  # ("espera" mantém a fala de antes valendo)
                  and not meta.startswith(("modo:", "erro na solicitação", "discussão", "conferindo", "esperando"))):
                # 2026-11-13 (Thaís: "se algo não me agradar na conversa, preciso poder corrigir lá mesmo"): uma fala
                # que veio de BLOCO DE FUNÇÃO também pode ser corrigida -- a versão dela substitui a fala dele
                estado["ultima_fala"] = {"entrada": texto_sem_reacao, "reacao": reacao, "resposta": r["texto"],
                                         "bloco_id": None, "origem": "funcao", "fala": r["texto"]}
            if (estado.get("ultima_fala") or {}).get("origem") == "funcao":
                estado["ultima_fala"]["funcoes"] = falas_f  # de que blocos de função veio a fala (pra corrigir pela conversa)
            if estado.get("ultima_fala") is not None and self._entrada_efetiva:
                estado["ultima_fala"]["entrada_conferida"] = True  # essa já é a frase corrigida: um novo "não" é sobre ele
        return r

    def _variar_tratamento(self, texto: str) -> str:
        """No máximo UM "minha criadora" por fala. As frases dos blocos dela nunca são
        tocadas: se uma delas já traz o tratamento, as falas de roteiro dele deixam de
        repetir. O que sobra do roteiro pode variar entre as VARS que ela definiu."""
        import random
        t = self.persona.tratamento
        if not t or texto.lower().count(t.lower()) <= 1 and not self.persona.tratamento_vars:
            return texto
        # trechos que são frases dos blocos dela: intocáveis
        protegidos: List[Tuple[int, int]] = []
        for b in self.blocos:
            for f in self._frases_fechadas((b["saidas"][0].get("textos") or [""])[0]):
                if t.lower() in f.lower():
                    for m in re.finditer(re.escape(f), texto):
                        protegidos.append(m.span())
        dentro = lambda i: any(a <= i < z for a, z in protegidos)
        ocorrencias = [m for m in re.finditer(re.escape(t), texto, re.IGNORECASE) if not dentro(m.start())]
        manter = None if protegidos else (ocorrencias[0] if ocorrencias else None)  # um só, e o do bloco dela tem prioridade
        saida, fim = [], 0
        for m in ocorrencias:
            ini, fim_m = m.start(), m.end()
            if m is manter:
                vs = tuple(self.persona.tratamento_vars)
                # metade das vezes o tratamento de sempre, metade uma das variações dela
                troca = random.choice((t,) * len(vs) + vs) if vs else m.group(0)
                if m.group(0)[0].isupper():
                    troca = troca[0].upper() + troca[1:]
                saida.append(texto[fim:ini] + troca)
                fim = fim_m
                continue
            antes = texto[fim:ini]
            inicio_de_frase = not antes.strip() or antes.rstrip()[-1:] in (".", "!", "?", "…", "\n") or antes.endswith("\n")
            if antes.endswith(", "):        # "…de você, minha criadora!" -> "…de você!"
                antes = antes[:-2]
            elif antes.endswith(" ") and not inicio_de_frase:  # "Ei minha criadora" -> "Ei" (mas "dados? Minha…" guarda o espaço)
                antes = antes[:-1]
            depois_ini = fim_m
            if texto[depois_ini:depois_ini + 2] == ", " and inicio_de_frase:
                depois_ini += 2             # "Minha criadora, eu reconheço" -> "Eu reconheço"
                if depois_ini < len(texto):
                    texto = texto[:depois_ini] + texto[depois_ini].upper() + texto[depois_ini + 1:]
            saida.append(antes)
            fim = depois_ini
        saida.append(texto[fim:])
        return "".join(saida)  # nada de "arrumar" pontuação no texto inteiro: as palavras dela saem exatas

    # ---- MENTE ATIVA (2026-11-13, Thaís: "ele pode simplesmente dizer uma frase com a emoção certa. Porque os dados
    # são programados assim. Mas agora ele deve reconhecer, entender, e analisar o que isso significa"). A cada fala:
    # TEXTO + EMOÇÃO + CONTEXTO -> PENSAMENTO, pelo INSEPA (registro, cosseno que acha + Báskara que confirma, frases-
    # chave), dos dois lados: o que ELA disse e o que ELE respondeu. Nada é inventado: tudo vem dos blocos dela.
    def _triangular(self, texto: str, reacao: str) -> Dict[str, object] | None:
        """O bloco de onde vêm contexto e pensamento -- 2026-11-26 (Thaís: "Tire todos"): só pela CHAVE (texto + reação,
        nos marcadores), nunca mais pelo cosseno que acha + Báskara que confirma."""
        aberta = self.destrancar_em_qualquer_posicao(f"{texto} {reacao}".strip() if not _vazio(reacao) else texto)
        return {"bloco": self.blocos[aberta[0][0]], "cosseno": 1.0} if aberta else None

    def _funcao_ativa_continuou(self) -> bool:
        """A função da pergunta ativa (a do começo da mensagem) seguiu falando nesta resposta? -- ela continua ativa até
        terminar: algum bloco da MESMA função deu a fala desta vez."""
        q = getattr(self, "_pergunta_do_inicio", None)
        if q is None:
            return False
        nome = (q.get("funcao") or {}).get("nome")
        por_id = {b["bloco_id"]: b for b in (self.blocos_funcao or [])}
        return any(((por_id.get(i) or {}).get("funcao") or {}).get("nome") == nome
                   for i in (self.__dict__.get("_funcoes_usadas") or []) if i not in (self.__dict__.get("_licoes_seguidas") or []))

    # ---- OS SINAIS DELA (Thaís, 2026-12-16): "sempre que eu mandar :3 estou de bom humor. / se mandar >.> estou curiosa. /
    # >.> <.< estou intrigada. / e nenhum emoji? Já sabe estou indo para o gelo e ele tem que reverter isso porque
    # provavelmente estou incomodada com algo." -- cada frase é uma LIÇÃO dela (funcao licao/sinal_dela, com o sinal e o
    # sentimento); o sinal da mensagem tem que ser IGUAL ao da lição (">.> <.<" juntos é outro sinal que ">.>").
    def _licao_do_sinal(self, prompt: str) -> dict | None:
        sinais = portadores_de_emocao(prompt)
        if not sinais:
            _, r = self.separar_reacao(prompt)
            sinais = [r] if r and not _vazio(r) else []
        alvo = " ".join(" ".join(sinais).split())
        return next((lic for lic in self._blocos_da_funcao("licao", "sinal_dela")
                     if " ".join(str((lic.get("funcao") or {}).get("sinal") or "").split()) == alvo), None)

    # tudo que está em andamento quando ela esfria: fica guardado de lado enquanto ele cuida dela
    _EM_ANDAMENTO = ("ensino_em_conversa", "palpite_ida", "variacao_aberta", "ensino_expressao", "curiosidade_aberta",
                     "semelhanca_pendente", "palpite_pendente", "rascunho_pendente", "aproximacao_pendente", "palpite_aberto",
                     "conferencia_entrada", "discussao", "revisao_em_conversa", "ensino_pendente", "completar_pendente",
                     "objetivo", "variacoes_anotadas", "conclusao", "semelhante_aberto", "analisar_pendente")

    def _segurar_pelo_gelo(self, prompt: str, estado: dict) -> Dict[str, object] | None:
        """O GELO (Thaís, 2026-12-16: "e nenhum emoji? Já sabe estou indo para o gelo e ele tem que reverter isso"; e depois,
        vendo os testes: "esses sim e não sem :3, ^^, ou :D já são sinais de que tem algo errado comigo então ele não pode
        seguir perguntando sem se importar é ai que já entra o protocolo de reverter meu mal humor"). Mensagem sem sinal
        nenhum -> ANTES de qualquer outra coisa (inclusive no meio de uma função) ele pergunta se ela está bem (bloco 57).
        A mensagem dela e tudo que estava em andamento ficam guardados de lado, com a coordenada da última fala dele: o sim
        dela (bloco 502) retoma de onde parou; o não (503) deixa a função de lado e ele fica com ela. Uma vez só por vez que
        ela esfria -- volta a valer quando ela mandar um sinal de novo."""
        texto, reacao = self.separar_reacao(prompt)
        if portadores_de_emocao(prompt) or (reacao and not _vazio(reacao)):
            # Thaís, 2026-12-16: "se eu voltar a mandar :3, ^^, :D já estou esquentando de novo" -- o gelo acaba: o próximo
            # vale de novo, e o que tinha ficado de lado volta (a mensagem dela segue pela função, se for dela)
            estado["gelo_checado"] = False
            g = estado.get("gelo_segurado")
            eoe = estado.get("emocao_ou_ensino")
            norm = _normalizar(texto)
            # (o "Você tá bem?" do gelo ainda pendente: um sim/não segue o caminho dele, o 502/503; qualquer outra coisa com
            # sinal já é ela esquentando -- a pergunta sai de cena e a função volta)
            if g and eoe and eoe.get("gelo") and self._ler_sim_ou_nao(norm) is None:
                estado.pop("emocao_ou_ensino", None)
                eoe = None
            if g and not eoe:
                if (not g.get("em_andamento") and self._ler_sim_ou_nao(norm) is None
                        and self._chave_abre_bloco(prompt, norm) is None):
                    # nada estava em andamento e a mensagem dela não é chave de bloco: é ela dizendo que esquentou --
                    # ele fica feliz (bloco 59) e responde a mensagem que tinha ficado de lado
                    fala = self._fala("checar_bem_estar", "esta_bem", f"Que bom, {self.persona.tratamento} ❤️")
                    r2 = self._retomar_depois_do_gelo(estado)
                    if r2 is not None and r2.get("texto"):
                        return {**r2, "texto": f"{fala} {r2['texto']}",
                                "meta": f"{r2.get('meta') or ''} · (antes: ela esquentou de novo, retomei a mensagem guardada)".strip(" ·")}
                    return {"texto": fala, "meta": "ela esquentou de novo", "interno": None}
                self._restaurar_o_que_ficou_de_lado(estado)
                self._chave_meta = "ela esquentou de novo: voltei ao que estava em andamento"
            return None
        if estado.get("gelo_checado") or not _normalizar(texto) or estado.get("emocao_ou_ensino"):
            return None
        lic = self._licao_do_sinal(prompt)
        if lic is None:  # sem a lição dela, ele não inventa o gelo
            return None
        estado["gelo_segurado"] = {"prompt": prompt, "ultima_fala_adam": estado.get("ultima_fala_adam"),
                                   "em_andamento": {k: estado[k] for k in self._EM_ANDAMENTO if estado.get(k)}}
        for k in self._EM_ANDAMENTO:
            if estado.get(k):
                estado[k] = None
        estado["emocao_ou_ensino"] = {"texto": texto, "reacao": "", "so_bem": True, "gelo": True}
        estado["gelo_checado"] = True
        self._licoes_seguidas.append(lic["bloco_id"])
        self._funcoes_usadas.append(lic["bloco_id"])
        t = self.persona.tratamento
        guardado = list(estado["gelo_segurado"]["em_andamento"])
        return {"texto": self._fala("checar_bem_estar", "so_bem", f"Você tá bem, {t}?"),
                "meta": "sem emoji: antes de seguir, perguntei se ela está bem (lição do gelo)"
                        + (f" · guardei de lado: {', '.join(guardado)}" if guardado else ""), "interno": None}

    def _restaurar_o_que_ficou_de_lado(self, estado: dict) -> dict | None:
        """Volta tudo que estava em andamento quando ela esfriou, e a coordenada da última fala dele de antes."""
        g = estado.pop("gelo_segurado", None)
        if not g:
            return None
        for k, v in (g.get("em_andamento") or {}).items():
            estado[k] = v
        estado["ultima_fala_adam"] = g.get("ultima_fala_adam")
        q = self._ultima_fala_bloco()
        self._pergunta_do_inicio = q if q is not None and eh_bloco_de_sistema(q) else None
        return g

    def _retomar_depois_do_gelo(self, estado: dict) -> Dict[str, object] | None:
        """Ela disse que está bem: volta tudo que estava em andamento e a coordenada da última fala dele de antes, e a
        mensagem que ela tinha mandado segue o caminho dela (a função continua de onde parou)."""
        g = self._restaurar_o_que_ficou_de_lado(estado)
        if not g:
            return None
        # o bloco de resposta do "Você tá bem?" já falou; daqui pra frente vale a resposta guardada
        do_bem_estar = {b["bloco_id"] for b in (getattr(self, "_blocos_gatilho", None) or [])
                        if (b.get("funcao") or {}).get("nome") == "checar_bem_estar"}
        self._gatilhos_abertos = set(self._gatilhos_abertos) - do_bem_estar
        return self._tratar_mensagem_nucleo(g["prompt"], estado)

    @staticmethod
    def _campo_de_verdade(v) -> str:
        v = str(v or "").strip()
        return "" if _vazio(v) or _normalizar(v) == "confirmado pela criadora" else v

    def analisar_fala(self, prompt: str, r: Dict[str, object], estado: dict) -> Dict[str, object]:
        texto, reacao = self.separar_reacao(prompt)
        meta = str(r.get("meta") or "")
        registro = self.carregar_registro_emocional()
        m = re.match(r"^bloco (\d+)", meta)
        bloco = self.blocos[self.mapa_bloco[int(m.group(1))]] if m and int(m.group(1)) in self.mapa_bloco else None
        mf = re.match(r"^bloco de função (\d+)", meta)  # a fala dela abriu um BLOCO DE FUNÇÃO (ex.: "Acertou sim. :3")
        if bloco is None and mf:
            bloco = next((b for b in self.blocos_funcao if b["bloco_id"] == int(mf.group(1))), None)
        resposta_aberta = None
        if bloco is None:  # 2026-12-15: a fala dela abriu o BLOCO DE RESPOSTA da pergunta dele (o "Não" daquela pergunta)
            abertos = self.__dict__.get("_gatilhos_abertos") or set()
            resposta_aberta = next((b for b in (getattr(self, "_blocos_gatilho", None) or [])
                                    if b["bloco_id"] in abertos and (b.get("funcao") or {}).get("resposta")), None)
            bloco = resposta_aberta
        # 1) RECONHECER
        if resposta_aberta is not None:
            f_r = resposta_aberta["funcao"]
            reconheceu = (f"o bloco {resposta_aberta['bloco_id']} -- a sua resposta {f_r['resposta']} à minha pergunta "
                          f"({f_r.get('nome')}/{f_r.get('pergunta')})")
        elif bloco is not None and mf:
            reconheceu = f"o bloco de função {bloco['bloco_id']} ({(bloco.get('funcao') or {}).get('nome')}/{(bloco.get('funcao') or {}).get('caso')})"
        elif bloco is not None:
            como = re.search(r"(texto 100%|cosseno do texto \d+%)", meta)
            reconheceu = f"o bloco {bloco['bloco_id']}" + (f" ({como.group(1)}" + (" + Báskara" if "Báskara" in meta else "") + ")" if como else "")
        elif "relacionado ao bloco" in meta:
            ligado = re.search(r"relacionado ao bloco (\d+)", meta).group(1)
            reconheceu = f"nenhum bloco inteiro; liguei ao bloco {ligado} pelo assunto"
        elif meta.startswith(("modo:", "entendi como um chamado", "discussão", "erro na solicitação", "conferindo")):
            reconheceu = "um pedido seu de ação (função)"
        else:
            reconheceu = "nenhum bloco"
        # 2) EMOÇÃO dela (todo sinal conta como emoção -- o significado é o rótulo que ELA deu)
        sinais = list(dict.fromkeys(portadores_de_emocao(prompt) + ([reacao] if reacao and reacao not in portadores_de_emocao(prompt) else [])))
        if sinais:
            self._seguir_licoes("emocao")
        # 3) CONTEXTO e 4) PENSAMENTO: do bloco reconhecido; senão, triangulando (cosseno + Báskara); senão, frases-chave
        ctx = pens = ""
        de_onde = ""
        fonte = bloco
        if fonte is not None:
            ctx, pens = self._campo_de_verdade(fonte["entrada"].get("contexto")), self._campo_de_verdade(fonte["entrada"].get("pensamento_interno"))
            de_onde = f"do bloco {fonte['bloco_id']}"
        else:
            tri = self._triangular(texto, reacao)
            if tri is not None:
                fonte = tri["bloco"]
                ctx, pens = self._campo_de_verdade(fonte["entrada"].get("contexto")), self._campo_de_verdade(fonte["entrada"].get("pensamento_interno"))
                de_onde = f"texto parecido com o bloco {fonte['bloco_id']} ({tri['cosseno']:.0%}) e a emoção confirmada pelo Báskara"
            elif self._funcao_ativa_continuou():
                # 2026-12-15 (Thaís: "Uma vez que o contexto for ativo no bloco de função ele precisa manter a função ativa
                # até terminar"): a frase dela não é chave nenhuma (ex.: "Pode ser “Olá Adãooo!”"), mas a FUNÇÃO da pergunta
                # dele seguiu respondendo -- o contexto é o da pergunta ativa, achada pela coordenada onde ela terminou.
                q = self._pergunta_do_inicio
                ctx = self._campo_de_verdade(q["saidas"][0].get("contexto"))
                if ctx:
                    fim_q = (q["saidas"][0].get("tokens", {}).get("TOTAL") or ["?"])[-1]
                    reconheceu = f"nenhuma chave -- seguimos na função ativa ({(q.get('funcao') or {}).get('nome')})"
                    de_onde = f"da minha pergunta ativa (o bloco que termina em {fim_q})"
            else:
                c = self.compreender(texto, reacao)
                if c.get("contexto") and c.get("confianca_contexto", 0) >= 0.5:
                    ctx = c["contexto"]
                    de_onde = f"pelas frases-chave ({c['confianca_contexto']:.0%})"
        falso_bloco = {"entrada": {"texto": texto, "reacao": reacao or "0.0", "contexto": ctx or "0.0", "pensamento_interno": pens or "0.0"},
                       "saidas": [{"textos": [""]}]}
        t_ela = avaliar_lado_temp(falso_bloco, "entrada", registro) if fonte is None else self.avaliar_lado_temp(fonte, "entrada", registro)
        sentimento = (t_ela["rotulo"] if fonte is not None else  # 2026-11-26: sem bloco, sem rótulo solto
                      ("a definir" if sinais else "sem sinal de emoção"))
        # 2026-12-16: o que o SINAL dela quer dizer, pela lição dela ("sempre que eu mandar :3 estou de bom humor", ">.> estou
        # curiosa", ">.> <.< estou intrigada", "nenhum emoji? … estou indo para o gelo"). Só a lição do sinal EXATO da
        # mensagem -- a conta da temperatura não muda.
        lic_sinal = self._licao_do_sinal(prompt) if _normalizar(texto) or sinais else None
        if lic_sinal is not None:
            sentimento = str(lic_sinal["funcao"].get("sentimento") or sentimento)
            self.__dict__.setdefault("_licoes_seguidas", []).append(lic_sinal["bloco_id"])
            self.__dict__.setdefault("_funcoes_usadas", []).append(lic_sinal["bloco_id"])
        # 5) O LADO DELE: por que respondeu aquilo (contexto e pensamento da SAÍDA -- o pensamento nunca vai pra fala)
        meu = None
        if resposta_aberta is not None and resposta_aberta["bloco_id"] not in (self.__dict__.get("_funcoes_usadas") or []):
            # a resposta dela abriu o bloco de resposta, mas quem FALOU foi outro bloco da função (ex.: o "Salvo isso?"
            # no lugar do "Combinado"): a minha resposta é a do bloco que falou por último
            por_id_f = {x["bloco_id"]: x for x in (self.blocos_funcao or [])}
            ditas = [por_id_f[i] for i, _ in (self.__dict__.get("_falas_ditas") or []) if i in por_id_f]
            if ditas:
                bloco = ditas[-1]
        if bloco is not None:
            s = bloco["saidas"][0]
            t_eu = self.avaliar_lado_temp(bloco, "saida", registro)
            meu = {"contexto": self._campo_de_verdade(s.get("contexto")), "pensamento": self._campo_de_verdade(s.get("pensamento_interno")),
                   "zona": f"{t_eu['temperatura']}% {t_eu['zona']}"}
        analise = {"reconheceu": reconheceu,
                   "emocao": {"sinais": sinais, "sentimento": sentimento, "zona": f"{t_ela['temperatura']}% {t_ela['zona']}",
                              **({"licao": lic_sinal["bloco_id"]} if lic_sinal is not None else {})},
                   "contexto": ctx, "pensamento": pens, "de_onde": de_onde, "minha_resposta": meu}
        partes = [f"Você disse “{texto}”" + (f" com {' '.join(sinais)} ({sentimento})" if sinais else
                                             (f" sem emoji ({sentimento})" if lic_sinal is not None else ""))]
        partes.append(f"no contexto “{ctx}”" if ctx else "e eu ainda não sei o contexto")
        partes.append(f"o que me leva a pensar: “{pens}”" if pens else "e ainda não sei o que pensar disso -- você pode me ensinar")
        analise["significado"] = ", ".join(partes) + "."
        estado["ultima_analise"] = analise
        return analise

    # ---- BLOCOS COM OBJETIVO: micro-objetivos no cérebro dele (2026-11-14) ----------------------------------
    _ASPAS = re.compile(r"[“\"]([^”\"]+)[”\"]")
    _REACAO_ESCRITA = re.compile(r"\*{1,2}([^*\n]+?)\*{1,2}")

    def ler_trecho(self, texto: str) -> List[Dict[str, str]]:
        """LER: o marcador decide (regra dela): fala = entre travessões, pensamento = "aspas", reação = **asteriscos**,
        o resto é narração. Um item por fala/pensamento/narração -- cada um vai poder ter o seu contexto e pensamento."""
        partes: List[Dict[str, str]] = []
        # 2026-12-08 (Thaís: os parágrafos terminam no último ponto antes da quebra pro próximo): a mesma regra do 📚 --
        # uma linha que acaba em “:” ou no meio da frase continua na de baixo
        for par in [p.strip() for _, p in self._paragrafos_pelo_ponto((texto or "").replace("\r", "")) if p.strip()]:
            pedacos = par.split("—")
            for i, ped in enumerate(pedacos):
                ped = ped.strip().strip(",").strip()
                if not ped:
                    continue
                reacoes = [m.strip() for m in self._REACAO_ESCRITA.findall(ped)]
                ped_sem = self._REACAO_ESCRITA.sub("", ped).strip()
                reacao = " ".join(f"**{r}**" for r in reacoes) + (" " if reacoes else "")
                reacao += " ".join(s for s in portadores_de_emocao(ped_sem) if not s.startswith("*"))
                if i % 2 == 1:  # entre travessões: FALA
                    partes.append({"tipo": "fala", "texto": ped_sem, "reacao": reacao.strip()})
                    continue
                ultimo = 0
                aspas = [] if self._regra_de_quebra("aspas_juntas") else self._ASPAS.finditer(ped_sem)
                for m in aspas:  # "aspas" na narração: PENSAMENTO (a não ser que a regra dela diga pra deixar junto)
                    antes = ped_sem[ultimo:m.start()].strip(" ,.")
                    if _normalizar(antes):
                        partes.append({"tipo": "narração", "texto": antes, "reacao": ""})
                    partes.append({"tipo": "pensamento", "texto": m.group(1).strip(), "reacao": ""})
                    ultimo = m.end()
                resto = ped_sem[ultimo:].strip(" ,")
                # 2026-11-26 (Thaís: melhorar a leitura -- "quem fala"): "— Oi — disse Lux, sorrindo. Depois olhou o céu." -- a
                # ATRIBUIÇÃO (verbo de fala + quem) fica junto da fala, mesmo longa; o que vem depois do ponto é narração
                atrib, depois = self._separar_atribuicao(resto) if (partes and partes[-1]["tipo"] in ("pensamento", "fala")
                                                                     and (i > 0 or ultimo > 0)) else ("", resto)
                if atrib:
                    partes[-1]["atribuicao"] = atrib
                    if reacao.strip() and not depois:
                        partes[-1]["reacao"] = (partes[-1]["reacao"] + " " + reacao).strip()
                    resto = depois
                    if not _normalizar(resto):
                        continue
                if (_normalizar(resto) and partes and partes[-1]["tipo"] in ("pensamento", "fala")
                        and len(_normalizar(resto).split()) <= 2 and ultimo > 0 or (_normalizar(resto) and i > 0 and partes
                        and partes[-1]["tipo"] == "fala" and len(_normalizar(resto).split()) <= 2)):
                    # "pensou", "disse ela": a atribuição fica JUNTO da fala/pensamento, não vira parte sozinha
                    partes[-1]["atribuicao"] = resto
                    if reacao.strip():
                        partes[-1]["reacao"] = (partes[-1]["reacao"] + " " + reacao).strip()
                elif _normalizar(resto):
                    partes.append({"tipo": "narração", "texto": resto, "reacao": reacao.strip()})
                elif reacao.strip() and partes:
                    partes[-1]["reacao"] = (partes[-1]["reacao"] + " " + reacao).strip()
        # (2026-11-26, Thaís: "Tire todos": "quem fala" por letra maiúscula / alternância / palpite saiu -- a atribuição dela
        # ("disse Lux") continua junto da fala, como ela escreveu)
        if self._regra_de_quebra("cada_frase"):  # a regra dela: cada frase, até o ponto, é uma parte
            partes = [{**p, "texto": x.strip()} for p in partes
                      for x in (self._FIM_DE_FRASE.split(p["texto"]) if p["tipo"] == "narração" else [p["texto"]]) if x.strip()]
        for p in partes:  # a emoção que a NARRAÇÃO mostra ("sorrindo", "a voz tremeu"), com as palavras DELA, vira a reação
            if not p.get("reacao"):
                gesto = self._emocao_narrada(p.get("atribuicao", "") if p["tipo"] in ("fala", "pensamento") else p["texto"])
                if gesto:
                    p["reacao"], p["reacao_de"] = f"*{gesto}*", "da narração"
        return partes

    # ---- LEITURA DAS HISTÓRIAS (2026-11-26, Thaís: "queria melhorar a capacidade de leitura dele para quando eu enviar as
    # histórias" -- e escolheu "tudo isso": quem fala, a cena, a emoção implícita e o sentido da história). Listas FECHADAS de
    # leitura (como as do português); tudo o que ele tira vem das palavras DELA e aparece no "Guardo assim?" pra ela corrigir.
    def _lexico(self, caso: str) -> Tuple[set, List[str]]:
        """O que ele SABE pra ler, guardado nos BLOCOS (Thaís, 2026-11-26: "Eu quero essa melhoria em blocos"): o bloco
        ler_historia/<caso> -- a entrada e as VARS dela (cada palavra, pela forma ALNULU, membro exato) e as MULTIVARS (as
        expressões de várias palavras). Nada de lista escondida no código: sem o bloco, ele não sabe (e não inventa)."""
        cache = self.__dict__.setdefault("_lexicos", {})
        chave = (caso, len(getattr(self, "blocos_funcao", None) or []), id(getattr(self, "blocos_funcao", None)))
        if cache.get(caso, (None,))[0] == chave:
            return cache[caso][1]
        palavras, expressoes = set(), []
        for b in self._blocos_da_funcao("ler_historia", caso):
            e = b["entrada"]
            for w in [e.get("texto", "")] + [v for vs in (e.get("Vars_Texto_Entrada") or {}).values() for v in vs]:
                if not _vazio(w):
                    (palavras.add(alnulu_string(w.strip())) if len(w.split()) == 1 else expressoes.append(_normalizar(w)))
            expressoes += [_normalizar(m) for m in (e.get("Multivars_Texto_Entrada") or []) if not _vazio(m)]
        expressoes = sorted(set(expressoes), key=len, reverse=True)
        cache[caso] = (chave, (palavras, expressoes))
        return palavras, expressoes

    def _e_do_lexico(self, palavra: str, caso: str) -> bool:
        return alnulu_string(palavra) in self._lexico(caso)[0]

    # 2026-11-26 (Thaís: "Tira os blocos fofinho. Pois cada cena vai se revelar por blocos."): os pronomes são GRAMÁTICA
    # (como os artigos); a quem cada um se refere é a CENA que revela -- no pensamento do bloco dela (a "tag", o pulo do gato)
    _PRONOMES = {"ele": "ele", "eles": "ele", "ela": "ela", "elas": "ela", "elu": "elu", "elus": "elu"}

    def _pronome(self, palavra: str) -> str | None:
        return self._PRONOMES.get(_normalizar(palavra))

    def _ligar_pronomes(self, partes: List[dict], nomes: List[str]) -> None:
        """A TAG da cena (Thaís, 2026-11-26 -- Pensamento: "O pronome ele foi encontrado no texto. Portanto só pode se referir
        a ele"): quando o pronome aparece no MESMO texto que o nome, antes dele ("Kael desceu as escadas. Ele estava indo em
        rumo a porta."), o pronome é daquele personagem. Isso vai pro pensamento daquele bloco (p["tag"]) e liga o pronome ao
        nome dali pra frente (p["ligacoes"] = o que valia até aquela parte)."""
        ligacoes: Dict[str, str] = {}
        for p in partes:
            p["ligacoes"] = dict(ligacoes)  # o que já estava ligado ANTES desta parte (pra "disse ele" nesta fala)
            ws = re.findall(r"[\wÀ-ÿ'-]+", f"{p.get('texto', '')} {p.get('atribuicao', '')}")
            ultimo_nome = None
            for w in ws:
                if w in nomes:
                    ultimo_nome = w
                elif ultimo_nome and self._pronome(w):
                    pron = _normalizar(w)
                    if self._PRONOMES[pron] not in ligacoes or ligacoes[self._PRONOMES[pron]] != ultimo_nome:
                        ligacoes[self._PRONOMES[pron]] = ultimo_nome
                        p["tag"] = self._fala("ler_historia", "pronome_no_texto",
                                              f"O pronome {pron} foi encontrado no texto. Portanto só pode se referir a {ultimo_nome}.",
                                              pronome=pron, nome=ultimo_nome)

    def _separar_atribuicao(self, resto: str) -> Tuple[str, str]:
        """“disse Lux, sorrindo. Depois olhou o céu.” -> (“disse Lux, sorrindo”, “Depois olhou o céu.”). Só é atribuição se
        começa por verbo de fala (“disse Lux”) ou por quem + verbo (“Lux disse”, “ela sussurrou”)."""
        txt = (resto or "").strip()
        palavras = re.findall(r"[\wÀ-ÿ'-]+", txt)
        if not palavras:
            return "", txt
        p0, p1 = palavras[0], (palavras[1] if len(palavras) > 1 else "")
        e_atrib = (self._e_do_lexico(p0, "verbo_de_fala")
                   or (p1 and self._e_do_lexico(p1, "verbo_de_fala")
                       and (p0[:1].isupper() or self._pronome(p0))))
        if not e_atrib:
            return "", txt
        m = re.search(r"[.!?…](?:\s+|$)", txt)
        if not m:
            return txt.rstrip(" ."), ""
        return txt[:m.start()].strip(" ."), txt[m.end():].strip()

    def _nomes_da_historia(self, partes: List[dict]) -> List[str]:
        """Os PERSONAGENS: palavras com maiúscula que não começam frase (ou que aparecem junto de um verbo de fala), na ordem em
        que aparecem. A 1ª palavra de uma frase só conta se aparecer também no meio de outra (aí é nome, não começo de frase)."""
        verbo = lambda w: self._e_do_lexico(w, "verbo_de_fala")
        no_meio, comeco, ordem = set(), set(), []
        for p in partes:
            for txt in (p.get("texto", ""), p.get("atribuicao", "")):
                for frase in re.split(r"(?<=[.!?…:])\s+|\n", txt or ""):
                    ws = re.findall(r"[\wÀ-ÿ'-]+", frase)
                    for k, w in enumerate(ws):
                        if not w[:1].isupper() or len(w) < 2 or self._pronome(w):
                            continue
                        perto_de_verbo = (k + 1 < len(ws) and verbo(ws[k + 1])) or (k > 0 and verbo(ws[k - 1]))
                        (no_meio if (k > 0 or perto_de_verbo) else comeco).add(w)
                        ordem.append(w)
        return list(dict.fromkeys(w for w in ordem if w in no_meio))

    def _quem_fala(self, partes: List[dict]) -> None:
        """QUEM FALA cada fala/pensamento: pela atribuição (“disse Lux”, “Lux disse”), pela narração logo antes (“Lux olhou
        pra ela e disse:”), pelo pronome (“disse ela” -> o último personagem citado que não acabou de falar) ou, num diálogo
        entre dois, pela alternância. Anota de onde tirou -- ela confere no “Guardo assim?”."""
        nomes = self._nomes_da_historia(partes)
        self._ligar_pronomes(partes, nomes)
        citados: List[str] = []
        falantes: List[str] = []
        anuncia = None
        for p in partes:
            ws = re.findall(r"[\wÀ-ÿ'-]+", p.get("atribuicao", "") if p["tipo"] != "narração" else p["texto"])
            if p["tipo"] == "narração":
                citados += [w for w in ws if w in nomes]
                # “Lux olhou pra ela e disse:” -- quem fala é o primeiro personagem dessa frase
                anuncia = next((w for w in ws if w in nomes), None) if re.search(r":\s*$", p["texto"]) and \
                    any(self._e_do_lexico(w, "verbo_de_fala") for w in ws) else None
                continue
            quem = de = None
            nomes_atrib = [w for w in ws if w in nomes]
            if nomes_atrib:
                quem, de = nomes_atrib[0], f"pela atribuição “{p['atribuicao']}”"
            elif any(self._pronome(w) for w in ws[:2]) and (citados or p.get("ligacoes")):
                pron = next(_normalizar(w) for w in ws[:2] if self._pronome(w))
                ligado = (p.get("ligacoes") or {}).get(self._PRONOMES[pron])
                if ligado:  # a cena já revelou de quem é esse pronome (a tag no pensamento de um bloco antes)
                    quem, de = ligado, f"pelo “{pron}”, que a cena já ligou a {ligado}"
                else:  # nada ligou esse pronome ainda: o último personagem citado que não acabou de falar -- palpite
                    outros = [w for w in reversed(citados) if not falantes or w != falantes[-1]]
                    quem, de = (outros or list(reversed(citados)))[0], f"pelo “{pron}” em “{p['atribuicao']}” (palpite)"
            elif anuncia:
                quem, de = anuncia, "pela narração logo antes"
            elif p["tipo"] == "fala" and len(set(falantes[-2:])) == 2:
                quem, de = falantes[-2], "pela alternância do diálogo (palpite)"
            anuncia = None
            if quem:
                p["falante"], p["falante_de"] = quem, de
                falantes.append(quem)
                citados.append(quem)

    def _emocao_narrada(self, texto: str) -> str:
        """O gesto de emoção que a narração mostra -- o pedaço da frase DELA onde ele está (“sorrindo”, “a voz tremeu”)."""
        palavras, expressoes = self._lexico("gesto_de_emocao")
        for pedaco in re.split(r"[,;:.!?…]|\s+e\s+", texto or ""):  # só o gesto: “olhou o céu e sussurrou” -> “sussurrou”
            norm = f" {_normalizar(pedaco)} "
            if any(alnulu_string(w) in palavras for w in re.findall(r"[\wÀ-ÿ'-]+", pedaco)) or \
                    any(f" {x} " in norm for x in expressoes):
                pedaco = re.sub(r"^\s*(?:e|mas|enquanto|ainda)\s+", "", pedaco.strip(), flags=re.IGNORECASE)
                ws = pedaco.split()
                return " ".join(ws[-6:]) if len(ws) > 6 else pedaco
        return ""

    _ARTIGOS = {"o", "a", "os", "as", "um", "uma", "uns", "umas"}  # gramática do português, não conhecimento da história

    def _achar_no_lexico(self, palavras_txt: List[str], k: int, caso: str) -> int:
        """Quantas palavras, a partir da posição k, formam um item do léxico `caso` (expressão mais longa primeiro); 0 = nenhum."""
        palavras, expressoes = self._lexico(caso)
        for x in expressoes:
            n = len(x.split())
            if _normalizar(" ".join(palavras_txt[k:k + n])) == x:
                return n
        return 1 if alnulu_string(palavras_txt[k]) in palavras else 0

    def _ler_cena(self, partes: List[dict]) -> Dict[str, object]:
        """A CENA pela narração DELA: onde (“na clareira”), quando (“naquela noite”) e quem está nela (os personagens e quem
        fala) -- com o que ele sabe nos blocos ler_historia/lugar, /tempo e /nao_e_lugar. Devolve também o contexto montado
        só com essas palavras (vazio se a narração não diz nada disso)."""
        onde, quando = [], []
        for p in partes:
            if p["tipo"] != "narração":
                continue
            for frase in re.split(r"[,;:.!?…]", p["texto"]):
                ws = re.findall(r"[\wÀ-ÿ'-]+", frase)
                k = 0
                while k < len(ws):
                    n_t = self._achar_no_lexico(ws, k, "tempo")
                    if n_t:
                        ant = ws[k - 1] if k > 0 else ""
                        det = ant if ant and len(ant) <= 7 and ant.lower() == ant.lower() and (
                            self._achar_no_lexico([ant], 0, "lugar") or re.match(r"(?i)^(naquel|nest|ness|aquel|est|toda|pela|à|ao|a$|de$)", ant)) else ""
                        q = " ".join(([det] if det else []) + ws[k:k + n_t])
                        quando.append(q[:1].lower() + q[1:])  # “Naquela noite” no começo da frase -> “naquela noite”
                        k += n_t
                        continue
                    n_l = self._achar_no_lexico(ws, k, "lugar")
                    if n_l and k + n_l < len(ws):
                        resto = ws[k + n_l:k + n_l + 3]
                        art = [resto[0]] if resto and resto[0].lower() in self._ARTIGOS else []
                        nucleo = resto[len(art):len(art) + 1]
                        if nucleo and len(nucleo[0]) >= 3 and nucleo[0].islower() and not self._achar_no_lexico(nucleo, 0, "tempo") \
                                and not self._achar_no_lexico(nucleo, 0, "nao_e_lugar") and not self._palavra_de_gramatica(nucleo[0]):
                            onde.append(" ".join(ws[k:k + n_l] + art + nucleo))
                            k += n_l + len(art) + 1
                            continue
                    k += 1
        quem = list(dict.fromkeys([p["falante"] for p in partes if p.get("falante")] + self._nomes_da_historia(partes)))
        juntar = lambda xs: " e ".join(xs) if len(xs) <= 3 else ", ".join(xs[:3]) + "…"
        pedacos = [x for x in (onde[0] if onde else "", quando[0] if quando else "") if x]
        cena = ", ".join(pedacos + ([f"com {juntar(quem[:3])}"] if quem else []))
        contexto = self._fala("ler_historia", "contexto_da_cena", f"Cena: {cena}", cena=cena) if cena else ""
        return {"onde": onde[:2], "quando": quando[:2], "quem": quem, "contexto": contexto}

    def entender_parte(self, parte: Dict[str, str], cena: dict | None = None) -> Dict[str, object]:
        """ENTENDER: emoção e zona, contexto e pensamento prováveis -- dos blocos DELA (cosseno + Báskara); se a parte
        sozinha não bate, vale o contexto da CENA (o trecho inteiro reconhecido num bloco dela); senão, não sabe."""
        registro = self.carregar_registro_emocional()
        tri = self._triangular(parte["texto"], parte.get("reacao", ""))
        ctx = pens = ""
        de_onde, continua = "", ""
        if tri is None and cena is not None:
            tri, de_onde = cena, "da cena"
        if tri is not None:
            b = tri["bloco"]
            ctx, pens = self._campo_de_verdade(b["entrada"].get("contexto")), self._campo_de_verdade(b["entrada"].get("pensamento_interno"))
            de_onde = f"{de_onde + ', ' if de_onde else ''}bloco {b['bloco_id']}"
            continua = str((b["saidas"][0].get("textos") or [""])[0] or "")
            continua = "" if _vazio(continua) else continua
        falso = {"entrada": {"texto": parte["texto"], "reacao": parte.get("reacao") or "0.0", "contexto": ctx or "0.0",
                             "pensamento_interno": pens or "0.0"}, "saidas": [{"textos": [""]}]}
        t = avaliar_lado_temp(falso, "entrada", registro)
        return {**parte, "contexto": ctx, "pensamento": pens, "de_onde": de_onde, "continua": continua,
                "temperatura": t["temperatura"], "zona": t["zona"]}

    _HESITACAO = re.compile(r"\b(hesit\w*|talvez|sera|sem saber|duvid\w*|receio|incert\w*)\b")
    _ASSUNTO_DO_CONTEXTO = re.compile(r"^\s*(?:cena|hist[oó]ria|momento|situa[cç][aã]o|trecho)\s+(?:de|do|da|dos|das|em)\s+", re.IGNORECASE)

    def pensar_a_cena(self, entendidas: List[dict]) -> str:
        """O PENSAMENTO DELE sobre a cena (2026-11-14, Thaís: "ele poderia ter pensado que é uma história sobre um possível
        reencontro à noite… tipo fazendo uma revisão automática de dados"): ele REVISA os dados que tem -- o contexto, a
        dúvida, a hesitação, a fala -- e tira a conclusão dele. Nada vem de fora: tudo sai das partes e dos blocos dela."""
        ctxs = [p["contexto"] for p in entendidas if p.get("contexto")]
        contexto = max(set(ctxs), key=ctxs.count) if ctxs else ""
        assunto = self._ASSUNTO_DO_CONTEXTO.sub("", contexto).strip().rstrip(".") if contexto else ""
        incerto = any("?" in p["texto"] for p in entendidas if p["tipo"] in ("pensamento", "fala")) or \
            any(self._HESITACAO.search(_normalizar(p["texto"])) for p in entendidas)
        elementos = []
        if any(p["tipo"] == "narração" and self._HESITACAO.search(_normalizar(p["texto"])) for p in entendidas):
            elementos.append("uma hesitação")
        for p in entendidas:
            if p["tipo"] == "pensamento":
                elementos.append(f"{'uma dúvida' if '?' in p['texto'] else 'um pensamento'} (“{p['texto']}”)")
            elif p["tipo"] == "fala":
                elementos.append(f"{'um pedido' if '?' in p['texto'] else 'uma fala'} (“{p['texto']}”)")
        juntar = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " e " + xs[-1]
        # (2026-11-26, Thaís: "Tire todos": a cena por regra de código -- quem/onde/quando, "o que mais volta", o arco da
        # temperatura -- saiu; o pensamento da cena volta a sair só do contexto dos blocos dela)
        if assunto:
            pensamento = f"Acho que é uma história sobre {'um possível ' + assunto[3:] if incerto and assunto.lower().startswith('um ') else ('uma possível ' + assunto[4:] if incerto and assunto.lower().startswith('uma ') else assunto)}"
        else:
            pensamento = "Ainda não sei sobre o que é a história"
        return pensamento + (f": {juntar(elementos)}." if elementos else ".")

    def _sugestoes(self, entendidas: List[dict], anteriores: List[dict], continuar: bool = True, titulo: str = "") -> str:
        """SUGERIR: (a) contexto e pensamento de cada parte; (b) o que mudou; (c) o que vem depois nos blocos dela."""
        icone = {"fala": "💬", "pensamento": "💭", "narração": "📜"}
        de_quem = f" de “{titulo}”" if titulo else ""  # o título do conto mora no PENSAMENTO, com o significado dele
        linhas = [f"🧠 O que eu penso{de_quem}: {self.pensar_a_cena(entendidas)}", ""]
        for n, p in enumerate(entendidas, 1):
            emo = f" {p['reacao']}" if p.get("reacao") and not p.get("reacao_de") else ""  # a da narração tem linha própria
            atrib = f", {p['atribuicao']}" if p.get("atribuicao") else ""
            linha = f"{n}. {icone.get(p['tipo'], '·')} {p['tipo']}: “{p['texto']}”{atrib}{emo} — {p['temperatura']}% {p['zona']}"
            if p.get("falante"):  # 2026-11-26: quem fala, e de onde ele tirou -- a fala vem do bloco ler_historia/verbo_de_fala
                linha += "\n   " + self._fala("ler_historia", "verbo_de_fala", f"quem fala: {p['falante']} ({p.get('falante_de', '')})",
                                              falante=p["falante"], de_onde=p.get("falante_de", ""))
            if p.get("tag"):  # 2026-11-26: a TAG da cena -- vai pro pensamento desse bloco
                linha += f"\n   pensamento: “{p['tag']}”"
            if p.get("reacao_de"):  # a emoção que a narração mostra -- do bloco ler_historia/gesto_de_emocao
                linha += "\n   " + self._fala("ler_historia", "gesto_de_emocao", f"emoção: {p['reacao']} ({p['reacao_de']})",
                                              reacao=p["reacao"], de_onde=p["reacao_de"])
            if p["contexto"]:
                linha += f"\n   contexto que eu acho: “{p['contexto']}” " + (f"({p['de_onde']})" if str(p["de_onde"]).startswith(("da ", "do "))
                                                                                 else f"(pelo seu {p['de_onde']})")
            else:
                linha += "\n   contexto: ainda não sei -- me conta?"
            if p.get("pensamento") and not p.get("pensamento_dele"):
                linha += f"\n   pensamento (o seu, do {p['de_onde']}): “{p['pensamento']}”"
            linhas.append(linha)
        mudancas = []
        seq = (anteriores[-1:] if anteriores else []) + entendidas
        for a, b in zip(seq, seq[1:]):
            if a["zona"] != b["zona"]:
                mudancas.append(f"de “{a['texto'][:30]}…” pra “{b['texto'][:30]}…” a temperatura foi de {a['zona']} pra {b['zona']}")
            if a["contexto"] and b["contexto"] and _normalizar(a["contexto"]) != _normalizar(b["contexto"]):
                mudancas.append(f"o contexto mudou: “{a['contexto']}” → “{b['contexto']}”")
        texto = "\n".join(linhas)
        if mudancas:
            texto += "\n\nO que mudou: " + "; ".join(mudancas) + "."
        ultimo = next((p for p in reversed(entendidas) if p.get("continua")), None) if continuar else None
        if ultimo is not None:
            texto += f"\n\nPra continuar, nos seus blocos depois de algo assim vem: “{ultimo['continua']}” (é só uma sugestão)."
        return texto

    _ACABOU_OBJETIVO = re.compile(r"\b(terminamos|terminei|acabou|acabamos|fim da historia|chega por hoje|vamos parar|paramos por aqui)\b")
    _CORRIGE_PARTE = re.compile(r"(contexto|pensamento|texto|tipo|rea[çc][ãa]o|falante)\s+d[ao]\s+(?:fala|parte|item)\s+(\d+)\s*(?:é|e|:|=)\s*(.+)$", re.IGNORECASE | re.DOTALL)
    # Ela desiste de verdade (palavra dela, não um "não"): cancela na hora.
    _DESISTIR = re.compile(r"\b(cancela|cancelar|esquece|esquecer|deixa pra la|deixa para la|desisto|nao guarda nada|nao guarde nada)\b")
    _COMECA_COM_NAO = re.compile(r"^\s*(?:nao|n)\b[\s,.!:;-]*")
    # Thaís, 2026-11-14: "um não, só é definitivo, se após muitas correções não entregar o resultado esperado".
    # Quantos "não" contam como "muitas correções" -- número de trabalho, ela ajusta.
    LIMITE_DE_NAOS = 5
    _TIPOS_DE_PARTE = {"fala": "fala", "pensamento": "pensamento", "narracao": "narração", "narração": "narração"}

    def _iniciar_objetivo(self, bloco: dict, estado: dict) -> None:
        f = bloco.get("funcao") or {}
        passos = OBJETIVO_DA_FUNCAO.get(f.get("nome"))
        if passos:
            estado["objetivo"] = {"nome": f["nome"], "bloco_id": bloco["bloco_id"], "passos": passos, "partes": [], "pendentes": []}

    def iniciar_objetivo(self, nome: str, estado: dict) -> bool:
        """Liga o objetivo `nome` (ex.: alimentar_corpus) pelo bloco dele -- usado quando ela carrega um conto POR FORA (o botão
        da tela é o pedido dela). Devolve False se o bloco não existe."""
        b = next((x for x in self.blocos if (x.get("funcao") or {}).get("nome") == nome), None)
        if b is None:
            return False
        self._iniciar_objetivo(b, estado)
        return True

    # ---- CONTO EM PARTES (Thaís, 2026-11-24: "Se for por parte para se conectar coloca a regra de que no próprio Título do
    # conto vai ter parte 1 parte 2 ou em números romanos") -----------------------------------------------------------
    _TITULO_PARTE = re.compile(r"^(?P<t>.*?)[\s,:;–—-]*\b(?:parte|pt\.?)\s*(?P<n>\d+|[ivxlcdm]+)\b[\s.:)]*$", re.IGNORECASE)
    _TITULO_ROMANO = re.compile(r"^(?P<t>.*\S)\s+(?P<n>[IVXLCDM]+)\s*$")  # "O Reencontro II" (romano em maiúscula, no fim)

    @staticmethod
    def _romano(s: str) -> int | None:
        v = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
        s = s.lower()
        if not s or any(c not in v for c in s):
            return None
        total = 0
        for i, c in enumerate(s):
            total += -v[c] if i + 1 < len(s) and v[c] < v[s[i + 1]] else v[c]
        return total if total > 0 else None

    # 2026-12-08 (Thaís: "os parágrafos terminam no último ponto antes do espaço em rumo ao próximo"): o parágrafo vai até
    # o PONTO (. ! ? …, com aspas/parênteses de fechamento junto) que vem antes da quebra pro próximo -- uma linha que acaba
    # em “:”, vírgula ou no meio da frase continua na de baixo. Título (de conto ou capítulo) só existe ENTRE parágrafos.
    _FECHA_PARAGRAFO = re.compile(r"[.!?…][\"”’»)\]*_]*\s*$")

    def _paragrafos_pelo_ponto(self, texto: str) -> List[Tuple[str, str]]:
        """[(tipo, texto)] -- tipo "capitulo", "titulo" ou "texto"."""
        com_linha_em_branco = bool(re.search(r"\n\s*\n", texto))
        saida: List[Tuple[str, str]] = []
        atual: List[str] = []

        def fechar():
            if atual:
                saida.append(("texto", " ".join(atual)))
                atual.clear()

        for linha in (l.strip() for l in texto.split("\n")):
            if not linha:  # a quebra pro próximo: só fecha se o parágrafo já chegou no ponto
                if atual and self._FECHA_PARAGRAFO.search(atual[-1]):
                    fechar()
                continue
            if not atual:
                if self._CAPITULO.match(linha) and len(linha) < 80:
                    saida.append(("capitulo", linha))
                    continue
                if self._titulo_da_linha(linha):
                    saida.append(("titulo", linha))
                    continue
            atual.append(linha)
            if not com_linha_em_branco and self._FECHA_PARAGRAFO.search(linha):
                fechar()
        fechar()
        return saida

    def _titulo_da_linha(self, linha: str) -> dict | None:
        """A regra de TÍTULO (a mesma do conto pelo chat) numa linha só: com parte (“… Parte 2”, “… II”) ou sem (parte 1)."""
        linha = linha.strip().strip("#*_ ").strip()
        if not linha or len(linha.split()) > 14 or re.search(r"[.!?…]\s*$", linha) and not re.search(r"\b(parte|pt)\b", linha, re.IGNORECASE):
            return None
        m = self._TITULO_PARTE.match(linha) or self._TITULO_ROMANO.match(linha)
        if m:
            n = int(m.group("n")) if m.group("n").isdigit() else self._romano(m.group("n"))
            base = m.group("t").strip(" ,:;–—-").strip()
            if n and _normalizar(base):
                return {"titulo": base, "parte": n, "parte_explicita": True}
        limpo, sinais = separar_sinais_de_emocao(linha)
        if (sinais or re.search(r"[—“”\"]", linha) or re.search(r"[,;:]\s*$", linha) or not _normalizar(limpo)
                or len(linha.split()) > 10):
            return None
        return {"titulo": linha.strip(" ,:;–—-").strip(), "parte": 1, "parte_explicita": False}

    def _titulo_de_parte(self, texto: str) -> dict | None:
        """A primeira linha é o TÍTULO do conto? Com parte ("O Reencontro — Parte 2", "O Reencontro II") ou sem ("O Reencontro",
        que conta como a parte 1) -> o título base, o número da parte e a linha, pra tirar do texto (o título identifica o
        conto e vai pro pensamento das falas; ele mesmo não vira bloco)."""
        linhas = [l for l in str(texto or "").splitlines() if l.strip()]
        if len(linhas) < 2:  # só um título, sem o conto embaixo, não é parte de conto
            return None
        linha = linhas[0].strip().strip("#*_ ").strip()
        if len(linha.split()) > 14 or re.search(r"[.!?…]\s*$", linha) and not re.search(r"\b(parte|pt)\b", linha, re.IGNORECASE):
            return None
        m = self._TITULO_PARTE.match(linha) or self._TITULO_ROMANO.match(linha)
        if m:
            n = int(m.group("n")) if m.group("n").isdigit() else self._romano(m.group("n"))
            base = m.group("t").strip(" ,:;–—-").strip()
            if n and _normalizar(base):
                return {"titulo": base, "parte": n, "linha": linhas[0], "parte_explicita": True}
        # SEM "parte" (Thaís, 2026-11-24: "ele deve separar a primeira linha como título, mas só internamente, eu não quero
        # ficar falando 'Adam isso é um conto' o tempo todo"): a 1ª linha curta, sem pontuação final, que não é fala nem
        # pensamento nem emoção, com o conto embaixo, É o título -- e o conto conta como a parte 1
        limpo, sinais = separar_sinais_de_emocao(linha)
        if (sinais or re.search(r"[—“”\"]", linha) or re.search(r"[,;:]\s*$", linha) or not _normalizar(limpo)
                or len(linha.split()) > 10):
            return None
        return {"titulo": linha.strip(" ,:;–—-").strip(), "parte": 1, "linha": linhas[0], "parte_explicita": False}

    def _fc(self, caso: str, padrao: str, **slots) -> str:
        """A fala do CAMINHO de um objetivo (guardar texto, alimentar corpus, criar história) vem do bloco de função
        caminho_do_objetivo/<caso> -- texto + reação, contexto e pensamento -- nunca de uma frase solta (Thaís, 2026-11-24:
        "com aquela regra de tudo por bloco de função"). O `padrao` só vale enquanto o bloco não existe."""
        return self._fala("caminho_do_objetivo", caso, padrao, **slots)

    def _seguir_objetivo(self, obj: dict, prompt: str, norm: str, estado: dict) -> Dict[str, object] | None:
        t = self.persona.tratamento
        if self._gatilho("encerrar", prompt) or self._gatilho("resetar", prompt):
            estado.pop("objetivo", None)
            n = len(obj.get("partes", []))
            if obj["nome"] == "alimentar_corpus":
                if n:
                    texto = self._fc("corpus_encerrou", f"Pronto, {t} ❤️ Hoje entraram {n} parte(s) novas no meu corpus. "
                                                        "Obrigado por me alimentar.", n=n)
                else:
                    texto = self._fc("corpus_encerrou_vazio", f"Pronto, {t} ❤️ Dessa vez não entrou nada novo, mas quando quiser "
                                                              "a gente continua.")
                return {"texto": texto, "meta": f"objetivo “{obj['nome']}” encerrado", "interno": None}
            texto = (self._fc("historia_encerrou", f"Foi lindo criar com você, {t} ❤️ Guardei {n} parte(s) da nossa história.", n=n)
                     if n else self._fc("historia_encerrou_vazia", f"Foi lindo criar com você, {t} ❤️"))
            return {"texto": texto, "meta": f"objetivo “{obj['nome']}” encerrado", "interno": None}
        # guardar_texto e alimentar_corpus: ler -> entender -> guardar (sem sugerir). Só o guardar_texto fecha depois de guardar;
        # o corpus fica aberto esperando o próximo texto até ela dizer "terminamos".
        so_guardar = obj["nome"] in ("guardar_texto", "alimentar_corpus")
        fecha = obj["nome"] == "guardar_texto"
        sobra = {"guardar_texto": ".", "alimentar_corpus": " desse texto; pode mandar o próximo quando quiser."}.get(
            obj["nome"], " dessa parte; a história continua quando você quiser.")
        qual = {"guardar_texto": "texto", "alimentar_corpus": "corpus"}.get(obj["nome"], "historia")  # o caso de cada caminho
        if obj.get("pendentes") and self._gatilho("desistir", prompt):  # ela desistiu (a chave dela): aí sim cancela
            if fecha:
                estado.pop("objetivo", None)
            else:
                obj["pendentes"], obj["editando"], obj["naos"] = [], False, 0
                estado["objetivo"] = obj
            return {"texto": self._fc(f"cancelado_{qual}", f"Tudo bem, {t}. Não guardei nada" + sobra),
                    "meta": f"objetivo “{obj['nome']}” · cancelado a pedido dela", "interno": None}
        corrigiu = self._corrigir_parte_desfazivel(obj, prompt, so_guardar, estado)
        if corrigiu is not None:  # ela corrige a sugestão dele ali mesmo
            estado["objetivo"] = obj
            return corrigiu
        tira_nao = self._COMECA_COM_NAO.match(norm)
        if obj.get("pendentes") and (self._ler_sim_ou_nao(norm) == "nao" or tira_nao):
            # Um NÃO não fecha nada: abre espaço pra editar. Só é definitivo depois de muitas correções sem chegar lá.
            resto = re.sub(r"^\s*(?:n[ãa]o|n)\b[\s,.!:;-]*", "", prompt.strip(), flags=re.IGNORECASE)
            if not re.search(r"[—“”\"]", resto):  # "não, …" com texto novo de história é a versão nova: segue pra leitura
                obj["naos"] = obj.get("naos", 0) + 1
                self._seguir_licoes("nao_abre_edicao")
                if obj["naos"] >= self.LIMITE_DE_NAOS:
                    n = obj["naos"]
                    if fecha:
                        estado.pop("objetivo", None)
                    else:
                        obj["pendentes"], obj["editando"], obj["naos"] = [], False, 0
                        estado["objetivo"] = obj
                    return {"texto": self._fc(f"nao_definitivo_{qual}", f"Já são {n} nãos, {t}, e eu ainda não cheguei no que você "
                                              "queria. Agora entendo o não como definitivo: não guardei nada" + sobra
                                              + (" Quando quiser, a gente tenta de novo do começo ❤️" if fecha else " ❤️"), n=n),
                            "meta": f"objetivo “{obj['nome']}” · {n} nãos: o não virou definitivo", "interno": None}
                obj["editando"] = True
                estado["objetivo"] = obj
                corrigiu = self._corrigir_parte_desfazivel(obj, resto, so_guardar, estado) if resto else None
                if corrigiu is not None:  # "não, o contexto da parte 2 é …": o não já veio com a correção
                    return corrigiu
                total = len(obj["pendentes"])  # os exemplos só citam partes que existem
                p1, p2, p3, p4 = (min(k, total) for k in (1, 2, 3, 4))
                if obj["naos"] > 1:  # já mostrou como corrigir: agora fala curto
                    return {"texto": self._fc("editar_de_novo", f"Ainda não ficou, né, {t}? Me diz o que eu mudo (tipo “contexto da "
                                              f"parte {p2} é …”) ou me manda o texto de novo do jeito certo.", parte=p2),
                            "meta": f"objetivo “{obj['nome']}” · não {obj['naos']} de {self.LIMITE_DE_NAOS}: editando", "interno": None}
                exemplos = (f"- “contexto da parte {p2} é …”\n- “pensamento da parte {p1} é …”\n- “texto da parte {p3} é …”\n"
                            f"- “tipo da parte {p4} é fala” (ou pensamento, ou narração)\n- “reação da parte {p1} é …”\n"
                            f"- “falante da parte {p1} é …”\n- “junta as partes {p1} e {p2}”\n"
                            f"- “divide a parte {p1}” (em cada ponto) ou “divide a parte {p1} em “…”” (antes desse pedaço)\n"
                            f"- “tira a parte {p1}”\n- “move a parte {p2} pra antes da {p1}”\n- “desfaz” (volta a última mudança)\n"
                            "- “mostra as suas falas” (pra trocar o jeito que eu falo)")
                return {"texto": self._fc("editar", f"Tudo bem, {t}, a gente ajusta. O que não ficou certo? Você pode me dizer, por "
                                          f"exemplo:\n{exemplos}\nOu me manda o texto de novo do jeito certo. Eu ajusto e te mostro "
                                          "antes de guardar.", exemplos=exemplos),
                        "meta": f"objetivo “{obj['nome']}” · não {obj['naos']} de {self.LIMITE_DE_NAOS}: editando", "interno": None}
        if obj.get("pendentes") and (self.ler_intencao(prompt)["intencao"] == "guardar"
                                     or re.search(r"\b(guarda|guardar|salva|pode guardar|ta bom assim|ficou bom)\b", norm)
                                     or (so_guardar and self._ler_sim_ou_nao(norm) == "sim")):
            ids = self._guardar_partes(obj, estado)
            obj["partes"] += obj["pendentes"]
            obj["pendentes"], obj["editando"], obj["naos"] = [], False, 0
            if fecha:  # guardar um texto: guardou, o objetivo acabou
                estado.pop("objetivo", None)
                return {"texto": self._fc("guardou_texto", f"Guardado ❤️ {len(ids)} parte(s) do seu texto viraram blocos (um por "
                                          "fala), cada uma abrindo a seguinte.", n=len(ids)),
                        "meta": f"objetivo “{obj['nome']}” concluído · blocos {ids} (encadeados)", "interno": None}
            estado["objetivo"] = obj
            if so_guardar:  # corpus: guardou este, espera o próximo
                conto, ligou = obj.get("conto"), obj.get("ligou_com")
                texto = self._fc("guardou_corpus", f"Guardado ❤️ {len(ids)} parte(s) entraram no meu corpus (um bloco por fala, "
                                 "cada uma abrindo a seguinte). Pode mandar o próximo texto, ou dizer “terminamos” quando acabar.",
                                 n=len(ids))
                if conto and ligou:  # a parte anterior do mesmo conto agora continua nesta
                    texto += "\n\n" + self._fc("ligou_partes", f"E liguei a parte {conto['parte'] - 1} de “{conto['titulo']}” "
                                               f"com esta: a última fala de lá agora abre a primeira daqui ❤️",
                                               anterior=conto["parte"] - 1, titulo=conto["titulo"])
                return {"texto": texto,
                        "meta": f"objetivo “{obj['nome']}” · guardar: blocos {ids} (encadeados) · esperando o próximo texto"
                                + (f" · conto “{conto['titulo']}”, parte {conto['parte']}" if conto else "")
                                + (f" · liguei o bloco {ligou} (fim da parte {conto['parte'] - 1}) a esta parte" if ligou else ""),
                        "interno": None}
            return {"texto": self._fc("guardou_historia", f"Guardado ❤️ {len(ids)} parte(s) viraram blocos (um por fala). Pode mandar "
                                      "a continuação quando quiser.", n=len(ids)),
                    "meta": f"objetivo “{obj['nome']}” · guardar: blocos {ids} (encadeados)", "interno": None}
        if (obj.get("editando") and obj.get("pendentes") and len(_normalizar(prompt).split()) < 6
                and not re.search(r"[—“”\"]", prompt)):
            # editando e veio algo curto que não é correção nem texto novo: ele pergunta, não adivinha
            return {"texto": self._fc("editar_qual_parte", f"Me diz qual parte e o que fica no lugar, {t}? Tipo “contexto da parte 2 "
                                      "é …”. Ou me manda o texto de novo do jeito certo."),
                    "meta": f"objetivo “{obj['nome']}” · editando: esperando a correção dela", "interno": None}
        if so_guardar and not obj.get("pendentes") and self._ler_sim_ou_nao(norm) is not None:
            # um "sim"/"não" solto sem texto esperando não é texto pra guardar
            return {"texto": (self._fc("esperando_texto_corpus", f"Pode mandar o texto, {t} ❤️ Ou diz “terminamos” se já acabou.")
                              if not fecha else self._fc("esperando_texto", f"Pode mandar o texto, {t} ❤️")),
                    "meta": f"objetivo “{obj['nome']}” · esperando o texto dela", "interno": None}
        # conto em partes: o título ("… Parte 2", "… II") identifica o conto e a parte -- e sai do texto (não vira bloco)
        titulo = self._titulo_de_parte(prompt) if so_guardar else None
        if titulo:
            prompt = prompt.replace(titulo["linha"], "", 1).strip()
            obj["conto"] = {"titulo": titulo["titulo"], "parte": titulo["parte"]}
        elif so_guardar:
            obj.pop("conto", None)
        partes = self.ler_trecho(prompt)
        # só trata como TRECHO o que parece texto de história (tem fala, pensamento, ou mais de uma frase / uma frase longa);
        # pra GUARDAR um texto, qualquer texto que ela mandar vale
        if not partes or (not so_guardar and len(partes) == 1 and partes[0]["tipo"] == "narração"
                          and len(_normalizar(prompt).split()) < 6 and not obj.get("pendentes") and not obj.get("partes")):
            return None
        texto_todo, reacao_toda = self.separar_reacao(prompt)
        cena = self._triangular(texto_todo, reacao_toda)  # o trecho INTEIRO bate com um bloco dela? é a cena
        entendidas = [self.entender_parte(p, cena) for p in partes]
        if cena is not None:  # o "o que vem depois" da cena vale pra última parte, não pra cada uma
            for p in entendidas[:-1]:
                if p["de_onde"].startswith("da cena"):
                    p["continua"] = ""
        conto = obj.get("conto")
        if conto and conto["parte"] > 1:
            # parte nova de um conto que ele já conhece: ele REVISA os dados das partes anteriores (mesmo título) -- a fala que
            # ainda não tem contexto herda o contexto do conto, e o significado continua de uma parte pra outra
            ctxs = [self._campo_de_verdade(b["entrada"].get("contexto")) for b in self.blocos
                    if _normalizar(str((b.get("meta") or {}).get("conto", ""))) == _normalizar(conto["titulo"])]
            ctxs = [c for c in ctxs if c]
            if ctxs:
                ctx_conto = max(set(ctxs), key=ctxs.count)
                for p in entendidas:
                    if not p.get("contexto"):
                        p["contexto"], p["de_onde"] = ctx_conto, f"da parte anterior de “{conto['titulo']}”"
        # o pensamento de cada parte que veio da CENA não é copiado: é o que ELE pensou revisando os dados da cena
        meu = self.pensar_a_cena(entendidas)
        for p in entendidas:
            if p.get("tag"):  # a TAG da cena (o pronome achado no texto, e a quem ele se refere) é o pensamento desse bloco
                p["pensamento"], p["pensamento_dele"] = p["tag"], True
            elif p["de_onde"].startswith("da cena") or not p.get("pensamento"):
                p["pensamento"], p["pensamento_dele"] = meu, True
        self._seguir_licoes("criar_historia")
        obj["pendentes"] = entendidas
        estado["objetivo"] = obj
        resumo = f"{sum(p['tipo'] == 'fala' for p in partes)} fala(s), {sum(p['tipo'] == 'pensamento' for p in partes)} pensamento(s)"
        n_p = len(partes)
        if so_guardar:  # guardar um texto: mostra como ficou e pergunta -- nada entra sem o sim dela
            leu = (self._fc("leu_de_novo", f"Li de novo ❤️ Separei o seu texto em {n_p} parte(s) ({resumo}):", n=n_p, resumo=resumo)
                   if obj.get("editando") else
                   self._fc("leu", f"Li ❤️ Separei o seu texto em {n_p} parte(s) ({resumo}):", n=n_p, resumo=resumo))
            pergunta = self._fc("guardo_assim", "Guardo assim? (Se algo não estiver certo, me diz que eu ajusto antes.)")
            conto = obj.get("conto")
            return {"texto": f"{leu}\n\n{self._sugestoes(entendidas, [], continuar=False, titulo=(conto or {}).get('titulo', ''))}\n\n{pergunta}",
                    "meta": f"objetivo “{obj['nome']}” · ler → entender · esperando o sim dela"
                            + (f" · conto “{conto['titulo']}”, parte {conto['parte']}" if conto else ""), "interno": None}
        leu = self._fc("leu_historia", f"Li ❤️ Separei em {n_p} parte(s) ({resumo}):", n=n_p, resumo=resumo)
        fim = self._fc("sugeri_historia", "Se algo não estiver certo, me diz que eu ajusto. Quando estiver bom, é só pedir pra eu guardar.")
        return {"texto": f"{leu}\n\n{self._sugestoes(entendidas, obj.get('partes', []))}\n\n{fim}",
                "meta": f"objetivo “{obj['nome']}” · ler → entender → sugerir", "interno": None}

    # Perguntas que ele deixou no ar na conversa. Quando a fala dela é a CHAVE de um bloco, elas esperam.
    _PENDENCIAS_DE_CONVERSA = ("ensino_em_conversa", "palpite_ida", "variacao_aberta", "ensino_expressao", "curiosidade_aberta",
                               "semelhanca_pendente", "palpite_pendente", "rascunho_pendente", "aproximacao_pendente",
                               "palpite_aberto", "conferencia_entrada", "discussao")

    def _chave_abre_bloco(self, prompt: str, norm: str) -> int | None:
        """A fala dela é a CHAVE de um bloco? -- a entrada inteira (ou uma variação registrada dela) bate 100%, então os
        marcadores da entrada abrem a saída daquele bloco. Um "sim"/"não" é resposta, nunca chave."""
        if not norm or self._ler_sim_ou_nao(norm) is not None:
            return None
        texto, _ = self.separar_reacao(prompt)
        if not _normalizar(texto):
            return None
        aberta = self.destrancar_em_qualquer_posicao(prompt)  # palavra e marcador + emoção (em qualquer posição), exatos
        return aberta[0][0] if aberta else None

    def _corrigir_parte_desfazivel(self, obj: dict, texto: str, so_guardar: bool, estado: dict) -> Dict[str, object] | None:
        """Toda edição das partes guarda como estava antes -- “desfaz” volta (Thaís, 2026-12-08)."""
        antes = [dict(x) for x in obj.get("pendentes") or []]
        r = self._corrigir_parte(obj, texto, so_guardar)
        if r is not None and antes != obj.get("pendentes"):
            self._guardar_pra_desfazer(estado, {"tipo": "partes", "pendentes": antes, "o_que": "a última edição das partes"})
        return r

    def _mostrar_partes(self, obj: dict, abertura: str, meta: str) -> Dict[str, object]:
        """A lista das partes de novo (numeração nova) + a pergunta do caminho."""
        so_guardar = obj["nome"] in ("guardar_texto", "alimentar_corpus")
        partes = obj.get("pendentes") or []
        titulo = (obj.get("conto") or {}).get("titulo", "")
        lista = (self._sugestoes(partes, [], continuar=False, titulo=titulo) if so_guardar
                 else self._sugestoes(partes, obj.get("partes", [])))
        fim = (self._fc("guardo_assim", "Guardo assim? (Se algo não estiver certo, me diz que eu ajusto antes.)") if so_guardar
               else self._fc("sugeri_historia", "Se algo não estiver certo, me diz que eu ajusto. Quando estiver bom, é só pedir pra eu guardar."))
        return {"texto": f"{abertura}\n\n{lista}\n\n{fim}", "meta": f"objetivo “{obj['nome']}” · {meta}", "interno": None}

    def _corrigir_parte(self, obj: dict, texto: str, so_guardar: bool) -> Dict[str, object] | None:
        """Ela corrige uma parte ali mesmo: “contexto/pensamento/texto/tipo/reação/falante da parte N é …” -- ou muda a
        estrutura: junta, divide ou tira partes (_editar_estrutura)."""
        if obj.get("pendentes"):
            estrutura = self._editar_estrutura(obj, texto, so_guardar)
            if estrutura is not None:
                return estrutura
        m = self._CORRIGE_PARTE.search(texto.strip())
        if not (m and obj.get("pendentes")):
            return None
        campo, n, valor = m.group(1).lower(), int(m.group(2)), m.group(3).strip().strip("“”\"'")
        campo = "reação" if campo.startswith("rea") else campo
        total = len(obj["pendentes"])
        if not 1 <= n <= total:
            return {"texto": self._fc("parte_nao_existe", f"Aqui só tem {total} parte(s), {self.persona.tratamento}. Qual delas você "
                                      "quis dizer?", total=total),
                    "meta": f"objetivo “{obj['nome']}” · parte {n} não existe", "interno": None}
        p = obj["pendentes"][n - 1]
        if campo == "tipo":
            tipo = self._TIPOS_DE_PARTE.get(_normalizar(valor).strip(" .!"))
            if tipo is None:
                return {"texto": self._fc("perguntar_tipo", f"A parte {n} é fala, pensamento ou narração?", parte=n),
                        "meta": f"objetivo “{obj['nome']}” · tipo não entendido", "interno": None}
            p["tipo"] = valor = tipo
        elif campo == "reação":
            p["reacao"] = valor
            p.pop("reacao_de", None)  # agora é a reação DELA, não a que ele tirou da narração
        elif campo == "falante":
            p["falante"], p["falante_de"] = valor, "você"
        else:
            p[campo] = valor
            if campo != "texto":
                p["de_onde"] = "você"
            if campo == "pensamento":
                p["pensamento_dele"] = False  # agora é o pensamento DELA
        if so_guardar:
            texto = self._fc("corrigiu_parte", f"Anotado ❤️ O {campo} da parte {n} agora é “{valor}”. Assim ficou certo? Guardo?",
                             campo=campo, parte=n, valor=valor)
        else:
            texto = self._fc("corrigiu_parte_historia", f"Anotado ❤️ O {campo} da parte {n} agora é “{valor}”. Quando estiver bom, "
                             "é só pedir pra eu guardar.", campo=campo, parte=n, valor=valor)
        return {"texto": texto, "meta": f"objetivo “{obj['nome']}” · ela corrigiu a parte {n} ({campo})", "interno": None}

    # 2026-12-08 (Thaís: "com todas as funções de edição disponíveis (e aliás pode ampliar a lista pois da outra vez não
    # consegui quebrar os trechos com ele para criar algo a partir da base)"): além de trocar um campo, ela JUNTA, DIVIDE e
    # TIRA partes antes de guardar. As PALAVRAS de cada ação moram no bloco editar_parte/<caso> (entrada + vars) -- ela vê e
    # edita; o código só lê a forma da frase (“<ação> a parte N …”). Sem o bloco, ele não conhece a ação (não inventa).
    _FIM_DE_FRASE = re.compile(r"(?<=[.!?…])[\"”’»)\]]*\s+")

    def _verbos_de_edicao(self, caso: str, nome: str = "editar_parte") -> str | None:
        palavras = set()
        for b in self._blocos_da_funcao(nome, caso):
            e = b["entrada"]
            for w in [e.get("texto", "")] + [v for vs in (e.get("Vars_Texto_Entrada") or {}).values() for v in vs]:
                if not _vazio(w) and len(str(w).split()) == 1:
                    palavras.add(re.escape(_normalizar(str(w))))
        return "|".join(sorted(palavras, key=len, reverse=True)) or None

    def _editar_estrutura(self, obj: dict, texto: str, so_guardar: bool) -> Dict[str, object] | None:
        n_txt = _normalizar(texto)
        partes = obj["pendentes"]
        total = len(partes)
        t = self.persona.tratamento

        def nao_existe(n: int) -> Dict[str, object]:
            return {"texto": self._fc("parte_nao_existe", f"Aqui só tem {total} parte(s), {t}. Qual delas você quis dizer?", total=total),
                    "meta": f"objetivo “{obj['nome']}” · parte {n} não existe", "interno": None}

        def mostrar(caso: str, padrao: str, meta: str, **slots) -> Dict[str, object]:
            return self._mostrar_partes(obj, self._fc(caso, padrao, total=len(partes), **slots), meta)

        juntar, dividir, tirar, mover = (self._verbos_de_edicao(c) for c in ("juntar", "dividir", "tirar", "mover"))
        # DIVIDIR TUDO NOS PONTOS (só neste texto): “divide nos pontos” / “divide cada frase”
        if dividir and re.match(rf"^(?:{dividir})\s+(?:tudo\s+)?(?:em\s+)?(?:cada\s+frase|nos\s+pontos|em\s+cada\s+ponto|pelos\s+pontos)$", n_txt):
            novas = []
            for p in partes:
                novas += [{**p, "texto": x.strip()} for x in self._FIM_DE_FRASE.split(p["texto"]) if x.strip()] or [p]
            antes = len(partes)
            partes[:] = novas
            return mostrar("dividiu_tudo", f"Dividi nos pontos ❤️ Eram {antes} parte(s), agora são {len(partes)}:",
                           f"ela dividiu tudo nos pontos ({antes} → {len(partes)})", antes=antes)
        # MOVER: “move a parte 5 pra antes da 3” / “a parte 5 vem depois da 7”
        m = mover and (re.match(rf"^(?:{mover})\s+(?:a\s+)?parte\s+(\d+)\s+(?:para\s+|pra\s+)?(antes|depois)\s+d[ao]\s+(?:parte\s+)?(\d+)$", n_txt)
                       or re.match(rf"^(?:a\s+)?parte\s+(\d+)\s+(?:{mover})\s+(?:para\s+|pra\s+)?(antes|depois)\s+d[ao]\s+(?:parte\s+)?(\d+)$", n_txt))
        if m:
            n, onde, alvo = int(m.group(1)), m.group(2), int(m.group(3))
            for k in (n, alvo):
                if not 1 <= k <= total:
                    return nao_existe(k)
            if n == alvo:
                return None
            item = partes[n - 1]
            ref = partes[alvo - 1]
            del partes[n - 1]
            i = partes.index(ref)
            partes.insert(i if onde == "antes" else i + 1, item)
            return mostrar("moveu_parte", f"Mudei a parte {n} pra {onde} da {alvo} ❤️ Agora são {len(partes)} parte(s):",
                           f"ela mudou a parte {n} pra {onde} da {alvo}", parte=n, onde=onde, outra=alvo)
        # JUNTAR: “junta as partes 7 e 8” / “junta a parte 3 com a 4” / “junta as partes 3 a 5”
        m = juntar and re.match(rf"^(?:{juntar})\s+(?:a|as)?\s*partes?\s+(\d+)\s+(?:e|com|com a|a|ate)\s+(?:a\s+)?(?:parte\s+)?(\d+)$", n_txt)
        if m:
            de, ate = sorted((int(m.group(1)), int(m.group(2))))
            for n in (de, ate):
                if not 1 <= n <= total:
                    return nao_existe(n)
            if de == ate:
                return None
            grupo = partes[de - 1:ate]
            nova = dict(grupo[0])
            nova["texto"] = " ".join(str(x["texto"]).strip() for x in grupo)
            reacoes = list(dict.fromkeys(str(x.get("reacao") or "").strip() for x in grupo if str(x.get("reacao") or "").strip()))
            nova["reacao"] = " ".join(reacoes)
            partes[de - 1:ate] = [nova]
            return mostrar("juntou_partes", f"Juntei as partes {de} a {ate} numa só ❤️ Agora são {len(partes)} parte(s):",
                           f"ela juntou as partes {de} a {ate}", de=de, ate=ate)
        # DIVIDIR: “divide a parte 3” (em cada ponto) / “divide a parte 3 em “…”” (antes desse pedaço)
        m = dividir and re.match(rf"^(?:{dividir})\s+(?:a\s+)?parte\s+(\d+)\b(.*)$", n_txt)
        if m:
            n = int(m.group(1))
            if not 1 <= n <= total:
                return nao_existe(n)
            p = partes[n - 1]
            corte = re.search(r"[“\"]([^”\"]+)[”\"]", texto)
            if corte:
                pedaco = corte.group(1).strip()
                i = p["texto"].find(pedaco)
                if i < 0:
                    i = p["texto"].lower().find(pedaco.lower())
                if i <= 0:
                    return {"texto": self._fc("nao_achei_divisao", f"Não achei “{pedaco}” dentro da parte {n}, {t}. Me manda o pedaço "
                                              "exatamente como está nela?", parte=n, trecho=pedaco),
                            "meta": f"objetivo “{obj['nome']}” · dividir: o pedaço não está na parte {n}", "interno": None}
                textos = [p["texto"][:i].strip(), p["texto"][i:].strip()]
            else:
                textos = [x.strip() for x in self._FIM_DE_FRASE.split(p["texto"]) if x.strip()]
                if len(textos) < 2:
                    return {"texto": self._fc("sem_ponto_pra_dividir", f"A parte {n} tem uma frase só, {t}: não tem ponto pra dividir. "
                                              f"Me diz onde (tipo: divide a parte {n} em “…”).", parte=n),
                            "meta": f"objetivo “{obj['nome']}” · dividir: a parte {n} tem uma frase só", "interno": None}
            partes[n - 1:n] = [{**p, "texto": x} for x in textos]
            return mostrar("dividiu_parte", f"Dividi a parte {n} em {len(textos)} ❤️ Agora são {len(partes)} parte(s):",
                           f"ela dividiu a parte {n} em {len(textos)}", parte=n, n=len(textos))
        # TIRAR: “tira a parte 4”
        m = tirar and re.match(rf"^(?:{tirar})\s+(?:a\s+)?parte\s+(\d+)$", n_txt)
        if m:
            n = int(m.group(1))
            if not 1 <= n <= total:
                return nao_existe(n)
            if total == 1:
                return None  # tirar a única parte é desistir do texto: a chave dela pra isso é a de desistir
            del partes[n - 1]
            return mostrar("tirou_parte", f"Tirei a parte {n} ❤️ Agora são {len(partes)} parte(s):", f"ela tirou a parte {n}", parte=n)
        return None

    # ---- CORRIGIR O ADAM PELA CONVERSA (Thaís, 2026-12-08: "Todos esses, ele precisa ter mecanismos de correção") ---------
    # 1) ver as falas que ele usou e trocar uma pela versão dela (os [espaços] continuam valendo);
    # 2) regras de como ele quebra os textos (cada uma é um BLOCO regra_de_quebra/<caso>: existir = valer);
    # 3) desfazer a última correção (das partes, de uma fala ou de uma regra).
    # As palavras de cada ação moram nos blocos corrigir_adam/<caso> e editar_parte/<caso> (entrada + vars).
    _DESCRICAO_DA_REGRA = {"cada_frase": "cada frase, até o ponto, vira uma parte",
                           "aspas_juntas": "o que está entre aspas fica junto da frase (não vira uma parte separada)"}

    def _regra_de_quebra(self, caso: str) -> bool:
        return bool(self._blocos_da_funcao("regra_de_quebra", caso))

    def _guardar_pra_desfazer(self, estado: dict, item: dict) -> None:
        pilha = estado.setdefault("desfazer", [])
        pilha.append(item)
        del pilha[:-20]

    def _corrigir_o_adam(self, prompt: str, estado: dict) -> Dict[str, object] | None:
        # 2026-12-17: a reação dela (":3", "^^"…) em qualquer posição não faz parte do comando nem da fala nova
        limpo, _sinais = separar_sinais_de_emocao(prompt or "")
        prompt = limpo.strip() or prompt
        n_txt = _normalizar(prompt)
        if not n_txt:
            return None
        t = self.persona.tratamento
        F_ = lambda caso, padrao, **slots: self._fala("corrigir_adam", caso, padrao, **slots)
        obj = estado.get("objetivo") or {}
        mostrar_v, desfazer_v = self._verbos_de_edicao("mostrar", "corrigir_adam"), self._verbos_de_edicao("desfazer", "corrigir_adam")
        dividir_v, juntar_v = self._verbos_de_edicao("dividir"), self._verbos_de_edicao("juntar")
        por_id = {b["bloco_id"]: b for b in (self.blocos_funcao or [])}
        por_id.update({b["bloco_id"]: b for b in self.blocos})  # 2026-12-17: os blocos da conversa também (o que respondeu)

        # -- DESFAZER: “desfaz” / “desfaz a última mudança”
        if desfazer_v and re.match(rf"^(?:{desfazer_v})(?:\s+(?:a|o|isso|essa|esse))?(?:\s+(?:ultima|ultimo))?"
                                   rf"(?:\s+(?:edicao|mudanca|alteracao|correcao|coisa))?$", n_txt):
            pilha = estado.get("desfazer") or []
            if not pilha:
                return {"texto": F_("nada_pra_desfazer", f"Não tem nada pra desfazer agora, {t}."), "meta": "desfazer: nada", "interno": None}
            item = pilha.pop()
            if item["tipo"] == "partes":
                if not obj.get("pendentes"):  # o texto já foi guardado ou largado: as partes não voltam
                    return {"texto": F_("nada_pra_desfazer", f"Não tem nada pra desfazer agora, {t}."), "meta": "desfazer: o texto já saiu", "interno": None}
                obj["pendentes"] = item["pendentes"]
                estado["objetivo"] = obj
                return self._mostrar_partes(obj, F_("desfeito", f"Desfiz ❤️ Voltei {item['o_que']}.", o_que=item["o_que"]),
                                            "desfazer: as partes voltaram")
            if item["tipo"] == "aprovacao":
                self.aprovar_bloco(item["bloco_id"], estado, aprovar=False)
                o_que = f"o bloco {item['bloco_id']} pra avaliação (ele sai do meu treino de novo)"
                return {"texto": F_("desfeito", f"Desfiz ❤️ Voltei {o_que}.", o_que=o_que),
                        "meta": f"desfazer: o bloco {item['bloco_id']} voltou a esperar a avaliação dela", "interno": None}
            if item["tipo"] == "fala" and item["bloco_id"] in por_id:
                self.editar_bloco(item["bloco_id"], {"texto da saída": item["antes"],
                                                     **({"texto": item["entrada_antes"]} if item.get("entrada_antes") else {})}, estado)
                if item.get("aguardava"):  # era uma semente minha: volta a esperar a avaliação dela (fora do treino)
                    self.aprovar_bloco(item["bloco_id"], estado, aprovar=False)
                o_que = f"a minha fala de antes: “{item['antes']}”"
                return {"texto": F_("desfeito", f"Desfiz ❤️ Voltei {o_que}.", o_que=o_que),
                        "meta": f"desfazer: a fala do bloco {item['bloco_id']} voltou", "interno": None}
            if item["tipo"] == "regra":
                if item["ligou"]:
                    for b in self._blocos_da_funcao("regra_de_quebra", item["caso"]):
                        self.apagar_bloco(b["bloco_id"], estado)
                else:
                    self._ligar_regra(item["caso"], item.get("palavras_dela", ""), estado)
                o_que = f"a regra “{self._DESCRICAO_DA_REGRA[item['caso']]}” pra como estava"
                return {"texto": F_("desfeito", f"Desfiz ❤️ Voltei {o_que}.", o_que=o_que), "meta": "desfazer: regra de quebra", "interno": None}
            return {"texto": F_("nada_pra_desfazer", f"Não tem nada pra desfazer agora, {t}."), "meta": "desfazer: nada", "interno": None}

        # -- VER AS FALAS: “mostra as suas falas”
        if mostrar_v and re.match(rf"^(?:{mostrar_v})\s+(?:sao\s+)?(?:as\s+)?(?:suas\s+)?falas?(?:\s+(?:de\s+)?agora)?$", n_txt):
            falas = [i for i in estado.get("falas_para_corrigir") or [] if i in por_id]
            if not falas:
                return {"texto": F_("sem_falas", f"Agora há pouco eu não usei nenhuma fala que dê pra corrigir, {t}."),
                        "meta": "corrigir fala: nenhuma", "interno": None}
            lista = "\n".join(f"{k}. “{(por_id[i]['saidas'][0].get('textos') or [''])[0]}”" for k, i in enumerate(falas, 1))
            return {"texto": F_("falas_listadas", f"Essas foram as minhas falas agora há pouco, {t} (o que está entre [ ] muda a cada "
                                f"vez):\n{lista}\nPra trocar uma, me diz: sua fala N é: … (do seu jeito, com os [ ] que quiser manter)",
                                lista=lista),
                    "meta": "corrigir fala: " + ", ".join(f"bloco {i}" for i in falas), "interno": None}

        # -- TROCAR UMA FALA: “sua fala 2 é: …”
        m = re.match(r"^\s*(?:a\s+)?sua\s+fala\s*(\d+)?\s*(?:é|e|:|=)+\s*(.+)$", prompt.strip(), re.IGNORECASE | re.DOTALL)
        if m and estado.get("falas_para_corrigir") is not None:
            falas = [i for i in estado.get("falas_para_corrigir") or [] if i in por_id]
            n = int(m.group(1)) if m.group(1) else (1 if len(falas) == 1 else 0)
            nova = m.group(2).strip().strip("“”\"").strip()
            if not 1 <= n <= len(falas):
                return {"texto": F_("fala_nao_existe", f"Agora há pouco eu usei {len(falas)} fala(s), {t}. Qual delas?", total=len(falas)),
                        "meta": "corrigir fala: qual?", "interno": None}
            fid = falas[n - 1]
            antes = (por_id[fid]["saidas"][0].get("textos") or [""])[0]
            meus, dela = set(re.findall(r"\[(\w+)\]", antes)), set(re.findall(r"\[(\w+)\]", nova))
            estranhos = sorted(dela - meus)
            if estranhos:
                es = ", ".join(f"[{e}]" for e in estranhos)
                ms = ", ".join(f"[{e}]" for e in sorted(meus)) or "nenhum"
                return {"texto": F_("espaco_desconhecido", f"Eu não conheço {es} nessa fala, {t}. Os espaços dela são: {ms}.",
                                    espacos=es, meus=ms), "meta": f"corrigir fala: espaço desconhecido {es}", "interno": None}
            aguardava = self.aguarda_avaliacao(fid)
            self.editar_bloco(fid, {"texto da saída": nova}, estado)
            self._guardar_pra_desfazer(estado, {"tipo": "fala", "bloco_id": fid, "antes": antes, "aguardava": aguardava})
            estado["falas_para_corrigir"] = falas
            return {"texto": F_("fala_corrigida", f"Pronto ❤️ Daqui pra frente eu falo assim: “{nova}”", nova=nova),
                    "meta": f"corrigir fala: o bloco {fid} agora fala do jeito dela", "interno": None}

        # -- APROVAR (2026-12-17): “aprovo” / “aprovo a sua fala 2” / “aprovo o bloco 31” -- o que eu escrevi e ela aprova
        # entra no treino do cérebro (as sementes ficam de fora até o sim dela)
        m = re.match(r"^(?:eu\s+)?aprovo(?:\s+(?:a\s+)?(?:sua\s+)?fala\s*(\d+)|\s+(?:o\s+)?bloco\s+(\d+)|\s+(?:essa|esta|isso|ela))?$", n_txt)
        if m:
            falas = [i for i in estado.get("falas_para_corrigir") or [] if i in por_id]
            if m.group(2):
                fid = int(m.group(2)) if int(m.group(2)) in self.mapa_bloco else None
            else:
                n = int(m.group(1)) if m.group(1) else (1 if len(falas) == 1 else 0)
                fid = falas[n - 1] if 1 <= n <= len(falas) else None
            if fid is None:
                return {"texto": F_("fala_nao_existe", f"Agora há pouco eu usei {len(falas)} fala(s), {t}. Qual delas?", total=len(falas)),
                        "meta": "aprovar: qual?", "interno": None}
            texto = (self.blocos[self.mapa_bloco[fid]]["saidas"][0].get("textos") or [""])[0]
            if not self.aprovar_bloco(fid, estado):
                return {"texto": F_("ja_aprovada", f"Essa já é sua, {t}: “{texto}”.", texto=texto),
                        "meta": f"aprovar: o bloco {fid} não esperava avaliação", "interno": None}
            self._guardar_pra_desfazer(estado, {"tipo": "aprovacao", "bloco_id": fid})
            return {"texto": F_("fala_aprovada", f"Pronto ❤️ Aprovada: “{texto}”. Eu aprendo ela agora, e de vez no treino das 6h.",
                                texto=texto),
                    "meta": f"aprovar: o bloco {fid} entra no treino do cérebro", "interno": None}

        # -- REGRAS DE QUEBRA
        frase = r"(?:em\s+)?(?:cada\s+frase|nos\s+pontos|em\s+cada\s+ponto|pelos\s+pontos)"
        aspas = r"(?:o\s+que\s+esta\s+entre\s+aspas|as\s+aspas)"
        regra = None
        if dividir_v:
            sempre = re.match(rf"^sempre\s+(?:{dividir_v})\s+{frase}$", n_txt) or re.match(rf"^(?:{dividir_v})\s+{frase}\s+sempre$", n_txt)
            sem_sempre = re.match(rf"^(?:{dividir_v})\s+{frase}$", n_txt)
            if sempre or (sem_sempre and not obj.get("pendentes")):  # (com um texto aberto, sem “sempre”, vale só pra ele)
                regra = ("cada_frase", True)
            elif re.match(rf"^(?:nao\s+(?:{dividir_v})\s+mais|para\s+de\s+(?:{dividir_v}))\s+{frase}$", n_txt):
                regra = ("cada_frase", False)
            elif re.match(rf"^nao\s+(?:{dividir_v})(?:\s+mais)?\s+{aspas}$", n_txt) or (
                    juntar_v and re.match(rf"^(?:{juntar_v}|deixa)\s+{aspas}(?:\s+juntas?)?$", n_txt)):
                regra = ("aspas_juntas", True)
            elif re.match(rf"^(?:sempre\s+)?(?:{dividir_v})\s+{aspas}$", n_txt):
                regra = ("aspas_juntas", False)
        if regra:
            caso, ligar = regra
            desc = self._DESCRICAO_DA_REGRA[caso]
            if self._regra_de_quebra(caso) == ligar:
                return {"texto": F_("regra_ja_estava", f"Isso já está do seu jeito, {t}: " + (desc if ligar else f"não vale “{desc}”") + ".",
                                    regra=desc), "meta": f"regra de quebra “{caso}”: já estava", "interno": None}
            if ligar:
                self._ligar_regra(caso, prompt.strip(), estado)
            else:
                for b in self._blocos_da_funcao("regra_de_quebra", caso):
                    self.apagar_bloco(b["bloco_id"], estado)
            self._guardar_pra_desfazer(estado, {"tipo": "regra", "caso": caso, "ligou": ligar, "palavras_dela": prompt.strip()})
            return {"texto": (F_("regra_ligada", f"Combinado ❤️ Daqui pra frente, quando eu ler os seus textos: {desc}.", regra=desc) if ligar
                              else F_("regra_desligada", f"Combinado ❤️ Não vale mais: {desc}.", regra=desc)),
                    "meta": f"regra de quebra “{caso}” " + ("ligada (bloco regra_de_quebra)" if ligar else "desligada"), "interno": None}
        return None

    def _ligar_regra(self, caso: str, palavras_dela: str, estado: dict) -> None:
        """A regra dela vira um BLOCO (regra_de_quebra/<caso>): as palavras dela no pensamento -- ela vê na aba ⚙️."""
        semente = {"nome": "regra_de_quebra", "caso": caso, "entrada": CHAVES_DAS_FALAS[("regra_de_quebra", caso)][0],
                   "contexto_entrada": "Uma regra dela de como eu quebro os textos que ela me manda.",
                   "pensamento_entrada": palavras_dela or self._DESCRICAO_DA_REGRA[caso],
                   "saida": self._DESCRICAO_DA_REGRA[caso], "contexto_saida": "A regra que eu sigo ao ler os textos dela.",
                   "pensamento_saida": "Ela me ensinou a quebrar assim.", "origem": "correcao_da_criadora_na_conversa",
                   "quando": time.strftime("%Y-%m-%d"), "aguarda": False}
        self.semear_blocos_de_funcao([semente], estado)

    def _guardar_partes(self, obj: dict, estado: dict) -> List[int]:
        """GUARDAR: cada parte vira um bloco no universo 0 (um por fala), com o contexto e o pensamento que ela aprovou."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        universo = memoria_disco["IM"][self.universo_id]
        self._backup_memoria_uma_vez(estado)
        ids = self._montar_blocos_das_partes(universo, obj)
        renumerar_universo(universo)
        self._salvar_memoria_disco(memoria_disco)
        return ids

    def _montar_blocos_das_partes(self, universo: dict, obj: dict, origem: str | None = None,
                                  meta_extra: dict | None = None) -> List[int]:
        """Monta os blocos (um por fala, ENCADEADOS, título no pensamento, ligação entre partes) DENTRO do universo, sem
        salvar -- quem chama renumera e salva uma vez só (assim vários trechos de um livro viram uma escrita só)."""
        neutro, ids = "0.0", []

        def como_texto(p: dict) -> str:
            texto = f"— {p['texto']} —" if p["tipo"] == "fala" else (f"“{p['texto']}”" if p["tipo"] == "pensamento" else p["texto"])
            if p.get("atribuicao"):  # "pensou", "disse ela": fica junto, como no texto dela
                texto = f"{texto} {p['atribuicao']}" if p["tipo"] == "fala" else f"{texto}, {p['atribuicao']}"
            return texto

        partes = obj["pendentes"]
        titulo = (obj.get("conto") or {}).get("titulo", "")

        def pensamento_de(p: dict) -> str:
            """Thaís, 2026-11-24: "o título fica armazenado em pensamento, onde ele não apenas carrega o nome como também o seu
            significado" -- o pensamento de cada fala do conto começa pelo título, seguido do significado (o que ele pensou da
            cena, ou o que ela corrigiu)."""
            base = str(p.get("pensamento") or "").strip()
            if not titulo:
                return base or neutro
            if _normalizar(base).startswith(_normalizar(f"“{titulo}”")) or _normalizar(base).startswith(_normalizar(titulo)):
                return base
            return f"“{titulo}” — {base}" if base else f"“{titulo}”"

        for i, p in enumerate(partes):
            novo_id = max([b["bloco_id"] for b in universo["blocos"]] + [0]) + 1
            # ENCADEADO (Thaís, 2026-11-24, escolheu a opção 1): a SAÍDA de cada fala é a fala SEGUINTE do texto -- a fala 1
            # abre a fala 2, a 2 abre a 3… (X sempre abre Y). A última fica esperando a continuação.
            prox = partes[i + 1] if i + 1 < len(partes) else None
            saida = ({"textos": [como_texto(prox)], "reacao": prox.get("reacao") or neutro, "contexto": prox.get("contexto") or neutro,
                      "pensamento_interno": pensamento_de(prox)} if prox is not None else
                     {"textos": [neutro], "reacao": neutro, "contexto": neutro})
            universo["blocos"].append({
                "bloco_id": novo_id,
                "entrada": {"texto": como_texto(p), "Multivars_Texto_Entrada": [], "reacao": p.get("reacao") or neutro, "Multivars_Reacao_Entrada": [],
                            "contexto": p.get("contexto") or neutro, "pensamento_interno": pensamento_de(p), "tokens": {}, "fim": ""},
                "saidas": [{**saida, "Multivars_Texto_Saida": [], "Multivars_Reacao_Saida": [], "tokens": {}, "fim": ""}],
                "meta": {"origem": origem or ORIGEM_DO_OBJETIVO.get(obj["nome"], "historia_com_adam"), "objetivo_bloco": obj.get("bloco_id"),
                         "tipo_parte": p["tipo"], "contexto_de": p.get("de_onde") or "",
                         **({"falante": p["falante"], "falante_de": p.get("falante_de", "")} if p.get("falante") else {}),
                         **({"reacao_de": p["reacao_de"]} if p.get("reacao_de") else {}),
                         **({"conto": obj["conto"]["titulo"], "parte_do_conto": obj["conto"]["parte"]} if obj.get("conto") else {}),
                         **(meta_extra or {})},
            })
            ids.append(novo_id)
        conto = obj.get("conto")
        obj.pop("ligou_com", None)
        if conto and ids and partes:
            # a última fala desta parte fica marcada; a última da parte ANTERIOR (mesmo título) passa a abrir a primeira desta
            novos = [b for b in universo["blocos"] if b["bloco_id"] in ids]
            novos[-1]["meta"]["fim_da_parte"] = True
            mesmo = lambda b: _normalizar(str((b.get("meta") or {}).get("conto", ""))) == _normalizar(conto["titulo"])
            esperando = [b for b in universo["blocos"] if b["bloco_id"] not in ids and mesmo(b) and (b.get("meta") or {}).get("fim_da_parte")
                         and _vazio((b["saidas"][0].get("textos") or [""])[0])]
            if obj.get("ligar_ao_ultimo"):  # livro, trecho por trecho: o trecho novo continua o ÚLTIMO trecho guardado do livro
                anterior = max(esperando, key=lambda b: b["bloco_id"], default=None)
            else:  # conto em partes: a parte N continua a parte N-1
                anterior = next((b for b in esperando if b["meta"].get("parte_do_conto") == conto["parte"] - 1), None)
            if anterior is not None:
                p0 = partes[0]
                anterior["saidas"][0].update({"textos": [como_texto(p0)], "reacao": p0.get("reacao") or neutro,
                                              "contexto": p0.get("contexto") or neutro, "pensamento_interno": pensamento_de(p0)})
                anterior["meta"]["fim_da_parte"] = False
                anterior["meta"]["continua_na_parte"] = conto["parte"]
                obj["ligou_com"] = anterior["bloco_id"]
        return ids

    # ---- TODO BLOCO É UMA FUNÇÃO (2026-11-13) --------------------------------------------------
    def funcao_do_bloco(self, b: dict) -> Dict[str, object]:
        """A função de qualquer bloco: a que está escrita nele, ou -- num bloco da conversa que ainda não tem o
        campo -- a lida pela entrada dele (saudação -> cumprimentar...). Nunca fora da lista fechada."""
        f = b.get("funcao") or {}
        if f.get("nome") in FUNCOES_PERMITIDAS:
            return {**f, "lida": False}
        ato = self.ler_intencao(str(b["entrada"].get("texto", "") or ""))["intencao"]
        return {"nome": FUNCAO_POR_ATO.get(ato, "responder"), "caso": ato, "lida": True}

    # ---- HUMOR DO ADAM: a emoção dele, registrada no código (2026-11-13) --------------------------
    def humor(self, estado: dict) -> Dict[str, object]:
        h = estado.get("humor_adam") or {"temperatura": HUMOR_INICIAL, "de_onde": "começo da conversa"}
        zona, _ = classificar_zona_temp(h["temperatura"])
        return {**h, "zona": zona, "equilibrio": EQUILIBRIO_POR_ZONA.get(zona, "neutro"), "sentido": SENTIDO_DA_ZONA.get(zona, "")}

    def _sentir(self, estado: dict, blocos_usados: List[dict]) -> Dict[str, object]:
        """Cada bloco que ele usou puxa o humor pra temperatura da SAÍDA daquele bloco (é ele quem fala). Sem bloco,
        volta devagar pro Morno. Tudo na escala INSEPA -- nada de nota solta."""
        atual = float(self.humor(estado)["temperatura"])
        registro = self.carregar_registro_emocional()
        de_onde = "sem bloco: voltando pro Morno"
        # 2026-11-26: a mesma regra do emoji da temperatura (Thaís, 2026-11-14): um bloco cuja saída ainda tem campo SEM o
        # rótulo dela tem temperatura provisória (soma 0 nesse campo) -- provisória não aparece, e também não puxa o humor
        # dele pro frio (os blocos de função novos, ainda esperando a avaliação dela, o deixavam em 🌫️ sem motivo).
        def provisoria(r: dict) -> bool:
            return any(_normalizar(str(v)) != "confirmado pela criadora" for _, v in r.get("pendentes", []))

        sentidos = [(b, self.avaliar_lado_temp(b, "saida", registro)) for b in blocos_usados]
        sentidos = [(b, r) for b, r in sentidos if not provisoria(r)]
        if sentidos:
            for b, r in sentidos:
                atual += PESO_DO_BLOCO_NO_HUMOR * (float(r["temperatura"]) - atual)
            ult = sentidos[-1][0]
            de_onde = (f"bloco de função {ult['bloco_id']}" if any(ult is x for x in (self.blocos_funcao or []))
                       else f"bloco {ult['bloco_id']}")
        else:
            atual += VOLTA_AO_MORNO * (HUMOR_INICIAL - atual)
        estado["humor_adam"] = {"temperatura": round(atual), "de_onde": de_onde}
        return self.humor(estado)

    # ---- BLOCOS DE FUNÇÃO: a fala e a ação dele passam pelo INSEPA (Thaís, 2026-11-12) ----------
    def _blocos_da_funcao(self, nome: str, caso: str | None = None) -> List[dict]:
        return [b for b in (getattr(self, "blocos_funcao", None) or [])
                if (b.get("funcao") or {}).get("nome") == nome and (caso is None or (b.get("funcao") or {}).get("caso") == caso)]

    def conferir_chaves_das_falas(self) -> Dict[str, list]:
        """Conferência: cada situação da tabela abre a porta do bloco dela? E cada bloco de fala tem a sua chave interna?"""
        abrem, nao_abrem = [], []
        for (nome, caso) in CHAVES_DAS_FALAS:
            ids = [b["bloco_id"] for b in self._abrir_fala(nome, caso)]
            if not ids and nome == "regra_de_quebra":
                continue  # regra desligada = o bloco não existe (de propósito): não é porta faltando
            (abrem if ids else nao_abrem).append((nome, caso, ids))
        com_chave = {b["bloco_id"] for _, _, ids in abrem for b in [{"bloco_id": i} for i in ids]}
        sem_chave = [(b["bloco_id"], b["funcao"]["nome"], b["funcao"].get("caso")) for b in self._blocos_fala
                     if b["bloco_id"] not in com_chave]
        return {"abrem": abrem, "nao_abrem": nao_abrem, "blocos_sem_chave": sem_chave}

    def _abrir_fala(self, nome: str, caso: str | None) -> List[dict]:
        """A CHAVE INTERNA da situação (nome/caso) -> a entrada do bloco de fala (texto + reação) -> o COFRE DAS FALAS abre a
        porta (os marcadores da saída). Devolve os blocos atrás da porta (mais de um = a mesma situação, várias falas)."""
        chave = CHAVES_DAS_FALAS.get((nome, caso))
        cofre = getattr(self, "cofre_falas", None)
        if chave is None or cofre is None:
            return []
        porta = cofre.destrancar(chave_do_texto(chave[0]), chave_da_reacao(chave[1]))
        if porta is None:
            return []
        return [b for b in self._portas_das_falas[porta[2]] if (b.get("funcao") or {}).get("nome") == nome]

    def _fala(self, nome: str, caso: str | None, padrao: str, indice: int | None = None, **slots) -> str:
        """A fala vem do BLOCO DE FUNÇÃO (texto + reação + contexto + pensamento dele, no IM), aberto pela CHAVE INTERNA da
        situação no cofre das falas (Thaís, 2026-11-26: "os dados INSEPA não são roteiro são arquitetura"). O roteiro
        antigo (`padrao`) só fica como rede de segurança quando nenhuma porta abre -- e o meta avisa ("fala sem chave")."""
        if nome not in FUNCOES_PERMITIDAS:
            return padrao
        # 2026-12-15: a resposta dela abriu o BLOCO DE RESPOSTA da pergunta dele -- é a saída DELE que fala aqui (com o
        # contexto, o pensamento e a reação daquela resposta), não a fala geral da situação
        abertos = self.__dict__.get("_gatilhos_abertos") or set()
        blocos = [b for b in (getattr(self, "_blocos_gatilho", None) or []) if b["bloco_id"] in abertos
                  and (b.get("funcao") or {}).get("resposta") and (b.get("funcao") or {}).get("nome") == nome
                  and (b.get("funcao") or {}).get("fala") == caso] or self._abrir_fala(nome, caso)
        if not blocos:  # bloco de GATILHO ("Acertou sim. :3"): fala quando a chave DELA abriu a porta dele nesta mensagem
            abertos = self.__dict__.get("_gatilhos_abertos") or set()
            blocos = [b for b in (getattr(self, "_blocos_gatilho", None) or []) if b["bloco_id"] in abertos
                      and ((b.get("funcao") or {}).get("nome"), (b.get("funcao") or {}).get("caso")) == (nome, caso)]
        if not blocos:
            self.__dict__.setdefault("_falas_sem_chave", []).append(f"{nome}/{caso}")
            return padrao
        # 2026-11-26 (Thaís: "Os marcadores não são idênticos justamente para evitar que haja risco de segurança ou de
        # organização"): uma chave abre UMA porta. Várias falas pra mesma situação moram no MESMO bloco -- a saída e as
        # multivars da saída (sem marcadores próprios, herdando o contexto e o pensamento do bloco), nessa ordem.
        opcoes = [(x, str(t_)) for x in blocos
                  for t_ in [(x["saidas"][0].get("textos") or [""])[0]] + list(x["saidas"][0].get("Multivars_Texto_Saida") or [])
                  if not _vazio(t_)]
        if not opcoes:
            return padrao
        if indice is None and len({id(x) for x, _ in opcoes}) > 1 and getattr(self, "_estado_atual", None) is not None:
            # falas de blocos diferentes: o HUMOR dele escolhe -- a que tem a temperatura mais perto de como ele está
            h = float(self.humor(self._estado_atual)["temperatura"])
            registro = self.carregar_registro_emocional()
            dist = [abs(float(self.avaliar_lado_temp(x, "saida", registro)["temperatura"]) - h) for x, _ in opcoes]
            if max(dist) - min(dist) >= 5:  # só quando elas são de fato diferentes; senão ele varia entre elas
                indice = dist.index(min(dist))
        if indice is None:  # várias falas pra mesma situação: ele varia entre elas
            giro = self.__dict__.setdefault("_giro_funcao", {})
            indice = giro.get((nome, caso), 0)
            giro[(nome, caso)] = indice + 1
        b, texto = opcoes[indice % len(opcoes)]
        s = b["saidas"][0]
        t = self.persona.tratamento
        # [porquê dela] casa com porque_dela: o nome do lugar é comparado sem acento e sem maiúscula
        valores = {"tratamento": t, **{_normalizar(k.replace("_", " ")): str(v) for k, v in slots.items()}}
        lugares = re.findall(r"\[([^\]]+)\]", texto)
        if _vazio(texto) or any(_normalizar(l) not in valores for l in lugares):
            return padrao  # uma parte ficaria sem valor: nunca fala um buraco
        for l in lugares:
            v = valores[_normalizar(l)]
            texto = texto.replace(f"[{l}]", (v[:1].upper() + v[1:]) if l[:1].isupper() else v, 1)
        texto = re.sub(r"([.!?…])”([.?])", r"\1”", texto)  # “Como você aprende?”. -> “Como você aprende?”
        texto = re.sub(r"[ \t]{2,}", " ", texto).strip()  # um lugar vazio ([reação] sem reação) não deixa espaço dobrado
        rs = str(s.get("reacao", "") or "").strip()
        if not _vazio(rs) and rs not in texto:
            texto = self.com_reacao(texto, rs)
        self.__dict__.setdefault("_funcoes_usadas", []).append(b["bloco_id"])
        self.__dict__.setdefault("_falas_ditas", []).append((b["bloco_id"], texto))
        self._seguir_licoes(nome, caso)
        return texto

    def _seguir_licoes(self, nome: str, caso: str | None = None) -> None:
        """As LIÇÕES dela que guiam esta função entram junto: aparecem no meta e pesam no humor dele."""
        alvos = {nome, f"{nome}/{caso}"} if caso else {nome}
        for lic in self._blocos_da_funcao("licao"):
            if (lic.get("funcao") or {}).get("caso") in alvos:
                self.__dict__.setdefault("_licoes_seguidas", []).append(lic["bloco_id"])
                self.__dict__.setdefault("_funcoes_usadas", []).append(lic["bloco_id"])

    def _gatilho(self, nome: str, prompt: str | None = None) -> bool:
        """A fala dela é a CHAVE do bloco de função `nome`?"""
        return self._funcao_pedida(prompt if prompt is not None else getattr(self, "_prompt_atual", ""), {nome}) is not None

    def _funcao_pedida(self, prompt: str, nomes: set | None = None, filtro=None) -> dict | None:
        """Ela pediu uma AÇÃO? Só pela CHAVE do bloco de função (Thaís, 2026-11-14: "função, principalmente função, deve ser
        ativa apenas por chave e cadeado"; 2026-11-26: "Sim quero sim"): texto + reação EXATOS -- a frase dela, as
        multivars (inclusive a versão sem pontuação, a regra de ouro), as vars -- com a emoção em qualquer posição. Antes,
        o cosseno + Báskara também abria ("Oi Adam" abria o chamado por parecer com "Oi Adam?"); semelhança não abre mais.
        `nomes` é o CONTEXTO da conversa (o que ele acabou de perguntar / o momento em que ela está): quando a mesma chave
        está em mais de um bloco ("Exatamente :3" é do "Acertou sim." E do "salva isso"), o contexto decide a porta (Thaís,
        2026-11-26: "o contexto, a emoção, e todos os campos devem ser considerados justamente para saber que bloco abrir").
        Sem contexto que decida, nada abre -- nunca um bloco sem rumo."""
        candidatos = self._gatilhos_pela_chave(prompt)
        if filtro is not None:  # só os blocos que servem pra esta leitura (ex.: sim/não), antes do desempate
            candidatos = [b for b in candidatos if filtro(b)]
        if candidatos:
            b = candidatos[0] if len(candidatos) == 1 else self._desempatar_pelos_campos(candidatos)
            if b is None:
                return None  # texto + reação idênticos e nem o contexto nem o pensamento decidem: nada abre (sem rumo)
            if nomes and (b.get("funcao") or {}).get("nome") not in nomes:
                return None  # a chave é de outra função
            abertos = self.__dict__.setdefault("_gatilhos_abertos", set())
            if b["bloco_id"] not in abertos:  # a chave DELA abriu: esse bloco pode falar, e a sinapse se fortalece (uma vez)
                abertos.add(b["bloco_id"])
                self.reforcar_encadeamento(((getattr(self, "_estado_atual", None) or {}).get("ultima_fala_adam") or {}).get("bloco_id"),
                                           b["bloco_id"], self.PASSO_ENCADEAMENTO, f"a chave dela abriu o bloco de função {b['bloco_id']}")
            return b
        return None

    def _gatilhos_pela_chave(self, prompt: str) -> List[dict]:
        """Os blocos de gatilho cuja CHAVE (texto + reação, a emoção em qualquer posição) é a fala dela -- só consulta: não
        abre, não fala, não reforça nada."""
        gatilhos = getattr(self, "_blocos_gatilho", None) or []
        if not gatilhos or not _normalizar(prompt or ""):
            return []
        texto, reacao = self.separar_reacao(prompt or "")
        tentativas = [(texto, reacao)]
        limpo, sinais = separar_sinais_de_emocao(prompt or "")
        if _normalizar(limpo):
            tentativas.append((limpo, " ".join(sinais)))  # a emoção em qualquer posição (todos os sinais = A emoção)
        # 2026-12-15 (Thaís: "Uma vez que o contexto for ativo no bloco de função ele precisa manter a função ativa até
        # terminar"; "o Não do bloco 1 não é o mesmo Não do bloco 23"): um BLOCO DE RESPOSTA (a resposta positiva ou negativa
        # de uma pergunta dele) só está acordado quando a entrada dele ENCADEIA com a saída da última fala dele (a pergunta
        # ativa) -- fora da pergunta dele, aquele "Não" não existe.
        anterior = self._ultima_fala_bloco()
        acordado = lambda b: not (b.get("funcao") or {}).get("resposta") or self._responde_a(b, anterior)
        for t, r in tentativas:
            ch = chave_do_texto(t)
            candidatos = [gatilhos[p[2]] for p in self.cofre_funcoes.portas(ch, chave_da_reacao(r))] if ch else []
            candidatos = [b for b in candidatos if (b.get("funcao") or {}).get("nome") in FUNCOES_PERMITIDAS and acordado(b)]
            if candidatos:
                return candidatos
        return []

    def _desempatar_pelos_campos(self, candidatos: List[dict]) -> dict | None:
        """Thaís, 2026-11-26: "O texto + a reação que vou enviar e o contexto, pensamento interno se tornam meios caso o
        texto e a reação que envio sejam idênticos." -- X é encadeado com Y: o bloco que abre é o que CONTINUA a última fala
        dele -- o contexto (peso 10) e o pensamento (peso 30) da ENTRADA do candidato, conferidos com o contexto e o
        pensamento da SAÍDA da última fala dele, palavra por palavra (forma ALNULU). Empate ou nada em comum: None."""
        # 2026-11-26 (Thaís: "para quê criei os marcadores únicos com uma ordem linear que tá sempre pronta para ser usada se
        # você ignora eles? Se olhasse neles a resposta já estava lá"): o encadeamento X -> Y JÁ ESTÁ nos marcadores. Abre o
        # candidato cuja ENTRADA vem logo DEPOIS, na sequência linear dos marcadores, da SAÍDA da última fala dele (a
        # sequência é circular: depois do último marcador, volta pro 0.1). Sem a última fala, nada abre (sem rumo).
        # 2026-11-26 (Thaís: "Sempre que a chave for repetida, use o contexto e o pensamento interno para decidir dificilmente
        # vão colidir"): X de entrada = Y de saída, CAMPO COM CAMPO. O contexto da ENTRADA do candidato é conferido com o
        # contexto da SAÍDA da última fala dele (peso 10) e o pensamento com o pensamento (peso 30) -- pelo ENCADEAMENTO: a
        # sequência mais longa de palavras seguidas (marcadores seguidos) que os dois campos têm em comum. Empate -> a sinapse de
        # encadeamento; empate de novo (ou sem a última fala) -> nada abre (nunca um bloco sem rumo).
        ultima = (getattr(self, "_estado_atual", None) or {}).get("ultima_fala_adam") or {}
        anterior = self._ultima_fala_bloco()  # 2026-12-15: pela coordenada onde a saída dele terminou
        if anterior is None:
            return None
        notas = [self._nota_de_encadeamento(b, anterior) for b in candidatos]
        if max(notas) > 0 and notas.count(max(notas)) == 1:
            return candidatos[notas.index(max(notas))]
        pesos = [self.peso_encadeamento(ultima.get("bloco_id"), "saida", b["bloco_id"], "entrada") for b in candidatos]
        if max(pesos) > 0 and pesos.count(max(pesos)) == 1:
            return candidatos[pesos.index(max(pesos))]
        return None

    def _responde_a(self, resposta: dict, pergunta: dict | None) -> bool:
        """O bloco de resposta CONTINUA aquela pergunta? -- a entrada dele encadeia com o contexto INTEIRO da saída da
        pergunta (todas as palavras, marcador após marcador), não só com um pedaço ("as variações" sozinho não basta)."""
        if pergunta is None:
            return False
        campo = lambda x, lado: [(p, m) for c, p, m in self.lado_marcado(x, lado) if c == "contexto"]
        ctx_q = campo(pergunta, "saida")
        return len(ctx_q) >= 2 and self._corrente_comum(campo(resposta, "entrada"), ctx_q) == len(ctx_q)

    def _nota_de_encadeamento(self, b: dict, anterior: dict) -> int:
        """X de entrada = Y de saída, campo com campo: o contexto da ENTRADA de `b` com o contexto da SAÍDA da fala anterior
        (peso 10) e o pensamento com o pensamento (peso 30), pela corrente de palavras seguidas (marcadores seguidos)."""
        campo = lambda x, lado, nome: [(p, m) for c, p, m in self.lado_marcado(x, lado) if c == nome]
        return (10 * self._corrente_comum(campo(b, "entrada", "contexto"), campo(anterior, "saida", "contexto"))
                + 30 * self._corrente_comum(campo(b, "entrada", "pensamento"), campo(anterior, "saida", "pensamento")))

    def _corrente_comum(self, a: List[Tuple[str, str]], b: List[Tuple[str, str]]) -> int:
        """A corrente mais longa de palavras SEGUIDAS (marcadores seguidos) que os dois campos têm em comum, pela forma ALNULU
        (a pontuação exata). Só conta corrente de 2+ palavras com pelo menos uma palavra de conteúdo -- “a”, “que”, “se”
        sozinhas não encadeiam nada."""
        forma = lambda w: alnulu_string(w) if _e_palavra(w) else w
        fa, fb = [forma(p) for p, _ in a], [forma(p) for p, _ in b]
        melhor = 0
        for i in range(len(fa)):
            for j in range(len(fb)):
                n = 0
                while i + n < len(fa) and j + n < len(fb) and fa[i + n] == fb[j + n]:
                    n += 1
                pedaco = [p for p, _ in a[i:i + n]]
                if (n > melhor and sum(_e_palavra(p) for p in pedaco) >= 2
                        and any(_e_palavra(p) and len(p) > 2 and not self._palavra_de_gramatica(p) for p in pedaco)):
                    melhor = n
        return melhor

    def _migrar_funcoes_para_o_0(self, memoria_disco: dict) -> List[Tuple[int, int]]:
        """Uma vez só: os blocos do antigo universo "funcoes" passam pro universo 0, DEPOIS dos blocos dela, com bloco_id
        novo (o antigo fica anotado no meta) e marcadores na sequência do 0. O universo "funcoes" deixa de existir.
        Os blocos dela, os ids deles e os marcadores deles não mudam (eles vêm antes na ordem)."""
        velho = memoria_disco["IM"].pop(UNIVERSO_FUNCOES, None)
        if not velho:
            return []
        u = memoria_disco["IM"][self.universo_id]
        trocas = []
        for b in sorted(velho.get("blocos", []), key=lambda x: x["bloco_id"]):
            novo_id = max([x["bloco_id"] for x in u["blocos"]] + [0]) + 1
            trocas.append((b["bloco_id"], novo_id))
            u["blocos"].append({**b, "bloco_id": novo_id, "meta": {**(b.get("meta") or {}), "id_antigo": f"F{b['bloco_id']}"}})
        renumerar_universo(u)
        for antigo, _ in trocas:  # o banco esquece o universo antigo (senão ele volta na próxima carga)
            self.mongo.apagar_bloco(UNIVERSO_FUNCOES, antigo)
        self.mongo.apagar_universo(UNIVERSO_FUNCOES)
        return trocas

    def migrar_funcoes_para_o_0(self, estado: dict) -> List[Tuple[int, int]]:
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        self._backup_memoria_uma_vez(estado)
        trocas = self._migrar_funcoes_para_o_0(memoria_disco)
        if trocas:
            self._salvar_memoria_disco(memoria_disco)
        return trocas

    def semear_blocos_de_funcao(self, sementes: List[dict], estado: dict) -> int:
        """Grava blocos de função NO UNIVERSO 0 (com backup), continuando a sequência dos marcadores. Nunca repete um que já existe."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        self._backup_memoria_uma_vez(estado)
        self._migrar_funcoes_para_o_0(memoria_disco)
        u = memoria_disco["IM"][self.universo_id]
        existentes = {((b.get("funcao") or {}).get("nome"), (b.get("funcao") or {}).get("caso"), (b["saidas"][0].get("textos") or [""])[0])
                      for b in u["blocos"] if b.get("funcao")}
        neutro, novos = "0.0", 0
        for s in sementes:
            if s["nome"] not in FUNCOES_PERMITIDAS or (s["nome"], s.get("caso"), s["saida"]) in existentes:
                continue
            u["blocos"].append({
                "bloco_id": max([b["bloco_id"] for b in u["blocos"]] + [0]) + 1,
                "funcao": {"nome": s["nome"], "caso": s.get("caso"), "gatilho": bool(s.get("gatilho")),
                           "compartilha_ida": bool(s.get("compartilha_ida"))},
                "entrada": {"texto": s["entrada"], "Multivars_Texto_Entrada": list(s.get("multivars", [])),
                            **({"Vars_Texto_Entrada": {s["entrada"]: list(s["vars"])}} if s.get("vars") else {}),
                            "reacao": s.get("reacao_entrada") or neutro, "Multivars_Reacao_Entrada": list(s.get("multivars_reacao", [])),
                            "contexto": s.get("contexto_entrada") or neutro, "pensamento_interno": s.get("pensamento_entrada") or neutro,
                            "tokens": {}, "fim": ""},
                "saidas": [{"textos": [s["saida"]], "Multivars_Texto_Saida": [], "reacao": s.get("reacao_saida") or neutro,
                            "Multivars_Reacao_Saida": [], "contexto": s.get("contexto_saida") or neutro,
                            "pensamento_interno": s.get("pensamento_saida") or neutro, "tokens": {}, "fim": ""}],
                "meta": {"origem": s.get("origem", "roteiro_do_claude"), "aguarda_avaliacao_dela": s.get("aguarda", True),
                         **({"quando": s["quando"]} if s.get("quando") else {})},
            })
            novos += 1
        if novos:
            renumerar_universo(u)
            self._salvar_memoria_disco(memoria_disco)
        return novos

    def semear_blocos_de_conversa(self, sementes: List[dict], estado: dict) -> List[int]:
        """Blocos COMPLETOS da conversa (texto, reação, contexto, pensamento dos dois lados + função), no universo dela,
        com backup. Marcados com a origem (quem escreveu) pra ela poder achar, corrigir ou apagar. Nunca repete uma
        entrada que já existe (nem como variação). Devolve os bloco_id novos."""
        self._puxar_mongo_pro_arquivo_local()
        memoria_disco = json.loads(self.persona.arquivo_memoria.read_text(encoding="utf-8"))
        self._backup_memoria_uma_vez(estado)
        u = memoria_disco["IM"][self.universo_id]
        ja = {_normalizar(t) for b in u["blocos"] for t in [b["entrada"].get("texto", "")] + list(b["entrada"].get("Multivars_Texto_Entrada", []) or [])}
        neutro, novos = "0.0", []
        for s in sementes:
            if _normalizar(s["entrada"]) in ja or s.get("funcao", "responder") not in FUNCOES_PERMITIDAS:
                continue
            novo_id = max([b["bloco_id"] for b in u["blocos"]] + [0]) + 1
            u["blocos"].append({
                "bloco_id": novo_id,
                "funcao": {"nome": s.get("funcao", "responder"), "caso": s.get("caso", ""), "gatilho": False, "compartilha_ida": True},
                "entrada": {"texto": s["entrada"], "Multivars_Texto_Entrada": list(s.get("multivars", [])),
                            "reacao": s.get("reacao_entrada") or neutro, "Multivars_Reacao_Entrada": list(s.get("multivars_reacao", [])),
                            "Vars_Reacao_Entrada": list(s.get("vars_reacao", [])),
                            "contexto": s.get("contexto_entrada") or neutro, "pensamento_interno": s.get("pensamento_entrada") or neutro,
                            "tokens": {}, "fim": ""},
                "saidas": [{"textos": [s["saida"]], "Multivars_Texto_Saida": list(s.get("multivars_saida", [])),
                            "reacao": s.get("reacao_saida") or neutro,
                            "Multivars_Reacao_Saida": [], "contexto": s.get("contexto_saida") or neutro,
                            "pensamento_interno": s.get("pensamento_saida") or neutro, "tokens": {}, "fim": ""}],
                "meta": {"origem": s.get("origem", "semente_do_claude"), "aguarda_avaliacao_dela": True, **s.get("meta_extra", {})},
            })
            ja.add(_normalizar(s["entrada"]))
            novos.append(novo_id)
        if novos:
            renumerar_universo(u)  # marcadores do universo inteiro, em ordem, sem buraco
            self._salvar_memoria_disco(memoria_disco)
        return novos

    def entrar_no_modo(self, modo: str, estado: dict, pedido: dict | None = None) -> Dict[str, object]:
        """Ela pediu pra só conversar (ou pra ensinar) -- pela conversa ou pelo botão: ele RESPONDE na hora."""
        t = self.persona.tratamento
        if modo == "conversa":
            self._limpar_pendencias(estado)
            estado["modo_conversa"] = True
            return {"texto": self._fala("modo_conversa", "pedido",
                                        f"Combinado, {t} ❤️ Então hoje a gente só conversa -- eu não te peço pra ensinar nada. "
                                        "Quando quiser me ensinar, é só dizer “quero te ensinar”."),
                    "meta": "modo: só conversar" + (f" · reconheci pelo bloco de função {pedido['bloco_id']}" if pedido else ""),
                    "interno": None}
        estado["modo_conversa"] = False
        # 2026-11-14 (Thaís): os palpites não são mais anunciados sozinhos aqui -- só abrem pelo bloco “mostrar_palpites”
        return {"texto": self._fala("modo_ensino", "pedido",
                                    f"Oba ❤️ Pode me ensinar o que quiser, {t} -- quando eu não souber, eu te pergunto."),
                "meta": "modo: conversar e aprender" + (f" · reconheci pelo bloco de função {pedido['bloco_id']}" if pedido else ""),
                "interno": None}

    def mudar_modo_pelo_botao(self, so_conversar: bool, estado: dict) -> Dict[str, object]:
        """O botão “Só conversar” (Thaís, 2026-11-13: "quando eu clicar no botão só conversar, ele pode já acionar a
        mensagem Ok vamos conversar ou fazer uma saudação"): a mesma resposta de quando ela pede na conversa."""
        self._funcoes_usadas, self._licoes_seguidas, self._falas_sem_chave = [], [], []
        r = self.entrar_no_modo("conversa" if so_conversar else "ensino", estado)
        falas_f = [i for i in dict.fromkeys(self._funcoes_usadas) if i not in self._licoes_seguidas]
        r["meta"] = (r["meta"] + " · pelo botão"
                     + (" · fala dos blocos de função " + ", ".join(str(i) for i in falas_f) if falas_f else "")
                     + (" · seguindo a(s) lição(ões) da criadora " + ", ".join(str(i) for i in dict.fromkeys(self._licoes_seguidas))
                        if self._licoes_seguidas else ""))
        r["texto"] = self._variar_tratamento(r["texto"])
        return r

    def _so_inferencia(self) -> bool:
        """No modo conversa ele só INFERE: conversa não treina nada (Thaís, 2026-11-10: "eu treino uma
        I.A quando ofereço minhas opiniões? Não… ali na conversa vamos focar na inferência")."""
        return bool((getattr(self, "_estado_atual", None) or {}).get("modo_conversa"))

    # ---- "só conversar" (Thaís, 2026-11-08: "às vezes não vou querer ensinar, só conversar") ----
    def _pedido_de_modo(self, norm: str) -> str | None:
        if (re.search(r"\b(so|apenas)\s+(quero\s+|queria\s+|vou\s+|vamos\s+)?(conversar|bater\s+papo|papear)\b", norm)
                or re.search(r"\bnao\s+(quero|vou)\s+(te\s+)?ensinar\b", norm) or "sem ensinar" in norm
                or re.search(r"\bhoje\s+(eu\s+)?(so\s+)?(quero\s+)?conversar\b", norm)):
            return "conversa"
        if re.search(r"\b(quero|vou|vamos)\s+(te\s+)?ensinar\b", norm) or "modo ensino" in norm:
            return "ensino"
        return None

    def _tratar_mensagem_nucleo(self, prompt: str, estado: dict) -> Dict[str, object]:
        norm = _normalizar(prompt)
        p = self.persona
        t = p.tratamento
        anterior = estado.pop("ultima_leitura", None)  # vale só pra mensagem logo depois da leitura
        ultima_fala = estado.pop("ultima_fala", None)   # idem: o que ele acabou de dizer (modo conversa)
        self._prompt_atual = prompt
        self._estado_atual = estado

        # Livro de Lux ainda ABERTO -- só frase EXATA fecha (nunca julgamento
        # aqui dentro: interromper um parágrafo de verdade por engano é o
        # bug que a Thaís já caçou uma vez, não repete).
        if estado.get("modo_livro_lux"):
            capitulo = estado["capitulo_livro_lux"]
            if norm in {"fechei o capitulo", "encerrei o capitulo"}:
                proximo = capitulo + 1
                estado["capitulo_livro_lux"] = proximo
                return {"texto": self._fg("livro_de_lux", "capitulo_fechado", f"📖 Capítulo {capitulo} fechado. Já pode mandar o próximo "
                                                                              f"parágrafo -- ele entra direto no capítulo {proximo}.",
                                          capitulo=capitulo, proximo=proximo), "meta": None, "interno": None}
            if norm in {"fechei o livro", "encerrei o livro", "cancelar", "sair"}:
                estado["modo_livro_lux"] = False
                estado["capitulo_livro_lux"] = None
                return {"texto": self._fg("livro_de_lux", "livro_fechado", f"📖 Capítulo {capitulo} fechado, livro fechado por hoje. Quando "
                                                                           "quiser revisar o que ficou pendente, é só dizer \"não tenho o que fazer\".",
                                          capitulo=capitulo), "meta": None, "interno": None}
            self.escrever_paragrafo(prompt, capitulo, estado)
            texto_resposta = self._fg("livro_de_lux", "paragrafo_guardado", "📖 Guardado. Pode mandar o próximo.")
            comentario = self.comentario_semelhanca_livro_lux(prompt)
            if comentario:
                texto_resposta += f"\n\n{comentario}"
            return {"texto": texto_resposta, "meta": None, "interno": None}

        # ela pediu uma AÇÃO? Primeiro pelos blocos de função dela (cosseno + Báskara); a leitura antiga fica de reserva
        pedido = self._funcao_pedida(prompt, {"modo_conversa", "modo_ensino"})
        modo = {"modo_conversa": "conversa", "modo_ensino": "ensino"}.get((pedido or {}).get("funcao", {}).get("nome")) \
            or self._pedido_de_modo(norm)
        if modo in ("conversa", "ensino"):
            return self.entrar_no_modo(modo, estado, pedido)

        # Fora do Livro de Lux: comandos de abrir/cancelar/revisar por
        # julgamento -- cosseno ACHA, o estado da conversa (e a confiança
        # alta) CONFIRMA antes de agir. Age e avisa o que entendeu quando
        # não foi a frase exata; some silenciosamente quando foi.
        nome_cmd, score_cmd, exato_cmd = reconhecer_comando(prompt, {
            "abrir_livro": list(p.gatilhos_abrir_livro),
            "cancelar": self.comandos["cancelar"],
            "revisar": self.comandos["revisar"],
        })
        confianca = exato_cmd or score_cmd >= LIMIAR_COMANDO_ALTA_CONFIANCA
        if nome_cmd and confianca:
            if not exato_cmd:
                self.registrar_variante_comando(nome_cmd, prompt)
            aviso = "" if exato_cmd else self._fg("cancelar", "entendi_pelo_que_disse", "(Entendi pelo que você disse.)") + " "
            if nome_cmd == "abrir_livro":
                self._limpar_pendencias(estado)
                capitulo = estado.get("capitulo_livro_lux") or self._proximo_capitulo_livro_lux()
                estado["modo_livro_lux"] = True
                estado["capitulo_livro_lux"] = capitulo
                return {"texto": aviso + self._fg("livro_de_lux", "capitulo_comecou",
                                                  f"📖 Capítulo {capitulo} do {p.nome_livro} começou. Pode mandar os parágrafos, um "
                                                  "de cada vez -- eu só guardo, sem perguntar nada agora. \"Fechei o capítulo\" fecha "
                                                  "esse capítulo e já deixa pronto pro próximo; \"fechei o livro\" fecha e sai do modo de vez.",
                                                  capitulo=capitulo, livro=p.nome_livro),
                        "meta": None, "interno": None}
            if nome_cmd == "cancelar":
                havia = self._limpar_pendencias(estado)
                if havia:
                    if estado.get("modo_conversa"):  # na conversa: tudo daquela discussão se apaga, e a vida segue
                        return {"texto": self._fala("refletir_junto", "vida_que_segue", f"Tudo bem, {t} ❤️ Vida que segue."), "meta": "conversa resetada · nada foi guardado", "interno": None}
                    return {"texto": aviso + self._fg("cancelar", "volta_depois", f"Tudo bem, {t}. A gente volta nisso quando você quiser."),
                            "meta": None, "interno": None}
                return self.responder(prompt, estado)
            if nome_cmd == "revisar":
                self._limpar_pendencias(estado)
                estado["modo_conversa"] = False  # "vamos revisar" é ela escolhendo ensinar
                r = self.revisar_dados(estado)
                r["texto"] = aviso + r["texto"]
                return r

        # 2026-12-11 (Thaís: "Sim, mas existe uma frase semelhante em sua memória pode analisar?"): a chave do “analisar”
        # abre antes de qualquer pergunta pendente (chave e cadeado) -- a frase analisada é a dela que ficou em aberto
        if self._pedido_de_analise(prompt) is not None:
            return self._pedir_analise(estado, ultima_fala)
        if estado.pop("analisar_pendente", None):  # ele perguntou qual frase analisar: é esta
            texto_a, reacao_a = self.separar_reacao(prompt)
            return self._analisar_semelhante(texto_a, reacao_a, estado)
        semelhante = estado.pop("semelhante_aberto", None)
        if semelhante:  # ele perguntou “A sua quer dizer o mesmo?”
            r = self._tratar_semelhante_aberto(semelhante, prompt, estado)
            if r is not None:
                return r

        # a leitura que ele fez na mensagem anterior: ela está corrigindo? Se não
        # corrigiu, a ligação usada se fortalece um pouquinho (uso = reforço).
        if anterior and not estado.get("_forcar_intencao"):
            correcao = self._ler_correcao_de_leitura(prompt, norm)
            if correcao is not None:
                return self._corrigir_leitura(anterior, correcao[0], correcao[1], estado)
            self._ajustar_intencao(anterior["tracos"], anterior.get("grafia", {}), anterior["intencao"], PASSO_USO)
        escuta = self._escutar_antes_de_guardar(prompt, norm, estado)
        if escuta is not None:
            return escuta
        if estado.get("revisao_em_conversa"):
            r = self._conversar_revisao(prompt, norm, estado)
            if r is not None:
                return r
        pendente = estado.get("ensino_pendente")
        if pendente:
            estado["ensino_pendente"] = None
            # nada vai direto pro IM: espera a revisão dela (aba 📝 Revisão)
            item_id = self.revisao_adicionar("bloco_novo", {"entrada": pendente["entrada"], "reacao": pendente["reacao"], "resposta": prompt})
            item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
            return self._revisao_na_conversa(item, estado, self._fg("pedir_ensino", "obrigado_pensar",
                                                                    f"Obrigado, {t} ❤️ Antes de guardar, deixa eu pensar um pouco sobre isso."))
        completar = estado.get("completar_pendente")
        if completar:
            estado["completar_pendente"] = None
            if completar.get("sugestao_resposta"):  # ele tinha chutado a RESPOSTA (e o contexto dela)
                sug, lido = completar["sugestao_resposta"], self._ler_sim_ou_nao(norm)
                alvo = self.blocos[self.mapa_bloco[completar["bloco_id"]]] if completar["bloco_id"] in self.mapa_bloco else None
                if lido == "sim" and alvo is not None:  # o sim dela ao palpite já é a confirmação
                    dados = {"bloco_id": completar["bloco_id"], "entrada": alvo["entrada"].get("texto", ""),
                             "reacao": alvo["entrada"].get("reacao", ""), "resposta": f"{sug['resposta']} {sug['reacao']}".strip(),
                             **({"contexto_saida": sug["contexto"]} if sug["contexto"] else {}),
                             **({"pensamento_saida": sug["pensamento"]} if sug.get("pensamento") else {})}
                    item_id = self.revisao_adicionar("bloco_novo", dados)
                    resultado = self.revisao_aprovar(item_id, dados, "completar_bloco", estado)
                    return {"texto": self._fg("completar_dados", "acertei_resposta", "Que bom que eu acertei ❤️ Guardado: agora eu sei responder isso."),
                            "meta": f"{resultado} (palpite aprovado por ela)", "interno": None}
                if lido == "nao" and alvo is not None:
                    estado["completar_pendente"] = {"bloco_id": completar["bloco_id"], "campo": "texto da saída"}
                    ent_a = alvo["entrada"].get("texto", "")
                    return {"texto": self._fg("completar_dados", "errei_resposta",
                                              f"Ah, errei então. O que eu respondo quando me disserem “{ent_a}”, {t}?", entrada=ent_a),
                            "meta": "palpite de resposta recusado", "interno": None}
                completar = {"bloco_id": completar["bloco_id"], "campo": "texto da saída"}  # ela escreveu a resposta dela
            if completar.get("sugestao"):  # ele tinha chutado o contexto
                lido = self._ler_sim_ou_nao(norm)
                if lido == "sim":  # o sim dela ao palpite JÁ é a confirmação: completa o bloco
                    item_id = self.revisao_adicionar("completar", {"bloco_id": completar["bloco_id"], "campo": completar["campo"],
                                                                   "valor": completar["sugestao"]})
                    item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
                    r = self._revisao_concluir(item, estado)
                    r["texto"] = (self._fg("completar_dados", "acertei_contexto", "Que bom que eu acertei ❤️") + " "
                                  + r["texto"].replace(f"Guardado, {t} ❤️ ", "Guardado: ", 1))
                    return r
                if lido == "nao":
                    estado["completar_pendente"] = {k: v for k, v in completar.items() if k != "sugestao"}
                    return {"texto": self._fg("completar_dados", "errei_campo", f"Ah, errei então. Qual é o {completar['campo']} dele, {t}?",
                                              campo=completar["campo"]), "meta": "palpite de contexto recusado",
                            "interno": None}
            item_id = self.revisao_adicionar("completar", {"bloco_id": completar["bloco_id"], "campo": completar["campo"], "valor": prompt})
            item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
            return self._revisao_na_conversa(item, estado, self._fg("completar_dados", "obrigado_completar", f"Obrigado, {t} ❤️"),
                                             refletir=completar["campo"] != "texto da saída")
        eoe = estado.pop("emocao_ou_ensino", None)
        if eoe:  # ele perguntou se ela está bem / se era ensino
            r = self._tratar_emocao_ou_ensino(eoe, prompt, norm, estado)
            if r is not None:
                return r
        obj = estado.get("objetivo")
        if obj:  # um BLOCO COM OBJETIVO está ativo ("vamos criar uma história?"): a fala dela é material pro objetivo
            r = self._seguir_objetivo(obj, prompt, norm, estado)
            if r is not None:
                return r
        pendente = any(estado.get(k) for k in self._PENDENCIAS_DE_CONVERSA)
        chave = self._chave_abre_bloco(prompt, norm) if pendente else None
        if chave is not None:
            # CHAVE E CADEADO (Thaís, 2026-11-14: "o 'hash' INSEPA que desbloqueia frases usando os índices como chave e
            # cadeado"): a fala dela É a entrada de um bloco (marcadores da entrada = chave) -> a saída dele (o cadeado)
            # abre. Pergunta pendente nenhuma ("Quer ver os palpites?") rouba essa fala por causa de uma palavra solta.
            adiadas = [k for k in self._PENDENCIAS_DE_CONVERSA if estado.pop(k, None) is not None]
            if "variacao_aberta" in adiadas and estado.pop("variacoes_anotadas", None):
                adiadas.append("variações anotadas (sem o sim dela, não salvei)")
            self._chave_meta = f"chave do bloco {self.blocos[chave]['bloco_id']}" + (
                f" (deixei pra depois: {', '.join(adiadas)})" if adiadas else "")
        conv = estado.pop("ensino_em_conversa", None)
        if conv:  # só conversando, ela usou o jeito de ensinar; ele perguntou se pode aprender
            if self._ler_sim_ou_nao(norm) == "sim" or self._E_ENSINO.search(norm) or re.search(r"\b(pode|aprende|claro)\b", norm):
                estado["modo_conversa"] = False
                return self._ensinar_pelo_jeito_dela(conv, estado, self._fg("ensinar_pelo_quando", "abertura_oba", "Oba ❤️") + " ")
            if self._ler_sim_ou_nao(norm) == "nao":
                return {"texto": self._fg("pedir_ensino", "so_na_conversa", f"Tudo bem, {t}. Fica só na nossa conversa."),
                        "meta": "não era ensino", "interno": None}
        ens = self._ler_jeito_de_ensinar(prompt)
        if ens:  # "Quando X, diga Y": é ela ensinando, pelo jeito dela
            for k in ("ensino_pendente", "palpite_aberto", "semelhanca_pendente", "palpite_pendente", "ensino_expressao", "variacao_aberta"):
                estado.pop(k, None)
            if estado.get("modo_conversa"):  # na conversa nada é aprendido sozinho: ele pergunta
                estado["ensino_em_conversa"] = ens
                return {"texto": self._fala("ensinar_pelo_quando", "em_conversa",
                                            f"Isso parece algo que você quer me ensinar, {t} ❤️ “{ens['quando']}”, eu digo “{ens['resposta']}”. "
                                            "Quer que eu aprenda?", quando=ens["quando"], resposta=ens["resposta"]),
                        "meta": "ensino no jeito dela, no modo conversa: perguntei antes", "interno": None}
            return self._ensinar_pelo_jeito_dela(ens, estado)
        pi = estado.get("palpite_ida")
        if pi:  # ela pediu os palpites (pelo bloco) e ele mostrou um: ela responde -- vale em qualquer modo, porque foi ela que pediu
            r = self._tratar_palpite_ida(pi, prompt, norm, estado)
            if r is not None:
                return r
        var = estado.pop("variacao_aberta", None)
        if var:  # ele perguntou se há outro jeito de dizer / outra palavra
            self._marcador_da_variacao = None
            self._anotando_variacoes = True  # 2026-12-16: dentro da função ele só ANOTA; salva no "Salvo isso?"
            try:
                r = self._tratar_variacao_aberta(var, prompt, norm, estado)
            finally:
                self._anotando_variacoes = False
            nova = estado.get("variacao_aberta")
            if nova and self._marcador_da_variacao and not nova.get("marcador"):
                nova["marcador"] = self._marcador_da_variacao  # a função segue presa à coordenada da chave daquele bloco
            if r is not None:
                return r
        expr = estado.pop("ensino_expressao", None)
        if expr and re.match(r"^\s*(mais ou menos|quase|meio que|nao exatamente|nao e bem|nao foi bem|nao|errado|errou)\b", norm):
            # ela comentou o que ele ENTENDEU ("Mais ou menos isso") -- isso não é a entrada do bloco
            return {"texto": self._fala("ensinar_pelo_quando", "mais_ou_menos",
                                        f"Me ajuda então, {t}: o que ficou diferente do que você quis me ensinar?"),
                    "meta": "ela comentou o meu entendimento -- não usei isso como entrada", "interno": None}
        if expr and (self._ler_sim_ou_nao(norm) == "sim" or (len(norm.split()) <= 3 and self._CONCORDA.search(norm))):
            estado["ensino_expressao"] = expr  # "isso!": ele entendeu certo; continua esperando a entrada
            return {"texto": self._fala("ensinar_pelo_quando", "confirmou", f"Que bom ❤️ E o que vão me dizer, pra eu responder “{expr['resposta']}”?",
                                        resposta=expr["resposta"]), "meta": None, "interno": None}
        if expr:  # ela ensinou o que ele diz; agora disse o que ELA vai dizer (a entrada do bloco)
            texto_sem_reacao, reacao = self.separar_reacao(prompt)
            dados = {"entrada": texto_sem_reacao, "reacao": reacao, "resposta": expr["resposta"],
                     **({"contexto_saida": expr["contexto_saida"]} if expr.get("contexto_saida") else {})}
            item_id = self.revisao_adicionar("bloco_novo", dados)
            item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
            return self._revisao_na_conversa(item, estado, f"Obrigado, {t} ❤️")
        # ele deixou uma curiosidade no ar e ela respondeu contando sobre aquilo: vira o que ele sabe sobre a palavra
        cur = estado.pop("curiosidade_aberta", None)
        if cur and _normalizar(cur) in norm and self.ler_intencao(prompt)["intencao"] == "conteudo":
            item_id = self.revisao_adicionar("bloco_novo", {"entrada": f"O que é {cur}?", "reacao": "", "resposta": prompt.strip()})
            self._marcar_curiosidade(cur, "respondida")
            item = next(i for i in self.revisao_pendentes() if i["id"] == item_id)
            return self._revisao_na_conversa(item, estado, f"Ahh, então é isso ❤️ Obrigado por me contar sobre “{cur}”.")
        if estado.get("modo_conversa"):  # a conversa: discussão em andamento, ou ela pedindo pra guardar a conclusão
            if estado.get("conferencia_entrada"):  # ele perguntou se a frase dela saiu como ela queria
                r = self._tratar_conferencia(estado["conferencia_entrada"], prompt, norm, estado)
                if r is not None:
                    return r
            elif estado.get("discussao"):
                estado.pop("palpite_aberto", None)
                r = self._tratar_discussao(estado["discussao"], prompt, norm, estado)
                if r is not None:
                    return r
            elif estado.get("conclusao") and (self.ler_intencao(prompt)["intencao"] == "guardar" or (
                    (self._funcao_pedida(prompt, {"refletir_junto"}) or {}).get("funcao", {}).get("caso") == "guardado")):
                # "salva isso" e as variações DELA ("Isso pode guardar para mim", "Exatamente"...) -- a chave do bloco de função
                return self._salvar_conclusao(estado)
            elif ((ultima_fala or estado.get("palpite_aberto")) and len(norm.split()) <= 5
                  and self._gatilho("esperar") and not self._DISCORDA.search(norm)):
                if ultima_fala:  # "espera", "deixa eu pensar": ele aguarda -- e o que ele disse continua valendo
                    estado["ultima_fala"] = ultima_fala
                return {"texto": self._fala("presenca", "espera", f"Tô aqui, sem pressa, {t} ❤️"), "meta": "esperando ela pensar", "interno": None}
            elif ultima_fala and not estado.get("palpite_aberto") and self._discorda(norm):
                estado.pop("semelhanca_pendente", None)
                return self._conferir_entrada(ultima_fala, estado, recusada=ultima_fala.get("resposta"))
        sem = estado.pop("semelhanca_pendente", None)
        if sem:
            r = self.tratar_semelhanca(sem, norm, estado)
            if r is not None:
                return r
        pal = estado.pop("palpite_pendente", None)
        if pal:
            r = self.tratar_palpite(pal, norm, estado)
            if r is not None:
                return r
        rascunho = estado.pop("rascunho_pendente", None)
        if rascunho:
            r = self._tratar_rascunho(rascunho, norm, estado)
            if r is not None:
                return r
        aproximacao = estado.pop("aproximacao_pendente", None)
        if aproximacao:
            r = self._tratar_aproximacao(aproximacao, norm, estado)
            if r is not None:
                return r
        aberto = estado.pop("palpite_aberto", None)
        if aberto:
            r = self._tratar_palpite_aberto(aberto, prompt, norm, estado)
            if r is not None:
                return r
        return self.responder(prompt, estado)

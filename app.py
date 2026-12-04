"""Diagnóstico de plantinha: falta de água ou de sol?

Para rodar:
    pip install streamlit tensorflow numpy ddgs
    streamlit run app.py
"""
import itertools

import numpy as np
import streamlit as st
import tensorflow as tf
from ddgs import DDGS

CLASSES = ["Falta de água", "Falta de sol", "Inconclusivo"]
SOLOS = ["Seco", "Úmido", "Encharcado"]
LUZES = ["Pouca (quase sem claridade)", "Média (claridade indireta)", "Muita (sol ou janela clara)"]


def rotular(amarela, murcha, seca, solo, luz):
    """Regra didática usada para gerar os dados de treino (não é dado real)."""
    if not (amarela or murcha or seca):
        return 2
    if solo == 0 and (murcha or seca):
        return 0
    if luz == 0 and amarela and not seca:
        return 1
    if solo == 0 and luz != 0:
        return 0
    if luz == 0 and solo != 0:
        return 1
    return 2


def codificar(amarela, murcha, seca, solo, luz):
    # Solo e luz em one-hot
    return [amarela, murcha, seca] + [int(solo == i) for i in range(3)] + [int(luz == i) for i in range(3)]


@st.cache_resource
def treinar_modelo():
    tf.keras.utils.set_random_seed(42)
    # Todas as combinações possíveis: 2 x 2 x 2 x 3 x 3 = 72
    casos = list(itertools.product([0, 1], [0, 1], [0, 1], range(3), range(3)))
    x = np.array([codificar(*c) for c in casos], dtype="float32")
    y = np.array([rotular(*c) for c in casos])

    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=(9,)),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    modelo.compile(optimizer=tf.keras.optimizers.Adam(0.02),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    modelo.fit(x, y, epochs=200, batch_size=8, verbose=0)
    return modelo


PLANOS = {
    0: [
        "Regue devagar até a água sair pelos furos do vaso.",
        "Esvazie o pratinho depois de 30 minutos.",
        "Toque a terra a cada 2 dias e regue quando os 2 cm de cima estiverem secos.",
    ],
    1: [
        "Leve o vaso para perto de uma janela clara.",
        "Faça a mudança aos poucos, para não queimar as folhas.",
        "Observe as folhas novas nas próximas 2 a 3 semanas.",
    ],
    2: [
        "Não mude tudo de uma vez.",
        "Confira se há furos no vaso, raízes escuras ou insetos nas folhas.",
        "Se a terra estiver encharcada, espere secar antes de regar de novo.",
    ],
}

@st.cache_data(ttl=3600, show_spinner=False)
def buscar_na_web(planta, sintomas, solo, luz):
    consulta = f"como recuperar planta {planta} folhas {sintomas} terra {solo} luz {luz}"
    return DDGS().text(consulta, region="br-pt", max_results=3)


st.set_page_config(page_title="Doutor Plantinha", page_icon="🌱")
st.title("🌱 Doutor Plantinha")
st.write("Conte como a planta está e descubra se o problema é água ou sol.")

with st.form("sintomas"):
    planta = st.text_input("Qual é o tipo de planta?", placeholder="Ex.: samambaia, suculenta, jiboia")
    st.subheader("Sintomas das folhas")
    amarela = st.checkbox("Amarela")
    murcha = st.checkbox("Murcha")
    seca = st.checkbox("Seca")
    st.subheader("Ambiente")
    solo = st.radio("Como está a terra?", SOLOS, horizontal=True)
    luz = st.radio("Quanta luz ela recebe?", LUZES)
    enviar = st.form_submit_button("Diagnosticar")

if enviar:
    # Um novo diagnóstico apaga o anterior e as marcações de "já fiz"
    st.session_state.pop("resultado", None)
    for i in range(3):
        st.session_state.pop(f"passo_{i}", None)

    if not planta.strip():
        st.warning("Informe o tipo de planta. Se não souber, escreva: não sei.")
        st.stop()

    if not (amarela or murcha or seca):
        st.warning("Marque pelo menos um sintoma.")
        st.stop()

    # Guarda o que foi informado, para usar na busca
    marcados = [n for n, v in [("amarelas", amarela), ("murchas", murcha), ("secas", seca)] if v]
    st.session_state["dados"] = (
        planta.strip(), " e ".join(marcados), solo.lower(), luz.split(" (")[0].lower()
    )

    with st.spinner("Analisando as folhas..."):
        modelo = treinar_modelo()
        entrada = codificar(int(amarela), int(murcha), int(seca), SOLOS.index(solo), LUZES.index(luz))
        # Guardado na sessão para não sumir quando um passo for marcado
        st.session_state["resultado"] = modelo.predict(np.array([entrada], dtype="float32"), verbose=0)[0]
        st.write(modelo.predict(np.array([entrada], dtype="float32"), verbose=0)[0])

if "resultado" in st.session_state:
    probs = st.session_state["resultado"]
    classe = int(np.argmax(probs))

    # Bloco colorido do diagnóstico: vermelho = água, amarelo = sol, azul = inconclusivo
    bloco = [st.error, st.warning, st.info][classe]
    icone = ["💧", "☀️", "🔍"][classe]
    bloco(f"**Diagnóstico: {CLASSES[classe]}**", icon=icone)

    # Busca na web somente quando o diagnóstico é inconclusivo
    if classe == 2:
        dados = st.session_state["dados"]
        st.subheader("Alternativas encontradas na web")
        st.write(f"Planta informada: {dados[0]}")
        try:
            with st.spinner("Pesquisando na web..."):
                achados = buscar_na_web(*dados)
        except Exception:
            achados = []
        if not achados:
            st.warning("Não consegui pesquisar agora. Confira a internet e tente de novo.")
        for item in achados:
            st.info(f"**{item['title']}**\n\n{item['body']}", icon="🌐")
            st.link_button("Abrir a fonte", item["href"])
        if achados:
            st.caption("Textos de sites externos, não verificados. Leia a fonte antes de aplicar.")

    st.subheader("Plano de ação")
    st.write("Marque o que você já fez:")
    feitos = 0
    for i, passo in enumerate(PLANOS[classe]):
        feito = st.checkbox(passo, key=f"passo_{i}")
        if feito:
            feitos += 1
            st.success("Já foi feito", icon="✅")
        else:
            st.warning("Ainda não foi feito", icon="⏳")

    total = len(PLANOS[classe])
    resumo = st.success if feitos == total else st.info
    resumo(f"**{feitos} de {total} passos feitos**")

    st.subheader("Pontuação do modelo")
    for nome, p in zip(CLASSES, probs):
        st.progress(float(p), text=f"{nome}: {p:.0%}")

    st.caption("Modelo didático, treinado com regras simuladas. Não substitui a avaliação de quem entende de plantas.")
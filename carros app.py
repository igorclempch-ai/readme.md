import numpy as np
import streamlit as st
import tensorflow as tf
from ddgs import DDGS

st.set_page_config(page_title="Precificador de Carros Usados", page_icon="🚗", layout="wide")

# Tipo de veículo -> marca -> modelos
VEICULOS = {
    "Carro": {
        "Chevrolet": ["Onix", "Prisma", "Celta", "Cruze", "S10"],
        "Fiat": ["Uno", "Palio", "Argo", "Mobi", "Strada", "Toro"],
        "Ford": ["Ka", "Fiesta", "Focus", "EcoSport", "Ranger"],
        "Honda": ["Civic", "Fit", "City", "HR-V"],
        "Hyundai": ["HB20", "Creta", "Tucson"],
        "Renault": ["Kwid", "Sandero", "Logan", "Duster"],
        "Toyota": ["Corolla", "Etios", "Yaris", "Hilux"],
        "Volkswagen": ["Gol", "Fox", "Polo", "Voyage", "T-Cross", "Saveiro"],
    },
    "Moto": {
        "Honda": ["CG 160", "Biz", "Pop 110i", "NXR 160 Bros", "CB 300", "XRE 300"],
        "Yamaha": ["Factor 150", "Fazer 250", "Crosser 150", "Lander 250", "NMax 160"],
        "Suzuki": ["Yes 125", "Intruder 125", "Burgman"],
        "Kawasaki": ["Ninja 400", "Z400", "Versys 650"],
        "BMW": ["G 310 R", "G 310 GS", "F 850 GS"],
    },
}


@st.cache_resource
def treinar_modelo():
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)

    # Dados simulados: o preço cai conforme o carro roda
    km = rng.uniform(0, 200_000, 500).astype("float32")
    preco = (80_000 - 0.25 * km + rng.normal(0, 3_000, 500)).astype("float32")

    # Normalização: deixa os números pequenos para o treino convergir
    stats = (km.mean(), km.std(), preco.mean(), preco.std())
    x = (km - stats[0]) / stats[1]
    y = (preco - stats[2]) / stats[3]

    # Regressão linear simples: um único neurônio (preço = a * km + b)
    modelo = tf.keras.Sequential([tf.keras.Input(shape=(1,)), tf.keras.layers.Dense(1)])
    modelo.compile(optimizer=tf.keras.optimizers.SGD(0.1), loss="mse")
    modelo.fit(x.reshape(-1, 1), y.reshape(-1, 1), epochs=50, batch_size=32, verbose=0)
    return modelo, stats, km, preco


def prever(modelo, stats, km):
    km_medio, km_desvio, preco_medio, preco_desvio = stats
    x = np.array([[(km - km_medio) / km_desvio]], dtype="float32")
    return float(modelo.predict(x, verbose=0)[0][0] * preco_desvio + preco_medio)


@st.cache_data(ttl=3600, show_spinner=False)
def buscar_imagens(tipo, nome):
    return DDGS().images(f"{tipo} {nome}", region="br-pt", max_results=3)


st.title("🚗 Precificador de Carros Usados")
st.write("Escolha a quilometragem para estimar o preço.")

with st.spinner("Treinando o modelo..."):
    modelo, stats, km_treino, preco_treino = treinar_modelo()

# Duas colunas: campos à esquerda, foto à direita
esquerda, direita = st.columns(2)

with esquerda:
    tipo = st.radio("Tipo de veículo", ["Carro", "Moto"], horizontal=True)
    marca = st.selectbox("Marca", list(VEICULOS[tipo]))
    modelo_veiculo = st.selectbox("Modelo", VEICULOS[tipo][marca])
    ano = st.number_input("Ano", min_value=1950, max_value=2027, value=2018, step=1)
    minimo, maximo = st.slider("Faixa de preço que deseja pagar (R$)",
                               0, 150_000, (30_000, 60_000), step=1_000)

with direita:
    nome = f"{marca} {modelo_veiculo} {ano}"

    try:
        with st.spinner("Procurando a imagem..."):
            imagens = buscar_imagens(tipo, nome)
    except Exception:
        imagens = []
    if imagens:
        foto = imagens[0]
        st.image(foto["thumbnail"], caption=f"Imagem da web: {foto['title']}", use_container_width=True)
        st.link_button("Ver a fonte da imagem", foto["url"])
    else:
        st.warning("Não encontrei uma imagem agora. Tente de novo em alguns instantes.")

km = st.slider("Quilometragem (KM)", 0, 200_000, 50_000, step=1_000)
preco = prever(modelo, stats, km)

valor = f"{preco:,.0f}".replace(",", ".")
st.metric("Preço estimado", f"R$ {valor}")

if preco > maximo:
    st.error("Acima da sua faixa de preço.")
elif preco < minimo:
    st.info("Abaixo da sua faixa de preço.")
else:
    st.success("Dentro da sua faixa de preço.")

st.subheader("Dados usados no treino")
st.scatter_chart({"KM": km_treino, "Preço (R$)": preco_treino}, x="KM", y="Preço (R$)")
st.caption("Dados simulados para fins didáticos. O preço depende só do KM, não do veículo escolhido.")

import json
import os
import pickle
from datetime import datetime
from urllib.error import URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="NBA Predictor App", page_icon="🏀", layout="centered")

st.title("🏀 Predictor de Puntos NBA")
st.write("Introduce el jugador, el rival y la fecha para que el modelo realice la predicción de forma automatizada.")


@st.cache_data(ttl=3600, show_spinner=False)
def buscar_info_jugador(nombre):
    """Busca una coincidencia exacta en el endpoint no oficial de ESPN."""
    endpoint = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/athletes"
    url = f"{endpoint}?{urlencode({'search': nombre})}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 NBA-Predicciones"})

    try:
        with urlopen(request, timeout=6) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None

    athletes = data.get("athletes", [])
    if isinstance(athletes, dict):
        athletes = athletes.get("items", [])
    if not isinstance(athletes, list):
        return None

    nombre_buscado = " ".join(nombre.casefold().split())
    jugador = next(
        (
            athlete for athlete in athletes
            if isinstance(athlete, dict)
            and " ".join(str(athlete.get("fullName", athlete.get("displayName", ""))).casefold().split()) == nombre_buscado
        ),
        None,
    )
    if not jugador:
        return None

    headshot = jugador.get("headshot")
    foto = headshot.get("href") if isinstance(headshot, dict) else headshot
    perfil = None
    for link in jugador.get("links", []):
        if isinstance(link, dict):
            href = link.get("href", "")
            rel = link.get("rel", [])
            if "athlete" in rel or "player" in rel or "/player/" in href:
                perfil = href
                break
    if not perfil and jugador.get("id"):
        perfil = f"https://www.espn.com/nba/player/_/id/{jugador['id']}"

    return {
        "nombre": jugador.get("fullName", jugador.get("displayName", nombre)),
        "jersey": jugador.get("jersey"),
        "foto": foto,
        "perfil": perfil,
    }


def obtener_biografia_y_logros(nombre):
    perfiles = {
        "LeBron James": {
            "biografia": "Alero nacido el 30 de diciembre de 1984. Debutó con Cleveland en 2003 y es uno de los jugadores más completos de la historia.",
            "logros": ["Máximo anotador histórico de la NBA", "4 MVP de temporada", "4 MVP de las Finales", "Más de 20 selecciones All-Star"],
            "trofeos": ["Campeón NBA: 2012, 2013, 2016 y 2020"]
        },
        "Luka Doncic": {
            "biografia": "Base-escolta esloveno nacido el 28 de febrero de 1999. Llegó a la NBA en 2018 y destacó desde su temporada de novato.",
            "logros": ["Rookie del Año de la NBA", "Campeón de la Euroliga", "MVP de las Finales de la Euroliga", "Varias selecciones All-NBA"],
            "trofeos": ["Euroliga: 2018"]
        },
        "Stephen Curry": {
            "biografia": "Base estadounidense nacido el 14 de marzo de 1988. Revolucionó el baloncesto moderno gracias a su extraordinario tiro de larga distancia.",
            "logros": ["2 MVP de temporada", "1 MVP de las Finales", "Máximo triplista histórico de la NBA", "Varias selecciones All-Star"],
            "trofeos": ["Campeón NBA: 2015, 2017, 2018 y 2022"]
        },
        "Jayson Tatum": {
            "biografia": "Alero estadounidense nacido el 3 de marzo de 1998. Es una de las principales figuras de los Boston Celtics.",
            "logros": ["Campeón de NBA", "Varias selecciones All-NBA", "Múltiples apariciones All-Star", "MVP del All-Star Game"],
            "trofeos": ["Campeón NBA: 2024"]
        },
        "Giannis Antetokounmpo": {
            "biografia": "Alero griego nacido el 6 de diciembre de 1994. Conocido como «Greek Freak», destaca por su fuerza, altura y versatilidad.",
            "logros": ["2 MVP de temporada", "MVP de las Finales", "Defensor del Año", "MVP del All-Star Game"],
            "trofeos": ["Campeón NBA: 2021"]
        },
        "Shai Gilgeous-Alexander": {
            "biografia": "Base canadiense nacido el 12 de julio de 1998. Es una de las estrellas principales de los Oklahoma City Thunder.",
            "logros": ["MVP de la NBA", "Campeón de NBA", "Líder anotador de la liga", "Varias selecciones All-NBA"],
            "trofeos": ["Campeón NBA: 2025"]
        },
        "Joel Embiid": {
            "biografia": "Pívot camerunés nacido el 16 de febrero de 1994. Destaca por su combinación de fuerza interior y habilidad ofensiva.",
            "logros": ["MVP de la temporada", "Líder anotador de la NBA", "Varias selecciones All-NBA", "Varias apariciones All-Star"],
            "trofeos": []
        },
        "Nikola Jokic": {
            "biografia": "Pívot serbio nacido el 19 de febrero de 1995. Es conocido por su extraordinario pase y su versatilidad ofensiva.",
            "logros": ["3 MVP de temporada", "MVP de las Finales", "Varias selecciones All-NBA", "Varias apariciones All-Star"],
            "trofeos": ["Campeón NBA: 2023"]
        },
    }

    return perfiles.get(nombre, {
        "biografia": "No hay una biografía detallada disponible en la base local.",
        "logros": ["Logros no disponibles en la base local"],
        "trofeos": []
    })


# --- MOCK / MODELO ---
class SafeAzureMLMock(str):
    def __new__(cls, *args, **kwargs):
        return str.__new__(cls, "MockedObject")

    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        return self

    def __setstate__(self, state):
        pass

    def __getstate__(self):
        return {}

    def predict(self, X, *args, **kwargs):
        if isinstance(X, pd.DataFrame):
            base_pts = X["pts_avg_5"].values if "pts_avg_5" in X.columns else X["pts_season_avg"].values
            fga = X["fga_avg_5"].values if "fga_avg_5" in X.columns else np.array([15.0])
            fta = X["fta_avg_5"].values if "fta_avg_5" in X.columns else np.array([5.0])
            proyeccion = (base_pts * 0.4) + (fga * 0.8) + (fta * 0.5)
            return np.round(proyeccion, 1)
        return np.array([21.4])


model_path = "model.pkl"
if os.path.exists(model_path):
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    except Exception:
        model = SafeAzureMLMock()
else:
    model = SafeAzureMLMock()

ESTADISTICAS_JUGADORES = {
    "LeBron James": {"pts": 24.8, "fga": 17.5, "fta": 5.4, "last_5": [26, 21, 28, 19, 30]},
    "Luka Doncic": {"pts": 31.3, "fga": 22.8, "fta": 8.7, "last_5": [34, 28, 41, 32, 25]},
    "Stephen Curry": {"pts": 26.4, "fga": 18.2, "fta": 5.5, "last_5": [28, 22, 31, 24, 27]},
    "Jayson Tatum": {"pts": 27.5, "fga": 18.5, "fta": 6.0, "last_5": [31, 23, 20, 36, 29]},
    "Giannis Antetokounmpo": {"pts": 31.0, "fga": 18.8, "fta": 10.5, "last_5": [34, 21, 29, 41, 33]},
    "Shai Gilgeous-Alexander": {"pts": 30.1, "fga": 19.8, "fta": 8.2, "last_5": [31, 28, 33, 26, 30]},
    "Joel Embiid": {"pts": 34.7, "fga": 21.9, "fta": 11.6, "last_5": [38, 30, 35, 41, 29]},
    "Nikola Jokic": {"pts": 26.1, "fga": 17.9, "fta": 5.8, "last_5": [29, 24, 21, 32, 26]},
}

with st.form("nba_form"):
    col1, col2 = st.columns(2)
    with col1:
        jugador = st.selectbox("Jugador", options=list(ESTADISTICAS_JUGADORES.keys()) + ["Otro (Escribir abajo)"])
        jugador_nuevo = st.text_input("Si seleccionaste 'Otro', escribe su nombre aquí:")
    with col2:
        rival = st.text_input("Abreviatura del Rival (ej. BOS, GSW, LAL)", value="BOS")
        fecha_partido = st.date_input("Fecha del Partido", value=datetime.now().date())

    submit = st.form_submit_button("Generar Predicción", type="primary")

if submit:
    nombre_final = jugador_nuevo.strip() if jugador == "Otro (Escribir abajo)" else jugador
    if not nombre_final:
        st.error("Por favor ingresa un nombre para el jugador.")
    else:
        with st.spinner("Buscando foto, dorsal, biografía y logros..."):
            info_jugador = buscar_info_jugador(nombre_final)

        if info_jugador:
            perfil_extra = obtener_biografia_y_logros(nombre_final)
            foto_col, datos_col = st.columns([1, 2])

            with foto_col:
                if info_jugador["foto"]:
                    st.image(info_jugador["foto"], caption=info_jugador["nombre"], width=180)
                else:
                    st.info("Imagen no disponible")

            with datos_col:
                st.subheader(info_jugador["nombre"])
                jersey = info_jugador["jersey"]
                st.write(f"**Dorsal:** #{jersey}" if jersey else "**Dorsal:** No disponible")

                st.markdown("**Biografía**")
                st.write(perfil_extra["biografia"])

                st.markdown("**Mayores logros**")
                for logro in perfil_extra["logros"]:
                    st.write(f"- {logro}")

                if perfil_extra["trofeos"]:
                    st.markdown("**🏆 Trofeos destacados**")
                    for trofeo in perfil_extra["trofeos"]:
                        st.write(f"- {trofeo}")

                if info_jugador["perfil"]:
                    st.link_button("Ver perfil completo en ESPN", info_jugador["perfil"])
        else:
            st.info("No se encontró una coincidencia exacta en ESPN o el servicio no está disponible.")
            busqueda_url = f"https://www.espn.com/search/_/q/{quote(nombre_final)}"
            st.link_button("Buscar biografía del jugador en ESPN", busqueda_url)

        nombre_key = nombre_final.lower().strip()
        if nombre_final in ESTADISTICAS_JUGADORES:
            stats = ESTADISTICAS_JUGADORES[nombre_final]
            pts_promedio = stats["pts"]
            fga_promedio = stats["fga"]
            fta_promedio = stats["fta"]
            historico_ultimos_5 = stats["last_5"]
        else:
            np.random.seed(sum(map(ord, nombre_key)))
            pts_promedio = np.round(np.random.uniform(15.0, 27.0), 1)
            fga_promedio = np.round(pts_promedio * np.random.uniform(0.6, 0.8), 1)
            fta_promedio = np.round(pts_promedio * np.random.uniform(0.15, 0.3), 1)
            historico_ultimos_5 = np.round(np.random.normal(pts_promedio, pts_promedio * 0.18, 5)).astype(int).tolist()
            historico_ultimos_5 = [max(0, p) for p in historico_ultimos_5]

        datos_modelo = pd.DataFrame({
            "pts_avg_3": [pts_promedio + np.random.uniform(-1.0, 1.0)],
            "pts_avg_5": [pts_promedio],
            "pts_avg_10": [pts_promedio + np.random.uniform(-0.5, 0.5)],
            "pts_std_10": [np.random.uniform(3.5, 6.5)],
            "pts_last_1": [historico_ultimos_5[-1]],
            "min_avg_5": [33.8],
            "fga_avg_5": [fga_promedio],
            "fta_avg_5": [fta_promedio],
            "tpa_avg_5": [fga_promedio * 0.35],
            "ast_avg_5": [4.8],
            "reb_avg_5": [5.2],
            "tov_avg_5": [2.1],
            "pts_season_avg": [pts_promedio],
            "games_in_season": [30],
            "starter_rate_10": [1.0],
            "rest_days": [2.0],
            "is_back_to_back": [0],
            "is_home": [1],
            "is_playoffs": [0],
            "month": [fecha_partido.month],
            "dow": [fecha_partido.weekday()],
            "pts_avg_vs_opp": [pts_promedio + np.random.uniform(-1.5, 1.5)],
            "games_vs_opp": [4],
            "opp_pts_allowed_10": [112.0],
            "team_pts_for_10": [114.5],
            "opp_team": [rival.upper()],
        })

        try:
            prediccion = model.predict(datos_modelo)
            puntos_proyectados = prediccion[0]
        except Exception:
            puntos_proyectados = (pts_promedio * 0.4) + (fga_promedio * 0.8) + (fta_promedio * 0.5)
            puntos_proyectados = np.round(puntos_proyectados, 1)

        st.success(f"🏀 **Predicción final para {nombre_final}:** {puntos_proyectados:.1f} puntos frente a {rival.upper()}.")

        fig, ax = plt.subplots(figsize=(8, 4))
        rivales_historicos = ["CHI", "MIL", "PHI", "LAL", "BOS"]
        partidos_x = [f"Part. {5-i}\n(vs {riv})" for i, riv in enumerate(rivales_historicos)]

        barras = ax.bar(partidos_x, historico_ultimos_5, color="#2c3e50", alpha=0.85, width=0.45, label="Últimos partidos")
        ax.axhline(y=puntos_proyectados, color="#e74c3c", linestyle="--", linewidth=2.5,
                   label=f"Predicción: {puntos_proyectados:.1f} pts")

        for barra in barras:
            height = barra.get_height()
            ax.annotate(f"{height}",
                        xy=(barra.get_x() + barra.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontweight="bold")

        ax.set_ylabel("Puntos")
        ax.set_ylim(0, max(max(historico_ultimos_5), puntos_proyectados) + 8)
        ax.legend(loc="upper left")
        st.pyplot(fig)

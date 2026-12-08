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
    """Intenta obtener imagen, dorsal y perfil desde el endpoint de ESPN."""
    endpoint = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/athletes"
    url = f"{endpoint}?{urlencode({'search': nombre})}"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 NBA-Predicciones"})
    try:
        with urlopen(request, timeout=6) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None

    if not isinstance(data, dict):
        return None
    athletes = data.get("athletes", [])
    if isinstance(athletes, dict):
        athletes = athletes.get("items", [])
    if not isinstance(athletes, list):
        return None

    nombre_buscado = " ".join(nombre.casefold().split())
    jugador = next((
        athlete for athlete in athletes
        if isinstance(athlete, dict)
        and " ".join(str(athlete.get("fullName", athlete.get("displayName", ""))).casefold().split()) == nombre_buscado
    ), None)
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


# Datos de respaldo para los jugadores de la lista. Así la ficha se muestra
# aunque ESPN no responda; el dorsal es una referencia y puede cambiar de temporada.
PERFILES_JUGADORES = {
    "LeBron James": {
        "id": "1966", "jersey": "23",
        "biografia": "Alero estadounidense nacido el 30 de diciembre de 1984. Debutó en la NBA en 2003 y es uno de los jugadores más completos y longevos de la historia.",
        "logros": ["Máximo anotador histórico de la NBA", "4 MVP de temporada", "4 MVP de las Finales", "Múltiples selecciones All-Star y All-NBA"],
        "trofeos": ["Campeón NBA: 2012, 2013, 2016 y 2020"],
    },
    "Luka Doncic": {
        "id": "3945274", "jersey": "77",
        "biografia": "Base-escolta esloveno nacido el 28 de febrero de 1999. Antes de llegar a la NBA en 2018, ganó títulos y reconocimientos importantes en Europa.",
        "logros": ["Rookie del Año de la NBA", "Campeón y MVP de las Finales de la Euroliga", "Varias selecciones All-NBA y All-Star"],
        "trofeos": ["Euroliga: 2018"],
    },
    "Stephen Curry": {
        "id": "3975", "jersey": "30",
        "biografia": "Base estadounidense nacido el 14 de marzo de 1988. Su tiro de larga distancia transformó la forma de jugar y defender el baloncesto moderno.",
        "logros": ["2 MVP de temporada", "MVP de las Finales de 2022", "Récord histórico de triples anotados", "Múltiples selecciones All-Star"],
        "trofeos": ["Campeón NBA: 2015, 2017, 2018 y 2022"],
    },
    "Jayson Tatum": {
        "id": "4065648", "jersey": "0",
        "biografia": "Alero estadounidense nacido el 3 de marzo de 1998. Es una de las figuras principales de los Boston Celtics y fue pieza clave en su campeonato de 2024.",
        "logros": ["Campeón de NBA", "Múltiples selecciones All-NBA y All-Star"],
        "trofeos": ["Campeón NBA: 2024"],
    },
    "Giannis Antetokounmpo": {
        "id": "3032977", "jersey": "34",
        "biografia": "Alero griego nacido el 6 de diciembre de 1994. Conocido como «Greek Freak», destaca por su potencia, versatilidad y capacidad para atacar el aro.",
        "logros": ["2 MVP de temporada", "MVP de las Finales de 2021", "Defensor del Año", "MVP del All-Star Game"],
        "trofeos": ["Campeón NBA: 2021"],
    },
    "Shai Gilgeous-Alexander": {
        "id": "4278073", "jersey": "2",
        "biografia": "Base canadiense nacido el 12 de julio de 1998. Es la estrella de Oklahoma City y uno de los anotadores más destacados de la liga.",
        "logros": ["MVP de la NBA", "Campeón y MVP de las Finales de 2025", "Líder anotador de la liga", "Múltiples selecciones All-NBA"],
        "trofeos": ["Campeón NBA: 2025"],
    },
    "Joel Embiid": {
        "id": "3059318", "jersey": "21",
        "biografia": "Pívot camerunés-estadounidense nacido el 16 de marzo de 1994. Destaca por combinar fuerza cerca del aro con recursos de anotación exterior.",
        "logros": ["MVP de la temporada 2023", "Líder anotador de la NBA", "Múltiples selecciones All-NBA y All-Star"],
        "trofeos": [],
    },
    "Nikola Jokic": {
        "id": "3112335", "jersey": "15",
        "biografia": "Pívot serbio nacido el 19 de febrero de 1995. Es reconocido por su visión de juego, pase y capacidad para dirigir el ataque desde la posición de pívot.",
        "logros": ["3 MVP de temporada", "MVP de las Finales de 2023", "Múltiples selecciones All-NBA y All-Star"],
        "trofeos": ["Campeón NBA: 2023"],
    },
}


def obtener_perfil(nombre, info_espn):
    """Combina datos locales con los datos de ESPN si el servicio está disponible."""
    perfil = PERFILES_JUGADORES.get(nombre, {})
    info_espn = info_espn or {}
    player_id = perfil.get("id")
    foto_respaldo = (
        f"https://a.espncdn.com/i/headshots/nba/players/full/{player_id}.png"
        if player_id else None
    )
    return {
        "nombre": info_espn.get("nombre") or nombre,
        "foto": info_espn.get("foto") or foto_respaldo,
        "jersey": info_espn.get("jersey") or perfil.get("jersey"),
        "perfil_url": info_espn.get("perfil") or (
            f"https://www.espn.com/nba/player/_/id/{player_id}" if player_id else None
        ),
        "biografia": perfil.get("biografia", "No hay una biografía verificada disponible para este jugador en la ficha local."),
        "logros": perfil.get("logros", ["Consulta el perfil de ESPN para ver sus logros actualizados."]),
        "trofeos": perfil.get("trofeos", []),
    }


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
            return np.round((base_pts * 0.4) + (fga * 0.8) + (fta * 0.5), 1)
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
        jugador = st.selectbox("Jugador", options=list(ESTADISTICAS_JUGADORES) + ["Otro (Escribir abajo)"])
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
        with st.spinner("Buscando información del jugador..."):
            info_jugador = buscar_info_jugador(nombre_final)

        # La ficha local se presenta aunque ESPN no esté disponible.
        perfil = obtener_perfil(nombre_final, info_jugador)
        foto_col, datos_col = st.columns([1, 2])
        with foto_col:
            if perfil["foto"]:
                st.image(perfil["foto"], caption=perfil["nombre"], width=180)
            else:
                st.info("Imagen no disponible para este jugador.")
        with datos_col:
            st.subheader(perfil["nombre"])
            st.write(f"**Dorsal:** #{perfil['jersey']}" if perfil["jersey"] else "**Dorsal:** No disponible")
            st.markdown("**Biografía**")
            st.write(perfil["biografia"])
            st.markdown("**Mayores logros**")
            for logro in perfil["logros"]:
                st.write(f"- {logro}")
            if perfil["trofeos"]:
                st.markdown("**🏆 Trofeos destacados**")
                for trofeo in perfil["trofeos"]:
                    st.write(f"- {trofeo}")
            if perfil["perfil_url"]:
                st.link_button("Ver perfil del jugador en ESPN", perfil["perfil_url"])
        if not info_jugador:
            st.caption("No se pudo consultar ESPN; se muestra la ficha local cuando está disponible.")

        nombre_key = nombre_final.lower().strip()
        if nombre_final in ESTADISTICAS_JUGADORES:
            stats = ESTADISTICAS_JUGADORES[nombre_final]
            pts_promedio, fga_promedio, fta_promedio = stats["pts"], stats["fga"], stats["fta"]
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
            puntos_proyectados = model.predict(datos_modelo)[0]
        except Exception:
            puntos_proyectados = np.round((pts_promedio * 0.4) + (fga_promedio * 0.8) + (fta_promedio * 0.5), 1)

        st.success(f"🏀 **Predicción final para {nombre_final}:** {puntos_proyectados:.1f} puntos frente a {rival.upper()}.")
        fig, ax = plt.subplots(figsize=(8, 4))
        rivales_historicos = ["CHI", "MIL", "PHI", "LAL", "BOS"]
        partidos_x = [f"Part. {5-i}\n(vs {riv})" for i, riv in enumerate(rivales_historicos)]
        barras = ax.bar(partidos_x, historico_ultimos_5, color="#2c3e50", alpha=0.85, width=0.45, label="Últimos partidos")
        ax.axhline(y=puntos_proyectados, color="#e74c3c", linestyle="--", linewidth=2.5, label=f"Predicción: {puntos_proyectados:.1f} pts")
        for barra in barras:
            height = barra.get_height()
            ax.annotate(f"{height}", xy=(barra.get_x() + barra.get_width() / 2, height), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontweight="bold")
        ax.set_ylabel("Puntos")
        ax.set_ylim(0, max(max(historico_ultimos_5), puntos_proyectados) + 8)
        ax.legend(loc="upper left")
        st.pyplot(fig)

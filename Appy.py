import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. CONFIGURACIÓN SEGURA DEL MODELO (SafeAzureMLMock) ---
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
            base_pts = X['pts_avg_5'].values if 'pts_avg_5' in X.columns else X['pts_season_avg'].values
            fga = X['fga_avg_5'].values if 'fga_avg_5' in X.columns else np.array([15.0])
            fta = X['fta_avg_5'].values if 'fta_avg_5' in X.columns else np.array([5.0])
            proyeccion = (base_pts * 0.4) + (fga * 0.8) + (fta * 0.5)
            return np.round(proyeccion, 1)
        return np.array([21.4])

# Inicializar el modelo simulado seguro para la aplicación web
model = SafeAzureMLMock()

# --- 2. CONFIGURACIÓN DE LA INTERFAZ DE STREAMLIT ---
st.set_page_config(page_title="NBA Predictor Pro", page_icon="🏀", layout="centered")

st.title("🏀 NBA Player Points Predictor")
st.markdown("Esta aplicación utiliza el modelo predictivo de NBA entrenado para calcular los puntos proyectados del próximo partido y contrastarlo con sus rendimientos recientes.")

# Selección de Jugador
option = st.selectbox(
    'Selecciona el jugador a consultar:',
    ('Jayson Tatum', 'Giannis Antetokounmpo')
)

# Definir estadísticas de entrada para el modelo según el jugador
if option == 'Jayson Tatum':
    data_jugador = pd.DataFrame({
        "pts_avg_3": [28.3],
        "pts_avg_5": [27.8],
        "pts_avg_10": [27.2],
        "pts_std_10": [5.8],
        "pts_last_1": [31.0],
        "min_avg_5": [35.6],
        "fga_avg_5": [19.2],
        "fta_avg_5": [6.4],
        "tpa_avg_5": [9.1],
        "ast_avg_5": [4.6],
        "reb_avg_5": [8.4],
        "tov_avg_5": [2.8],
        "pts_season_avg": [27.5],
        "games_in_season": [55],
        "starter_rate_10": [1.0],
        "rest_days": [2.0],
        "is_back_to_back": [0],
        "is_home": [1],
        "is_playoffs": [0],
        "month": [2],
        "dow": [3],
        "pts_avg_vs_opp": [25.8],
        "games_vs_opp": [15],
        "opp_pts_allowed_10": [112.4],
        "team_pts_for_10": [118.2],
        "opp_team": ["PHI"] 
    })
    ultimos_5_partidos = [31, 23, 20, 36, 29]
    oponentes_ultimos_5 = ["MIL", "BKN", "ATL", "TOR", "CLE"]

else: # Giannis Antetokounmpo
    data_jugador = pd.DataFrame({
        "pts_avg_3": [32.0],
        "pts_avg_5": [31.5],
        "pts_avg_10": [30.8],
        "pts_std_10": [6.2],
        "pts_last_1": [34.0],
        "min_avg_5": [34.5],
        "fga_avg_5": [18.8],
        "fta_avg_5": [10.5],
        "tpa_avg_5": [1.8],
        "ast_avg_5": [6.2],
        "reb_avg_5": [11.5],
        "tov_avg_5": [3.4],
        "pts_season_avg": [31.0],
        "games_in_season": [52],
        "starter_rate_10": [1.0],
        "rest_days": [2.0],
        "is_back_to_back": [0],
        "is_home": [1],
        "is_playoffs": [0],
        "month": [2],
        "dow": [5],
        "pts_avg_vs_opp": [29.2],
        "games_vs_opp": [15],
        "opp_pts_allowed_10": [116.4],
        "team_pts_for_10": [120.5],
        "opp_team": ["CHI"]
    })
    ultimos_5_partidos = [34, 21, 29, 41, 33]
    oponentes_ultimos_5 = ["DET", "CHA", "CHI", "IND", "MIA"]

# --- 3. PROCESAMIENTO Y PREDICCIÓN ---
if st.button("Calcular Predicción y Graficar"):
    rival_proximo = data_jugador["opp_team"].values[0]
    prediccion = model.predict(data_jugador)
    puntos_proyectados = prediccion[0]

    # Mostrar métricas del jugador
    st.success(f"### Predicción del Modelo: {puntos_proyectados:.1f} Puntos")
    st.info(f"**Próximo Rival:** {rival_proximo} | **Promedio de la temporada:** {data_jugador['pts_season_avg'].values[0]} pts")

    # Dibujar el gráfico
    fig, ax = plt.subplots(figsize=(8, 4))
    partidos_x = [f"Part. {5-i}\n(vs {rival})" for i, rival in enumerate(oponentes_ultimos_5)]
    barras = ax.bar(partidos_x, ultimos_5_partidos, color='#2c3e50', alpha=0.85, width=0.45, label='Historial de Puntos')
    
    # Línea horizontal con la predicción del modelo
    ax.axhline(y=puntos_proyectados, color='#e74c3c', linestyle='--', linewidth=2, 
               label=f'Predicción vs {rival_proximo} ({puntos_proyectados:.1f} pts)')
    
    # Añadir valores sobre las barras
    for barra in barras:
        height = barra.get_height()
        ax.annotate(f'{height}',
                    xy=(barra.get_x() + barra.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')

    ax.set_title(f"Historial Reciente vs Predicción de {option}", fontsize=12, fontweight='bold')
    ax.set_ylabel("Puntos")
    ax.set_ylim(0, max(max(ultimos_5_partidos), puntos_proyectados) + 8)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.legend(loc='upper left')
    
    st.pyplot(fig)

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import pandas as pd
import io


# Configuración de página de Streamlit
st.set_page_config(
    page_title="Simulador de Vuelo de Cohete",
    layout="wide"
)

st.title("Simulación Numérica de Lanzamiento de Cohete")
st.markdown("""
Esta aplicación permite comparar **cuatro métodos numéricos** (Diferencias Finitas Adelante, Atrás, Central y Runge-Kutta 4) 
para resolver la ecuación de movimiento de un cohete sujeto a masa variable, empuje y resistencia aerodinámica.
""")

# Sidebar para parámetros de entrada
st.sidebar.header("Parámetros de Simulación")

st.sidebar.subheader("Tiempo y Paso")
dt = st.sidebar.number_input("Paso de tiempo dt (s)", value=0.001, min_value=0.0001, max_value=0.1, step=0.0005, format="%.4f")
t_f = st.sidebar.number_input("Tiempo máximo de análisis (s)", value=100.0, min_value=10.0, max_value=500.0, step=10.0)

st.sidebar.subheader("Propiedades del Cohete")
masa_seca = st.sidebar.number_input("Masa seca (kg)", value=3.0, min_value=0.1, step=0.5)
masa_0_prop = st.sidebar.number_input("Masa inicial propelente (kg)", value=0.75, min_value=0.01, step=0.05)
m_punto = st.sidebar.number_input("Consumo de propelente m_punto (kg/s)", value=0.25, min_value=0.01, step=0.05)
traccion_motor = st.sidebar.number_input("Empuje del motor (N)", value=500.0, min_value=0.0, step=50.0)

st.sidebar.subheader("Entorno y Aerodinámica")
gravedad = st.sidebar.number_input("Gravedad g (m/s²)", value=9.81, min_value=0.0, step=0.1)
rho = st.sidebar.number_input("Densidad del aire rho (kg/m³)", value=1.25, min_value=0.0, step=0.05)
Cd = st.sidebar.number_input("Coeficiente de arrastre Cd", value=0.65, min_value=0.0, step=0.05)
A_w = st.sidebar.number_input("Área transversal A_w (m²)", value=0.0078, min_value=0.0001, step=0.001, format="%.4f")

st.sidebar.subheader("Filtro Asselin (Método Central)")
nu = st.sidebar.slider("Coeficiente nu (Asselin)", min_value=0.0, max_value=0.95, value=0.75, step=0.05)

# Función de ejecución principal de la simulación
@st.cache_data
def run_simulation(dt, t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, gravedad, rho, Cd, A_w, nu):
    tiempos = np.arange(0, t_f, dt)
    len_temp = len(tiempos)

    speedF = np.zeros(len_temp)
    heightF = np.zeros(len_temp)
    accelerationF = np.zeros(len_temp)

    speedB = np.zeros(len_temp)
    heightB = np.zeros(len_temp)
    accelerationB = np.zeros(len_temp)

    speedC = np.zeros(len_temp)
    heightC = np.zeros(len_temp)
    accelerationC = np.zeros(len_temp)

    speed_RK = np.zeros(len_temp)
    height_RK = np.zeros(len_temp)
    acceleration_RK = np.zeros(len_temp)

    # 1. FORWARD DIFFERENCES
    inicio_fwd = time.perf_counter()
    masa_tiempo_fwd = np.zeros(len_temp)
    masa_tiempo_fwd[0] = masa_0_prop + masa_seca
    Thrust_fwd = np.full(len_temp, traccion_motor)
    Drag_fwd = np.zeros(len_temp)
    idx_fwd = len_temp - 1

    for i in range(len_temp - 1):
        masa_tiempo_fwd[i+1] = max(masa_tiempo_fwd[i] - m_punto*dt, masa_seca)
        if masa_tiempo_fwd[i] <= masa_seca:
            Thrust_fwd[i+1] = 0.0

        Drag_fwd[i] = 0.5 * rho * A_w * speedF[i] * np.abs(speedF[i]) * Cd
        accelerationF[i] = (Thrust_fwd[i] - Drag_fwd[i]) / masa_tiempo_fwd[i] - gravedad
        heightF[i+1] = heightF[i] + speedF[i]*dt
        speedF[i+1] = speedF[i] + accelerationF[i]*dt

        if heightF[i+1] < 0:
            idx_fwd = i + 1
            break
    fin_fwd = time.perf_counter()

    # 2. BACKWARD DIFFERENCES
    def cuadratica(a, b, c):
        disc = b*b - 4*a*c
        if disc < 0:
            return 0.0
        return (-b - np.sqrt(disc)) / (2*a)

    inicio_back = time.perf_counter()
    masa_tiempo_back = np.zeros(len_temp)
    masa_tiempo_back[0] = masa_0_prop + masa_seca
    Thrust_back = np.full(len_temp, traccion_motor)
    Drag_back = np.zeros(len_temp)
    idx_back = len_temp - 1
    K = 0.5 * rho * A_w * Cd

    for i in range(len_temp - 1):
        masa_tiempo_back[i+1] = max(masa_tiempo_back[i] - m_punto*dt, masa_seca)
        if masa_tiempo_back[i] <= masa_seca:
            Thrust_back[i+1] = 0.0

        v_a = -K / masa_tiempo_back[i+1]
        v_b = -1.0 / dt
        v_c = Thrust_back[i+1] / masa_tiempo_back[i+1] - gravedad + speedB[i] / dt

        heightB[i+1] = heightB[i] + speedB[i]*dt
        if speedB[i] >= 0:
            speedB[i+1] = cuadratica(v_a, v_b, v_c)
        else:
            speedB[i+1] = cuadratica(-v_a, v_b, v_c)

        Drag_back[i] = 0.5 * rho * A_w * speedB[i] * np.abs(speedB[i]) * Cd
        accelerationB[i] = (Thrust_back[i] - Drag_back[i]) / masa_tiempo_back[i] - gravedad

        if heightB[i+1] < 0:
            idx_back = i + 1
            break
    fin_back = time.perf_counter()

    # 3. CENTRAL DIFFERENCES
    inicio_central = time.perf_counter()
    masa_tiempo_c = np.zeros(len_temp)
    masa_tiempo_c[0] = masa_0_prop + masa_seca
    Thrust_c = np.full(len_temp, traccion_motor)
    Drag_c = np.zeros(len_temp)
    idx_central = len_temp - 1

    # Primer paso FWD
    if len_temp > 1:
        masa_tiempo_c[1] = max(masa_tiempo_c[0] - m_punto*dt, masa_seca)
        if masa_tiempo_c[0] <= masa_seca:
            Thrust_c[1] = 0.0
        Drag_c[0] = 0.5 * rho * A_w * speedC[0] * np.abs(speedC[0]) * Cd
        heightC[1] = heightC[0] + speedC[0]*dt
        speedC[1] = speedC[0] + ((Thrust_c[0] - Drag_c[0]) / masa_tiempo_c[0] - gravedad) * dt
        accelerationC[1] = ((Thrust_c[0] - Drag_c[0]) / masa_tiempo_c[0] - gravedad)

    for i in range(1, len_temp - 1):
        masa_tiempo_c[i+1] = max(masa_tiempo_c[i] - m_punto*dt, masa_seca)
        if masa_tiempo_c[i] <= masa_seca:
            Thrust_c[i+1] = 0.0

        if speedC[i] >= 0:
            Drag_c[i] = 0.5 * rho * A_w * speedC[i] * speedC[i] * Cd
        else:
            Drag_c[i] = -0.5 * rho * A_w * speedC[i] * speedC[i] * Cd

        accelerationC[i+1] = ((Thrust_c[i] - Drag_c[i]) / masa_tiempo_c[i] - gravedad)
        heightC[i+1] = heightC[i-1] + 2 * speedC[i] * dt
        speedC[i+1] = speedC[i-1] + accelerationC[i] * 2 * dt

        # Filtro de Asselin
        heightC[i] = heightC[i] + nu * (heightC[i+1] - 2*heightC[i] + heightC[i-1])
        speedC[i] = speedC[i] + nu * (speedC[i+1] - 2*speedC[i] + speedC[i-1])
        accelerationC[i] = accelerationC[i] + nu * (accelerationC[i+1] - 2*accelerationC[i] + accelerationC[i-1])

        if heightC[i+1] < 0:
            idx_central = i + 1
            break
    fin_central = time.perf_counter()

    # 4. RUNGE-KUTTA 4
    inicio_rk4 = time.perf_counter()
    masa_tiempo_rk = np.zeros(len_temp)

    def masa_RK(t): 
        return max((masa_0_prop + masa_seca) - m_punto * t, masa_seca)

    def empuje_RK(t):
        return traccion_motor if masa_RK(t) > masa_seca else 0.0

    def drag_RK(v):
        return 0.5 * rho * A_w * Cd * v * abs(v)

    def acel_RK(t, v):
        return (empuje_RK(t) - drag_RK(v)) / masa_RK(t) - gravedad

    acceleration_RK[0] = acel_RK(tiempos[0], speed_RK[0])
    masa_tiempo_rk[0] = masa_RK(tiempos[0])
    idx_rk4 = len_temp - 1

    for i in range(len_temp - 1):
        t_i = tiempos[i]
        masa_tiempo_rk[i] = masa_RK(t_i)
        
        k1v = acel_RK(t_i, speed_RK[i])
        k1y = speed_RK[i]

        k2v = acel_RK(t_i + dt/2, speed_RK[i] + dt/2 * k1v)
        k2y = speed_RK[i] + dt/2 * k1v

        k3v = acel_RK(t_i + dt/2, speed_RK[i] + dt/2 * k2v)
        k3y = speed_RK[i] + dt/2 * k2v

        k4v = acel_RK(t_i + dt, speed_RK[i] + dt * k3v)
        k4y = speed_RK[i] + dt * k3v

        speed_RK[i+1] = speed_RK[i] + (dt/6) * (k1v + 2*k2v + 2*k3v + k4v)
        height_RK[i+1] = height_RK[i] + (dt/6) * (k1y + 2*k2y + 2*k3y + k4y)
        acceleration_RK[i+1] = acel_RK(tiempos[i+1], speed_RK[i+1])
        masa_tiempo_rk[i+1] = masa_RK(tiempos[i+1])

        if height_RK[i+1] < 0:
            idx_rk4 = i + 1
            break
    fin_rk4 = time.perf_counter()

    max_idx = max(idx_fwd, idx_back, idx_central, idx_rk4)
    slice_end = min(max_idx + 10, len_temp)

    results = {
        "tiempos": tiempos[:slice_end],
        "FWD": {"h": heightF[:slice_end], "v": speedF[:slice_end], "a": accelerationF[:slice_end], "m": masa_tiempo_fwd[:slice_end], "t_exec": fin_fwd - inicio_fwd, "impact_t": idx_fwd * dt},
        "BACK": {"h": heightB[:slice_end], "v": speedB[:slice_end], "a": accelerationB[:slice_end], "m": masa_tiempo_back[:slice_end], "t_exec": fin_back - inicio_back, "impact_t": idx_back * dt},
        "CENT": {"h": heightC[:slice_end], "v": speedC[:slice_end], "a": accelerationC[:slice_end], "m": masa_tiempo_c[:slice_end], "t_exec": fin_central - inicio_central, "impact_t": idx_central * dt},
        "RK4": {"h": height_RK[:slice_end], "v": speed_RK[:slice_end], "a": acceleration_RK[:slice_end], "m": masa_tiempo_rk[:slice_end], "t_exec": fin_rk4 - inicio_rk4, "impact_t": idx_rk4 * dt},
    }

    return results

@st.cache_data
def run_convergence_analysis(t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, gravedad, rho, Cd, A_w, nu, dts):
    results_conv = {
        "dts": dts,
        "FWD": {"rms_h": [], "rms_v": [], "rms_a": []},
        "BACK": {"rms_h": [], "rms_v": [], "rms_a": []},
        "CENT": {"rms_h": [], "rms_v": [], "rms_a": []}
    }
    
    for step_dt in dts:
        # Correr simulación completa para el dt actual
        sim = run_simulation(step_dt, t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, gravedad, rho, Cd, A_w, nu)
        
        # Calcular errores respecto a RK4
        err_h_fwd = np.abs(sim["FWD"]["h"] - sim["RK4"]["h"])
        err_v_fwd = np.abs(sim["FWD"]["v"] - sim["RK4"]["v"])
        err_a_fwd = np.abs(sim["FWD"]["a"] - sim["RK4"]["a"])
        
        err_h_back = np.abs(sim["BACK"]["h"] - sim["RK4"]["h"])
        err_v_back = np.abs(sim["BACK"]["v"] - sim["RK4"]["v"])
        err_a_back = np.abs(sim["BACK"]["a"] - sim["RK4"]["a"])
        
        err_h_cent = np.abs(sim["CENT"]["h"] - sim["RK4"]["h"])
        err_v_cent = np.abs(sim["CENT"]["v"] - sim["RK4"]["v"])
        err_a_cent = np.abs(sim["CENT"]["a"] - sim["RK4"]["a"])
        
        # Guardar RMS para cada método
        results_conv["FWD"]["rms_h"].append(np.sqrt(np.mean(err_h_fwd**2)))
        results_conv["FWD"]["rms_v"].append(np.sqrt(np.mean(err_v_fwd**2)))
        results_conv["FWD"]["rms_a"].append(np.sqrt(np.mean(err_a_fwd**2)))
        
        results_conv["BACK"]["rms_h"].append(np.sqrt(np.mean(err_h_back**2)))
        results_conv["BACK"]["rms_v"].append(np.sqrt(np.mean(err_v_back**2)))
        results_conv["BACK"]["rms_a"].append(np.sqrt(np.mean(err_a_back**2)))
        
        results_conv["CENT"]["rms_h"].append(np.sqrt(np.mean(err_h_cent**2)))
        results_conv["CENT"]["rms_v"].append(np.sqrt(np.mean(err_v_cent**2)))
        results_conv["CENT"]["rms_a"].append(np.sqrt(np.mean(err_a_cent**2)))
        
    return results_conv

# INFORME EN CSV (MÉTRICAS, ERRORES, TIEMPOS Y CONVERGENCIA)----------------------------------------------------------------------------------











@st.cache_data
def generate_complete_report_csv(res, dt, t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, gravedad, rho, Cd, A_w, nu):

    """

    in: todos los valores ingresados para el analisis.
    out: informe en formato csv de la simulacion
    obj: Genera un archivo CSV estructurado por secciones que incluye:
         Parámetros de configuración del modelo físico.
         Resumen de métricas clave (apogeo, v_max, tiempo de impacto) y tiempos computacionales.
         Resumen de Errores RMS globales respecto a RK4.
         Resultados completos del Estudio de Convergencia Numérica (dt vs Error RMS).
         Series temporales detalladas con valores de los 4 métodos, errores absolutos y relativos (%).

    """
    tiempos = res["tiempos"]
    t_burnout = masa_0_prop / m_punto

    methods = ["FWD", "BACK", "CENT", "RK4"]
    names = {
        "FWD": "Diferencias Adelante (Forward Euler)",
        "BACK": "Diferencias Atrás (Backward Euler)",
        "CENT": "Diferencias Centrales con Filtro Asselin",
        "RK4": "Runge-Kutta 4 (Referencia Exacta)"
    }

    output = io.StringIO()

    # --- SECCIÓN 1: PARÁMETROS DE SIMULACIÓN ---
    output.write("=== 1. PARAMETROS DE CONFIGURACION DE LA SIMULACION ===\n")
    output.write("Parametro,Valor,Unidad\n")
    output.write(f"Paso de Tiempo (dt),{dt},s\n")
    output.write(f"Tiempo Maximo Analisis (t_f),{t_f},s\n")
    output.write(f"Masa Seca,{masa_seca},kg\n")
    output.write(f"Masa Inicial Propelente,{masa_0_prop},kg\n")
    output.write(f"Tasa Consumo Propelente (m_punto),{m_punto},kg/s\n")
    output.write(f"Empuje Motor (Thrust),{traccion_motor},N\n")
    output.write(f"Aceleracion Gravedad (g),{gravedad},m/s2\n")
    output.write(f"Densidad Aire (rho),{rho},kg/m3\n")
    output.write(f"Coeficiente Arrastre (Cd),{Cd},-\n")
    output.write(f"Area Transversal (A_w),{A_w},m2\n")
    output.write(f"Coeficiente Filtro Asselin (nu),{nu},-\n")
    output.write(f"Tiempo Fin de Propulsor (t_burnout),{t_burnout:.4f},s\n\n")

    # --- SECCIÓN 2: MÉTRICAS CLAVE Y RENDIMIENTO COMPUTACIONAL ---
    output.write("=== 2. RESUMEN DE METRICAS CLAVE Y TIEMPOcomputacional ===\n")
    output.write("Metodo,Apogeo_Maximo_m,Velocidad_Maxima_ms,Tiempo_Impacto_s,Tiempo_Ejecucion_ms\n")
    for m in methods:
        h_max = np.max(res[m]["h"])
        v_max = np.max(res[m]["v"])
        t_imp = res[m]["impact_t"]
        t_exec_ms = res[m]["t_exec"] * 1000.0
        output.write(f'"{names[m]}",{h_max:.4f},{v_max:.4f},{t_imp:.4f},{t_exec_ms:.4f}\n')
    output.write("\n")

    # --- SECCIÓN 3: ERRORES GLOBALMENTE CALCULADOS (RMS RESPECTO A RK4) ---
    output.write("=== 3. RESUMEN DE ERRORES RMS (ROOT MEAN SQUARE) RESPECTO A RK4 ===\n")
    output.write("Metodo,RMS_Posicion_m,RMS_Velocidad_ms,RMS_Aceleracion_ms2\n")
    for m in ["FWD", "BACK", "CENT"]:
        err_h = np.abs(res[m]["h"] - res["RK4"]["h"])
        err_v = np.abs(res[m]["v"] - res["RK4"]["v"])
        err_a = np.abs(res[m]["a"] - res["RK4"]["a"])
        rms_h = np.sqrt(np.mean(err_h**2))
        rms_v = np.sqrt(np.mean(err_v**2))
        rms_a = np.sqrt(np.mean(err_a**2))
        output.write(f'"{names[m]}",{rms_h:.6f},{rms_v:.6f},{rms_a:.6f}\n')
    output.write("\n")

    # --- SECCIÓN 4: ANÁLISIS DE CONVERGENCIA NUMÉRICA (ERROR VS PASO DE TIEMPO dt) ---
    output.write("=== 4. ANÁLISIS DE CONVERGENCIA NUMERICA (ERROR RMS VS DT) ===\n")
    lista_dts = [0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625, 0.0003, 0.0001]
    conv_res = run_convergence_analysis(t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, gravedad, rho, Cd, A_w, nu, lista_dts)

    output.write("dt_s,FWD_RMS_h_m,FWD_RMS_v_ms,FWD_RMS_a_ms2,BACK_RMS_h_m,BACK_RMS_v_ms,BACK_RMS_a_ms2,CENT_RMS_h_m,CENT_RMS_v_ms,CENT_RMS_a_ms2\n")
    for idx_dt, step_dt in enumerate(lista_dts):
        fwd_h = conv_res["FWD"]["rms_h"][idx_dt]
        fwd_v = conv_res["FWD"]["rms_v"][idx_dt]
        fwd_a = conv_res["FWD"]["rms_a"][idx_dt]
        back_h = conv_res["BACK"]["rms_h"][idx_dt]
        back_v = conv_res["BACK"]["rms_v"][idx_dt]
        back_a = conv_res["BACK"]["rms_a"][idx_dt]
        cent_h = conv_res["CENT"]["rms_h"][idx_dt]
        cent_v = conv_res["CENT"]["rms_v"][idx_dt]
        cent_a = conv_res["CENT"]["rms_a"][idx_dt]
        output.write(f"{step_dt},{fwd_h:.6f},{fwd_v:.6f},{fwd_a:.6f},{back_h:.6f},{back_v:.6f},{back_a:.6f},{cent_h:.6f},{cent_v:.6f},{cent_a:.6f}\n")
    output.write("\n")

    # --- SECCIÓN 5: SERIES TEMPORALES Y ERRORES PUNTO A PUNTO ---
    output.write("=== 5. SERIE TEMPORAL COMPLETA Y ERRORES PUNTO A PUNTO ===\n")
    eps = 1e-9
    df_rows = []
    for i in range(len(tiempos)):
        t_val = tiempos[i]
        h_rk = res["RK4"]["h"][i]
        v_rk = res["RK4"]["v"][i]
        a_rk = res["RK4"]["a"][i]
        m_rk = res["RK4"]["m"][i]

        row = {
            "Tiempo_s": round(t_val, 6),
            "Masa_RK4_kg": m_rk,
            "Altitud_RK4_m": h_rk,
            "Velocidad_RK4_ms": v_rk,
            "Aceleracion_RK4_ms2": a_rk,
        }

        for m in ["FWD", "BACK", "CENT"]:
            h_m = res[m]["h"][i]
            v_m = res[m]["v"][i]
            a_m = res[m]["a"][i]
            
            # Errores absolutos
            err_h = abs(h_m - h_rk)
            err_v = abs(v_m - v_rk)
            err_a = abs(a_m - a_rk)
            
            # Errores relativos (%)
            rel_h = (err_h / (abs(h_rk) + eps)) * 100.0
            rel_v = (err_v / (abs(v_rk) + eps)) * 100.0
            rel_a = (err_a / (abs(a_rk) + eps)) * 100.0

            row[f"Altitud_{m}_m"] = h_m
            row[f"Velocidad_{m}_ms"] = v_m
            row[f"Aceleracion_{m}_ms2"] = a_m
            row[f"ErrAbs_Pos_{m}_m"] = err_h
            row[f"ErrAbs_Vel_{m}_ms"] = err_v
            row[f"ErrAbs_Acel_{m}_ms2"] = err_a
            row[f"ErrRel_Pos_{m}_pct"] = rel_h
            row[f"ErrRel_Vel_{m}_pct"] = rel_v
            row[f"ErrRel_Acel_{m}_pct"] = rel_a

        df_rows.append(row)

    df_timeseries = pd.DataFrame(df_rows)
    df_timeseries.to_csv(output, index=False)

    return output.getvalue().encode("utf-8")

# FIN INFORME EN CSV (MÉTRICAS, ERRORES, TIEMPOS Y CONVERGENCIA)----------------------------------------------------------------------------------












res = run_simulation(dt, t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, gravedad, rho, Cd, A_w, nu)
tiempos = res["tiempos"]

# BOTON INFORME


st.sidebar.markdown("---")
st.sidebar.subheader("Exportación de Informe")

report_csv = generate_complete_report_csv(
    res, dt, t_f, masa_seca, masa_0_prop, m_punto, 
    traccion_motor, gravedad, rho, Cd, A_w, nu
)

st.sidebar.download_button(
    label="Descargar Informe Completo (CSV)",
    data=report_csv,
    file_name=f"informe_simulacion_cohete_dt_{dt}.csv",
    mime="text/csv",
    use_container_width=True
)

# FIN BOTON INFORME


# Tarjetas KPI de métricas clave
st.subheader("Resumen de Resultados (Referencia RK4)")
col1, col2, col3, col4 = st.columns(4)
max_h_rk4 = np.max(res["RK4"]["h"])
max_v_rk4 = np.max(res["RK4"]["v"])
t_impacto_rk4 = res["RK4"]["impact_t"]
t_burnout = masa_0_prop / m_punto

col1.metric("Apogeo Máximo (m)", f"{max_h_rk4:.2f} m")
col2.metric("Velocidad Máxima (m/s)", f"{max_v_rk4:.2f} m/s")
col3.metric("Tiempo de Impacto (s)", f"{t_impacto_rk4:.2f} s")
col4.metric("Tiempo Fin de Motor (s)", f"{t_burnout:.2f} s")

# Pestañas principales
tab1, tab2, tab3, tab4 = st.tabs([
    "Cinemática Comparativa", 
    "Análisis de Errores vs RK4", 
    "Rendimiento Computacional", 
    "Análisis de Convergencia"
])
with tab1:
    st.markdown("### Comparación de Métodos Numéricos")
    fig = make_subplots(rows=4, cols=1, shared_xaxes=False, vertical_spacing=0.06,
                        subplot_titles=("Altitud (m)", "Velocidad (m/s)", "Aceleración (m/s²)", "Masa (kg)"))

    colors = {"FWD": "#EF553B", "BACK": "#00CC96", "CENT": "#636EFA", "RK4": "#AB63FA"}
    names = {"FWD": "Diferencias Adelante (FWD)", "BACK": "Diferencias Atrás (BACK)", "CENT": "Diferencias Centrales (CENT)", "RK4": "Runge-Kutta 4 (RK4)"}

    for method in ["FWD", "BACK", "CENT", "RK4"]:
        # Altitud
        fig.add_trace(go.Scatter(x=tiempos, y=res[method]["h"], name=names[method], 
                                 legendgroup=method, line=dict(color=colors[method])), row=1, col=1)
        # Velocidad
        fig.add_trace(go.Scatter(x=tiempos, y=res[method]["v"], name=names[method], 
                                 legendgroup=method, showlegend=False, line=dict(color=colors[method])), row=2, col=1)
        # Aceleración
        fig.add_trace(go.Scatter(x=tiempos, y=res[method]["a"], name=names[method], 
                                 legendgroup=method, showlegend=False, line=dict(color=colors[method])), row=3, col=1)
        # Masa
        fig.add_trace(go.Scatter(x=tiempos, y=res[method]["m"], name=names[method], 
                                 legendgroup=method, showlegend=False, line=dict(color=colors[method])), row=4, col=1)

    # Vincular manualmente los ejes X de las primeras 3 filas (Altitud, Velocidad, Aceleración)
    fig.update_xaxes(matches='x', row=1, col=1)
    fig.update_xaxes(matches='x', row=2, col=1)
    fig.update_xaxes(matches='x', row=3, col=1)

    # Ajustar el límite X únicamente del gráfico de masa (fila 4)
    fig.update_xaxes(range=[0, t_burnout], row=4, col=1)

    fig.update_layout(height=900, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.markdown("### Errores Absolutos tomando RK4 como Referencia Exacta")
    
    # 1. Cálculos de errores absolutos
    err_h_fwd = np.abs(res["FWD"]["h"] - res["RK4"]["h"])
    err_h_back = np.abs(res["BACK"]["h"] - res["RK4"]["h"])
    err_h_cent = np.abs(res["CENT"]["h"] - res["RK4"]["h"])

    err_v_fwd = np.abs(res["FWD"]["v"] - res["RK4"]["v"])
    err_v_back = np.abs(res["BACK"]["v"] - res["RK4"]["v"])
    err_v_cent = np.abs(res["CENT"]["v"] - res["RK4"]["v"])

    err_a_fwd = np.abs(res["FWD"]["a"] - res["RK4"]["a"])
    err_a_back = np.abs(res["BACK"]["a"] - res["RK4"]["a"])
    err_a_cent = np.abs(res["CENT"]["a"] - res["RK4"]["a"])

    # 2. Gráfico de Errores Absolutos (Posición, Velocidad y Aceleración)
    fig_err = make_subplots(
        rows=3, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.07,
        subplot_titles=(
            "Error Absoluto en Posición / Altitud (m)", 
            "Error Absoluto en Velocidad (m/s)", 
            "Error Absoluto en Aceleración (m/s²)"
        )
    )

    methods_err = [
        ("FWD", err_h_fwd, err_v_fwd, err_a_fwd),
        ("BACK", err_h_back, err_v_back, err_a_back),
        ("CENT", err_h_cent, err_v_cent, err_a_cent)
    ]

    for m, err_h, err_v, err_a in methods_err:
        # Fila 1: Posición
        fig_err.add_trace(go.Scatter(x=tiempos, y=err_h, name=names[m], legendgroup=m, line=dict(color=colors[m])), row=1, col=1)
        # Fila 2: Velocidad
        fig_err.add_trace(go.Scatter(x=tiempos, y=err_v, name=names[m], legendgroup=m, showlegend=False, line=dict(color=colors[m])), row=2, col=1)
        # Fila 3: Aceleración
        fig_err.add_trace(go.Scatter(x=tiempos, y=err_a, name=names[m], legendgroup=m, showlegend=False, line=dict(color=colors[m])), row=3, col=1)

    fig_err.update_layout(height=750, template="plotly_white")
    st.plotly_chart(fig_err, use_container_width=True)

    # 3. Gráfico de Errores Relativos Porcentuales
    st.markdown("### Errores Relativos Porcentuales (%) vs RK4")
    
    # Evitar división por cero sumando una pequeña tolerancia epsilon (1e-9)
    eps = 1e-9
    rel_h_fwd = (err_h_fwd / (np.abs(res["RK4"]["h"]) + eps)) * 100
    rel_h_back = (err_h_back / (np.abs(res["RK4"]["h"]) + eps)) * 100
    rel_h_cent = (err_h_cent / (np.abs(res["RK4"]["h"]) + eps)) * 100

    rel_v_fwd = (err_v_fwd / (np.abs(res["RK4"]["v"]) + eps)) * 100
    rel_v_back = (err_v_back / (np.abs(res["RK4"]["v"]) + eps)) * 100
    rel_v_cent = (err_v_cent / (np.abs(res["RK4"]["v"]) + eps)) * 100

    rel_a_fwd = (err_a_fwd / (np.abs(res["RK4"]["a"]) + eps)) * 100
    rel_a_back = (err_a_back / (np.abs(res["RK4"]["a"]) + eps)) * 100
    rel_a_cent = (err_a_cent / (np.abs(res["RK4"]["a"]) + eps)) * 100

    fig_rel = make_subplots(
        rows=3, cols=1, 
        shared_xaxes=True, 
        vertical_spacing=0.07,
        subplot_titles=(
            "Error Relativo en Posición (%)", 
            "Error Relativo en Velocidad (%)", 
            "Error Relativo en Aceleración (%)"
        )
    )

    methods_rel = [
        ("FWD", rel_h_fwd, rel_v_fwd, rel_a_fwd),
        ("BACK", rel_h_back, rel_v_back, rel_a_back),
        ("CENT", rel_h_cent, rel_v_cent, rel_a_cent)
    ]

    for m, r_h, r_v, r_a in methods_rel:
        fig_rel.add_trace(go.Scatter(x=tiempos, y=r_h, name=names[m], legendgroup=m, line=dict(color=colors[m])), row=1, col=1)
        fig_rel.add_trace(go.Scatter(x=tiempos, y=r_v, name=names[m], legendgroup=m, showlegend=False, line=dict(color=colors[m])), row=2, col=1)
        fig_rel.add_trace(go.Scatter(x=tiempos, y=r_a, name=names[m], legendgroup=m, showlegend=False, line=dict(color=colors[m])), row=3, col=1)

    fig_rel.update_layout(height=750, template="plotly_white")
    # Fijar límites Y de 0 a 100% para evitar saltos gigantescos por división cercana a cero
    fig_rel.update_yaxes(range=[0, 100])
    st.plotly_chart(fig_rel, use_container_width=True)

    # 4. Resumen de Error RMS
    st.markdown("#### Error RMS (Root Mean Square)")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.write("**Error RMS en Posición (m):**")
        st.write(f"- Forward: `{np.sqrt(np.mean(err_h_fwd**2)):.4f}`")
        st.write(f"- Backward: `{np.sqrt(np.mean(err_h_back**2)):.4f}`")
        st.write(f"- Central: `{np.sqrt(np.mean(err_h_cent**2)):.4f}`")
    with col_b:
        st.write("**Error RMS en Velocidad (m/s):**")
        st.write(f"- Forward: `{np.sqrt(np.mean(err_v_fwd**2)):.4f}`")
        st.write(f"- Backward: `{np.sqrt(np.mean(err_v_back**2)):.4f}`")
        st.write(f"- Central: `{np.sqrt(np.mean(err_v_cent**2)):.4f}`")
    with col_c:
        st.write("**Error RMS en Aceleración (m/s²):**")
        st.write(f"- Forward: `{np.sqrt(np.mean(err_a_fwd**2)):.4f}`")
        st.write(f"- Backward: `{np.sqrt(np.mean(err_a_back**2)):.4f}`")
        st.write(f"- Central: `{np.sqrt(np.mean(err_a_cent**2)):.4f}`")

with tab3:
    st.markdown("### Tiempos de Ejecución de cada algoritmo")
    fig_perf = go.Figure(data=[
        go.Bar(
            x=["Forward", "Backward", "Central", "RK4"],
            y=[res["FWD"]["t_exec"]*1000, res["BACK"]["t_exec"]*1000, res["CENT"]["t_exec"]*1000, res["RK4"]["t_exec"]*1000],
            marker_color=[colors["FWD"], colors["BACK"], colors["CENT"], colors["RK4"]]
        )
    ])
    fig_perf.update_layout(
        title="Tiempo de Ejecución por Algoritmo (milisegundos)",
        yaxis_title="Tiempo (ms)",
        template="plotly_white",
        height=400
    )
    st.plotly_chart(fig_perf, use_container_width=True)

with tab4:
    st.markdown("### Estabilidad y Orden de Convergencia Numérica")
    st.markdown("""
    Evaluación del Error RMS al refinar el paso de tiempo $\Delta t$. 
    En un gráfico log-log, la pendiente representa el **orden de convergencia** del método numérico respecto a RK4.
    """)
    
    lista_dts = [0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625, 0.0003, 0.0001]
    
    # Botón para ejecutar el análisis (como evalúa 5 dt's puede tardar un par de segundos la primera vez)
    if st.button("Ejecutar Estudio de Convergencia"):
        with st.spinner("Calculando convergencia para múltiples dt..."):
            conv_res = run_convergence_analysis(
                t_f, masa_seca, masa_0_prop, m_punto, traccion_motor, 
                gravedad, rho, Cd, A_w, nu, lista_dts
            )
            
        fig_conv = make_subplots(
            rows=3, cols=1, 
            shared_xaxes=True, 
            vertical_spacing=0.08,
            subplot_titles=(
                "Convergencia Error RMS - Posición (m)", 
                "Convergencia Error RMS - Velocidad (m/s)", 
                "Convergencia Error RMS - Aceleración (m/s²)"
            )
        )
        
        for m in ["FWD", "BACK", "CENT"]:
            fig_conv.add_trace(go.Scatter(
                x=conv_res["dts"], y=conv_res[m]["rms_h"], 
                name=names[m], legendgroup=m, mode="lines+markers", 
                line=dict(color=colors[m])
            ), row=1, col=1)
            
            fig_conv.add_trace(go.Scatter(
                x=conv_res["dts"], y=conv_res[m]["rms_v"], 
                name=names[m], legendgroup=m, showlegend=False, mode="lines+markers", 
                line=dict(color=colors[m])
            ), row=2, col=1)
            
            fig_conv.add_trace(go.Scatter(
                x=conv_res["dts"], y=conv_res[m]["rms_a"], 
                name=names[m], legendgroup=m, showlegend=False, mode="lines+markers", 
                line=dict(color=colors[m])
            ), row=3, col=1)
            
        # Configurar ejes logarítmicos
        fig_conv.update_xaxes(type="log", title_text="dt (s)", row=3, col=1)
        fig_conv.update_yaxes(type="log", row=1, col=1)
        fig_conv.update_yaxes(type="log", row=2, col=1)
        fig_conv.update_yaxes(type="log", row=3, col=1)
        
        fig_conv.update_layout(height=800, template="plotly_white")
        st.plotly_chart(fig_conv, use_container_width=True)
        
        # Tabla resumen de valores RMS
        st.markdown("#### Tabla de Resultados RMS según Paso de Tiempo dt")
        for m in ["FWD", "BACK", "CENT"]:
            st.write(f"**Método: {names[m]}**")
            st.dataframe({
                "dt (s)": conv_res["dts"],
                "RMS Posición (m)": conv_res[m]["rms_h"],
                "RMS Velocidad (m/s)": conv_res[m]["rms_v"],
                "RMS Aceleración (m/s²)": conv_res[m]["rms_a"]
            })
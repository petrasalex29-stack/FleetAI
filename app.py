from pathlib import Path
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fleet_engine import FleetSimulator

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FleetAI",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def build_simulator():
    return FleetSimulator(APP_DIR, seed=42)

def fresh_simulator():
    # Reset is deliberately explicit and complete.
    sim = build_simulator()
    sim.reset()
    return sim

if "sim" not in st.session_state:
    st.session_state.sim = fresh_simulator()
if "running" not in st.session_state:
    st.session_state.running = False
if "selected_vehicle" not in st.session_state:
    st.session_state.selected_vehicle = "V01"
if "simulation_speed" not in st.session_state:
    st.session_state.simulation_speed = 1
if "chart_metric" not in st.session_state:
    st.session_state.chart_metric = "Viteză"

sim = st.session_state.sim

# ---------------- Sidebar / controls ----------------
with st.sidebar:
    st.title("FleetAI")
    st.caption("Controlul demonstrației live")

    status = "LIVE" if st.session_state.running else "PAUZĂ"
    st.metric("Stare simulare", status)

    c1, c2 = st.columns(2)
    if c1.button("▶ Pornește", use_container_width=True):
        st.session_state.running = True
        st.rerun()
    if c2.button("⏸ Pauză", use_container_width=True):
        st.session_state.running = False
        st.rerun()

    if st.button("↺ Resetare completă", use_container_width=True, type="secondary"):
        # Important: no stale references survive reset.
        st.session_state.running = False
        st.session_state.sim.reset()
        st.session_state.selected_vehicle = "V01"
        st.session_state.chart_metric = "Viteză"
        st.toast("Simularea a fost resetată complet.")
        st.rerun()

    st.session_state.selected_vehicle = st.selectbox(
        "Vehicul analizat",
        list(sim.vehicles.keys()),
        index=list(sim.vehicles.keys()).index(st.session_state.selected_vehicle),
    )

    if st.button("⚠ Injectează anomalie", use_container_width=True, type="primary"):
        vehicle = st.session_state.selected_vehicle
        sim.inject_anomaly(vehicle, duration_ticks=10)
        # One immediate physical evolution step makes the action visibly verifiable,
        # even if the simulation is currently paused.
        sim.step(1)
        st.toast(f"Anomalie injectată pentru {vehicle}.")
        st.rerun()

    st.session_state.simulation_speed = st.select_slider(
        "Viteza simulării",
        options=[1, 2, 4],
        value=st.session_state.simulation_speed,
        format_func=lambda x: f"{x}×",
    )

    st.divider()
    st.caption(
        "Aplicația folosește direct modelele sklearn antrenate offline: "
        "Random Forest și Isolation Forest."
    )
    st.caption(
        "Datele live sunt sintetice; aplicația nu este conectată la vehicule reale."
    )

# ---------------- Header ----------------
h1, h2 = st.columns([5, 1])
with h1:
    st.title("FleetAI")
    st.caption("Monitorizare telematică inteligentă și evaluarea riscului flotei")
with h2:
    st.metric("Status", "● LIVE" if st.session_state.running else "● PAUZĂ")


def probability_figure(v):
    labels = ["Economic", "Normal", "Agresiv"]
    vals = [100 * v.probabilities.get(x, 0.0) for x in labels]
    fig = go.Figure(go.Bar(
        x=vals,
        y=labels,
        orientation="h",
        text=[f"{x:.0f}%" for x in vals],
        textposition="auto",
    ))
    fig.update_layout(
        height=245,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(range=[0, 100], title="Probabilitate [%]"),
        yaxis=dict(title=""),
        showlegend=False,
    )
    return fig


def risk_gauge(v):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=v.fleet_risk_score,
        number={"suffix": " / 100"},
        gauge={
            "axis": {"range": [0, 100]},
            "steps": [
                {"range": [0, 35]},
                {"range": [35, 60]},
                {"range": [60, 100]},
            ],
            "threshold": {
                "line": {"width": 4},
                "thickness": 0.8,
                "value": v.fleet_risk_score,
            },
        },
    ))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=20, b=10))
    return fig


def render_live():
    # The real simulation is advanced only while running.
    if st.session_state.running:
        sim.step(st.session_state.simulation_speed)

    fleet = sim.fleet_table()
    high = int((fleet["Nivel risc"] == "Ridicat").sum())
    anomalies = int((fleet["Isolation Forest"] == "Anomalie").sum())
    avg_frs = float(fleet["FRS"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Vehicule monitorizate", len(fleet))
    k2.metric("Vehicule cu risc ridicat", high)
    k3.metric("Anomalii active", anomalies)
    k4.metric("Fleet Risk Score mediu", f"{avg_frs:.1f} / 100")

    st.subheader("Situația flotei")
    st.dataframe(
        fleet,
        use_container_width=True,
        hide_index=True,
        height=390,
        column_config={
            "FRS": st.column_config.ProgressColumn(
                "Fleet Risk Score",
                min_value=0,
                max_value=100,
                format="%.1f",
            ),
        },
    )

    vehicle_id = st.session_state.selected_vehicle
    v = sim.vehicles[vehicle_id]

    st.subheader(f"Analiză detaliată — {vehicle_id}")
    a, b, c, d, e = st.columns(5)
    a.metric("Viteză", f"{v.speed:.1f} km/h")
    b.metric("Turație motor", f"{v.rpm:.0f} rot/min")
    c.metric("Consum", f"{v.fuel:.1f} l/100 km")
    d.metric("Temperatură", f"{v.coolant_temp:.1f} °C")
    e.metric("Fleet Risk Score", f"{v.fleet_risk_score:.1f}", v.risk_level)

    left, middle, right = st.columns([1, 1, 1])

    with left:
        st.markdown("#### Random Forest")
        st.plotly_chart(probability_figure(v), use_container_width=True, config={"displayModeBar": False})
        st.write(f"**Stil de conducere estimat:** {v.prediction}")

    with middle:
        st.markdown("#### Isolation Forest")
        st.metric("Rezultat", v.anomaly_label)
        st.progress(
            float(v.anomaly_score),
            text=f"Scor de anomalie: {100*v.anomaly_score:.0f}%"
        )
        if v.anomaly_remaining > 0:
            st.warning(
                f"Anomalie simulată activă: încă {v.anomaly_remaining} cicluri."
            )
        else:
            st.caption("Detectarea indică abatere statistică, nu diagnostic mecanic.")

        st.markdown("#### Componente FRS")
        st.progress(v.driver_risk, text=f"Comportament conducător: {100*v.driver_risk:.0f}%")
        st.progress(v.anomaly_score, text=f"Anomalie: {100*v.anomaly_score:.0f}%")
        st.progress(v.operational_stress, text=f"Stres operațional: {100*v.operational_stress:.0f}%")

    with right:
        st.markdown("#### Fleet Risk Score")
        st.plotly_chart(risk_gauge(v), use_container_width=True, config={"displayModeBar": False})
        st.write(f"**Nivel de risc:** {v.risk_level}")

    st.subheader("Date telematice în timp aproape real")
    st.session_state.chart_metric = st.radio(
        "Parametru vizualizat",
        ["Viteză", "RPM", "Consum", "Temperatură", "Accelerație"],
        horizontal=True,
        index=["Viteză", "RPM", "Consum", "Temperatură", "Accelerație"].index(st.session_state.chart_metric),
    )

    hist = sim.history_frame(vehicle_id)
    mapping = {
        "Viteză": ("speed", "Viteză [km/h]"),
        "RPM": ("rpm", "Turație [rot/min]"),
        "Consum": ("fuel", "Consum [l/100 km]"),
        "Temperatură": ("temp", "Temperatură [°C]"),
        "Accelerație": ("acceleration", "Accelerație [m/s²]"),
    }
    col, label = mapping[st.session_state.chart_metric]
    chart_df = hist.set_index("t")[[col]].rename(columns={col: label})
    st.line_chart(chart_df, height=310)

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.subheader("Centrul de alerte")
        if sim.alerts:
            st.dataframe(
                pd.DataFrame(sim.alerts)[["t", "vehicle", "message", "severity"]].rename(columns={
                    "t": "Timp [s]",
                    "vehicle": "Vehicul",
                    "message": "Eveniment",
                    "severity": "Severitate",
                }),
                hide_index=True,
                use_container_width=True,
                height=260,
            )
        else:
            st.success("Nu există alerte active.")

    with c2:
        st.subheader("Arhitectura sistemului")
        st.write(
            "**Date telematice sintetice → Preprocesare → Feature Engineering → "
            "Random Forest + Isolation Forest → Fleet Risk Score → Dashboard**"
        )
        st.caption(
            "Extensie reală posibilă: CAN + OBD-II + GNSS + TCU → AI → Dashboard."
        )
        with open(APP_DIR / "metrici_model.json", encoding="utf-8") as f:
            metrics = json.load(f)
        st.info(
            f"Experiment offline: {metrics['dataset']['total_trips']} deplasări, "
            f"{metrics['dataset']['drivers']} conducători auto, "
            f"{metrics['dataset']['vehicles']} autovehicule. "
            f"Accuracy Random Forest: {100*metrics['random_forest']['accuracy']:.1f}%."
        )

    with st.expander("Vectorul de caracteristici transmis efectiv modelelor AI"):
        feats = sim.features(vehicle_id)
        st.dataframe(
            pd.DataFrame({"Caracteristică": feats.keys(), "Valoare": feats.values()}),
            hide_index=True,
            use_container_width=True,
        )

    st.caption(
        "Prototip academic. Datele telematice ale vehiculelor sunt generate sintetic "
        "pentru validarea metodologiei și demonstrație. Modelele Random Forest și "
        "Isolation Forest sunt modelele sklearn antrenate offline."
    )


# Timed fragment: no manual refresh needed.
@st.fragment(run_every="1s")
def live_fragment():
    render_live()

live_fragment()

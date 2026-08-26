from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import joblib

FEATURES = [
    "distance_km",
    "duration_min",
    "avg_speed_kmh",
    "max_speed_kmh",
    "speed_std_kmh",
    "max_acceleration_ms2",
    "max_deceleration_ms2",
    "hard_accel_100km",
    "hard_brake_100km",
    "avg_rpm",
    "fuel_consumption_l100km",
    "max_coolant_temp_c",
]

ROUTE_BASE = {
    "Urban": {"speed": 34.0, "rpm": 1850.0, "fuel": 8.2, "temp": 91.0},
    "Mixt": {"speed": 58.0, "rpm": 2050.0, "fuel": 7.3, "temp": 93.0},
    "Autostradă": {"speed": 98.0, "rpm": 2300.0, "fuel": 6.8, "temp": 94.0},
}

PROFILE = {
    "Economic": {"speed_bias": -4.0, "event_prob": 0.025, "rpm_bias": -160.0, "fuel_bias": -0.45},
    "Normal": {"speed_bias": 0.0, "event_prob": 0.055, "rpm_bias": 0.0, "fuel_bias": 0.0},
    "Agresiv": {"speed_bias": 7.0, "event_prob": 0.115, "rpm_bias": 300.0, "fuel_bias": 0.85},
}


@dataclass
class VehicleState:
    vehicle_id: str
    driver_id: str
    route: str
    simulator_profile: str
    speed: float
    rpm: float
    fuel: float
    coolant_temp: float
    acceleration: float = 0.0
    distance_km: float = 8.0
    duration_min: float = 15.0
    hard_accel_count: int = 0
    hard_brake_count: int = 0
    anomaly_remaining: int = 0
    anomaly_intensity: float = 0.0
    history: List[dict] = field(default_factory=list)
    prediction: str = "Normal"
    probabilities: Dict[str, float] = field(default_factory=dict)
    anomaly_label: str = "Normal"
    anomaly_score: float = 0.0
    driver_risk: float = 0.0
    operational_stress: float = 0.0
    fleet_risk_score: float = 0.0
    risk_level: str = "Scăzut"


class FleetSimulator:
    def __init__(self, asset_dir: str | Path, seed: int = 42):
        self.asset_dir = Path(asset_dir)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.rf = joblib.load(self.asset_dir / "random_forest_driver_style.joblib")
        self.iso = joblib.load(self.asset_dir / "isolation_forest_anomaly.joblib")
        # Avoid joblib process/thread oversubscription during frequent one-row live inference.
        if hasattr(self.rf, "n_jobs"):
            self.rf.n_jobs = 1
        if hasattr(self.iso, "n_jobs"):
            self.iso.n_jobs = 1
        self.reference = pd.read_csv(self.asset_dir / "dataset_telematic_sintetic.csv")

        ref_x = self.reference[FEATURES]
        ref_iso = -self.iso.decision_function(ref_x)
        self.iso_lo, self.iso_hi = np.percentile(ref_iso, [5, 99])

        self.oper_anchors = {}
        for c in ["avg_rpm", "fuel_consumption_l100km", "max_coolant_temp_c"]:
            self.oper_anchors[c] = tuple(np.percentile(self.reference[c], [10, 90]))

        self.elapsed_seconds = 0
        self.alerts: List[dict] = []
        self._alert_last = {}
        self.vehicles: Dict[str, VehicleState] = {}
        self.reset()

    def reset(self):
        """Restores the complete simulation to a clean deterministic initial state."""
        self.rng = np.random.default_rng(self.seed)
        self.elapsed_seconds = 0
        self.alerts = []
        self._alert_last = {}
        self.vehicles = {}

        route_cycle = ["Urban", "Mixt", "Autostradă"]
        profile_cycle = [
            "Economic", "Normal", "Normal", "Agresiv", "Economic",
            "Normal", "Agresiv", "Normal", "Economic", "Normal",
            "Agresiv", "Normal", "Economic", "Normal", "Agresiv",
            "Normal", "Economic", "Normal", "Agresiv", "Normal",
        ]

        for i in range(1, 21):
            vid = f"V{i:02d}"
            route = route_cycle[(i - 1) % 3]
            profile = profile_cycle[i - 1]
            b = ROUTE_BASE[route]
            p = PROFILE[profile]

            speed = max(8.0, b["speed"] + p["speed_bias"] + self.rng.normal(0, 3.0))
            rpm = max(850.0, b["rpm"] + p["rpm_bias"] + self.rng.normal(0, 90))
            fuel = max(3.5, b["fuel"] + p["fuel_bias"] + self.rng.normal(0, 0.25))
            temp = float(np.clip(b["temp"] + self.rng.normal(0, 1.0), 80, 104))

            v = VehicleState(
                vehicle_id=vid,
                driver_id=f"D{i:03d}",
                route=route,
                simulator_profile=profile,
                speed=float(speed),
                rpm=float(rpm),
                fuel=float(fuel),
                coolant_temp=temp,
                distance_km=float(speed * 15 / 60),
                duration_min=15.0,
            )
            self._append_history(v)
            self._evaluate(v)
            self.vehicles[vid] = v
        return self

    def inject_anomaly(self, vehicle_id: str, duration_ticks: int = 10):
        """Starts a gradual abnormal-operating episode for a selected vehicle."""
        v = self.vehicles[vehicle_id]
        v.anomaly_remaining = max(v.anomaly_remaining, duration_ticks)
        v.anomaly_intensity = max(v.anomaly_intensity, 0.18)
        self._add_alert(v, "Anomalie simulată injectată", "AVERTIZARE", force=True)
        return v

    def step(self, speed_multiplier: int = 1):
        """Advances all 20 vehicles. Multiplier changes the amount of virtual evolution per refresh."""
        speed_multiplier = int(np.clip(speed_multiplier, 1, 4))
        for _ in range(speed_multiplier):
            self.elapsed_seconds += 1
            for v in self.vehicles.values():
                self._step_vehicle(v)
        return self

    def _step_vehicle(self, v: VehicleState):
        b = ROUTE_BASE[v.route]
        p = PROFILE[v.simulator_profile]
        prev_speed = v.speed

        target_speed = b["speed"] + p["speed_bias"] + self.rng.normal(0, 5.0)
        v.speed = 0.78 * v.speed + 0.22 * target_speed

        event = None
        if self.rng.random() < p["event_prob"]:
            if self.rng.random() < 0.52:
                v.speed += self.rng.uniform(8, 17)
                v.acceleration = self.rng.uniform(2.3, 3.7)
                v.hard_accel_count += 1
                event = "Accelerare puternică detectată"
            else:
                v.speed -= self.rng.uniform(9, 19)
                v.acceleration = -self.rng.uniform(2.8, 4.5)
                v.hard_brake_count += 1
                event = "Frânare puternică detectată"
        else:
            v.acceleration = float(np.clip(
                (v.speed - prev_speed) / 3.2 + self.rng.normal(0, 0.18),
                -2.2, 2.0
            ))

        v.speed = float(np.clip(v.speed, 4, 150))

        v.rpm = float(np.clip(
            900 + 21 * v.speed + p["rpm_bias"] + self.rng.normal(0, 90),
            800, 5000
        ))
        v.fuel = float(np.clip(
            b["fuel"] + p["fuel_bias"]
            + max(v.rpm - 1700, 0) / 2400
            + 0.22 * abs(v.acceleration)
            + self.rng.normal(0, 0.20),
            4, 18
        ))
        v.coolant_temp = float(np.clip(
            v.coolant_temp
            + (0.08 if v.rpm > 3200 else -0.02)
            + self.rng.normal(0, 0.12),
            80, 116
        ))

        # Gradual injected anomaly. It ramps up, stays visible for several cycles,
        # and therefore produces a clear demonstrable response in the real ML pipeline.
        if v.anomaly_remaining > 0:
            v.anomaly_intensity = min(1.0, v.anomaly_intensity + 0.16)
            intensity = v.anomaly_intensity
            v.rpm = float(np.clip(v.rpm + 1250 * intensity, 800, 5000))
            v.fuel = float(np.clip(v.fuel + 5.0 * intensity, 4, 18))
            v.coolant_temp = float(np.clip(v.coolant_temp + 2.4 * intensity, 80, 118))
            if intensity > 0.55:
                v.acceleration = float(np.clip(v.acceleration + 1.1 * intensity, -5, 4))
            v.anomaly_remaining -= 1
        else:
            v.anomaly_intensity = max(0.0, v.anomaly_intensity - 0.10)

        v.distance_km += v.speed / 3600.0
        v.duration_min += 1.0 / 60.0

        if event:
            self._add_alert(v, event, "AVERTIZARE")

        self._append_history(v)
        self._evaluate(v)

        if v.coolant_temp >= 106:
            self._add_alert(v, "Temperatură ridicată a lichidului de răcire", "CRITIC")
        if v.anomaly_label == "Anomalie":
            self._add_alert(v, "Isolation Forest a detectat o anomalie", "CRITIC")
        if v.risk_level == "Ridicat":
            self._add_alert(v, f"Fleet Risk Score ridicat ({v.fleet_risk_score:.0f}/100)", "CRITIC")

    def _append_history(self, v: VehicleState):
        v.history.append({
            "t": self.elapsed_seconds,
            "speed": v.speed,
            "rpm": v.rpm,
            "fuel": v.fuel,
            "temp": v.coolant_temp,
            "acceleration": v.acceleration,
        })
        v.history = v.history[-60:]

    def features(self, vehicle_id: str) -> dict:
        v = self.vehicles[vehicle_id]
        h = pd.DataFrame(v.history)

        if len(h) < 2:
            speed_std = 0.5
        else:
            speed_std = max(float(h["speed"].std(ddof=0)), 0.5)

        max_acc = max(float(h["acceleration"].max()), 0.35)
        max_dec = min(float(h["acceleration"].min()), -0.45)
        distance = max(v.distance_km, 5.0)

        return {
            "distance_km": float(v.distance_km),
            "duration_min": float(v.duration_min),
            "avg_speed_kmh": float(h["speed"].mean()),
            "max_speed_kmh": float(h["speed"].max()),
            "speed_std_kmh": speed_std,
            "max_acceleration_ms2": max_acc,
            "max_deceleration_ms2": max_dec,
            "hard_accel_100km": float(np.clip(v.hard_accel_count / distance * 100, 0, 30)),
            "hard_brake_100km": float(np.clip(v.hard_brake_count / distance * 100, 0, 30)),
            "avg_rpm": float(h["rpm"].mean()),
            "fuel_consumption_l100km": float(h["fuel"].mean()),
            "max_coolant_temp_c": float(h["temp"].max()),
        }

    def _evaluate(self, v: VehicleState):
        feats = self.features(v.vehicle_id) if v.vehicle_id in self.vehicles else self._features_direct(v)
        x = pd.DataFrame([feats], columns=FEATURES)

        v.prediction = str(self.rf.predict(x)[0])
        probs = self.rf.predict_proba(x)[0]
        v.probabilities = {str(c): float(p) for c, p in zip(self.rf.classes_, probs)}

        iso_pred = int(self.iso.predict(x)[0])
        raw = float(-self.iso.decision_function(x)[0])
        anomaly_score = float(np.clip(
            (raw - self.iso_lo) / max(self.iso_hi - self.iso_lo, 1e-9),
            0, 1
        ))
        v.anomaly_label = "Anomalie" if iso_pred == -1 else "Normal"
        v.anomaly_score = anomaly_score

        v.driver_risk = float(np.clip(
            v.probabilities.get("Agresiv", 0.0)
            + 0.35 * v.probabilities.get("Normal", 0.0),
            0, 1
        ))

        oper_scores = []
        for c, value in [
            ("avg_rpm", feats["avg_rpm"]),
            ("fuel_consumption_l100km", feats["fuel_consumption_l100km"]),
            ("max_coolant_temp_c", feats["max_coolant_temp_c"]),
        ]:
            q10, q90 = self.oper_anchors[c]
            oper_scores.append(np.clip((value - q10) / max(q90 - q10, 1e-9), 0, 1))

        v.operational_stress = float(np.mean(oper_scores))
        v.fleet_risk_score = float(np.clip(
            100 * (
                0.55 * v.driver_risk
                + 0.25 * v.anomaly_score
                + 0.20 * v.operational_stress
            ),
            0, 100
        ))
        v.risk_level = (
            "Scăzut" if v.fleet_risk_score <= 35
            else "Moderat" if v.fleet_risk_score <= 60
            else "Ridicat"
        )

    def _features_direct(self, v: VehicleState) -> dict:
        # Used only while a newly created vehicle is being initialized.
        h = pd.DataFrame(v.history)
        distance = max(v.distance_km, 5.0)
        return {
            "distance_km": float(v.distance_km),
            "duration_min": float(v.duration_min),
            "avg_speed_kmh": float(h["speed"].mean()),
            "max_speed_kmh": float(h["speed"].max()),
            "speed_std_kmh": max(float(h["speed"].std(ddof=0)) if len(h)>1 else 0.5, 0.5),
            "max_acceleration_ms2": max(float(h["acceleration"].max()), 0.35),
            "max_deceleration_ms2": min(float(h["acceleration"].min()), -0.45),
            "hard_accel_100km": float(np.clip(v.hard_accel_count / distance * 100, 0, 30)),
            "hard_brake_100km": float(np.clip(v.hard_brake_count / distance * 100, 0, 30)),
            "avg_rpm": float(h["rpm"].mean()),
            "fuel_consumption_l100km": float(h["fuel"].mean()),
            "max_coolant_temp_c": float(h["temp"].max()),
        }

    def _add_alert(self, v: VehicleState, message: str, severity: str, force: bool = False):
        key = (v.vehicle_id, message)
        last = self._alert_last.get(key, -10_000)
        if not force and self.elapsed_seconds - last < 15:
            return
        self._alert_last[key] = self.elapsed_seconds
        self.alerts.insert(0, {
            "t": self.elapsed_seconds,
            "vehicle": v.vehicle_id,
            "message": message,
            "severity": severity,
        })
        self.alerts = self.alerts[:20]

    def fleet_table(self) -> pd.DataFrame:
        rows = []
        for v in self.vehicles.values():
            rows.append({
                "Vehicul": v.vehicle_id,
                "Conducător auto": v.driver_id,
                "Traseu": v.route,
                "Viteză [km/h]": round(v.speed, 1),
                "RPM": round(v.rpm),
                "Consum [l/100 km]": round(v.fuel, 1),
                "Stil AI": v.prediction,
                "Isolation Forest": v.anomaly_label,
                "FRS": round(v.fleet_risk_score, 1),
                "Nivel risc": v.risk_level,
            })
        return pd.DataFrame(rows).sort_values("FRS", ascending=False).reset_index(drop=True)

    def history_frame(self, vehicle_id: str) -> pd.DataFrame:
        return pd.DataFrame(self.vehicles[vehicle_id].history)

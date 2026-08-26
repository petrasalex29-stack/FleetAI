from pathlib import Path
import numpy as np
from fleet_engine import FleetSimulator

HERE = Path(__file__).resolve().parent
sim = FleetSimulator(HERE, seed=42)

assert len(sim.vehicles) == 20
assert sim.elapsed_seconds == 0
assert len(sim.alerts) == 0

for v in sim.vehicles.values():
    assert 0 <= v.fleet_risk_score <= 100
    assert abs(sum(v.probabilities.values()) - 1.0) < 1e-8

# The simulation must change.
before_speed = sim.vehicles["V01"].speed
sim.step(1)
after_speed = sim.vehicles["V01"].speed
assert before_speed != after_speed
assert sim.elapsed_seconds == 1

# Reset must really clear runtime state.
sim.inject_anomaly("V01", 10)
assert sim.vehicles["V01"].anomaly_remaining == 10
assert len(sim.alerts) >= 1
sim.reset()
assert sim.elapsed_seconds == 0
assert len(sim.alerts) == 0
assert sim.vehicles["V01"].anomaly_remaining == 0

# Inject anomaly must have a visible and sustained physical effect.
v = sim.vehicles["V04"]
base_temp = v.coolant_temp
base_fuel = v.fuel
base_anomaly = v.anomaly_score
base_frs = v.fleet_risk_score

sim.inject_anomaly("V04", 10)
assert sim.vehicles["V04"].anomaly_remaining == 10

for _ in range(5):
    sim.step(1)

v2 = sim.vehicles["V04"]
assert v2.anomaly_remaining == 5
assert v2.coolant_temp > base_temp
assert v2.fuel > base_fuel
assert v2.anomaly_score >= base_anomaly
assert 0 <= v2.fleet_risk_score <= 100

# Actual sklearn predictions should stay numerically valid for all vehicles.
for v in sim.vehicles.values():
    assert v.prediction in {"Economic", "Normal", "Agresiv"}
    assert v.anomaly_label in {"Normal", "Anomalie"}
    assert np.isfinite(v.fleet_risk_score)
    assert np.isfinite(v.anomaly_score)

print("TOATE TESTELE AU TRECUT")
print("Vehicule:", len(sim.vehicles))
print("Resetare: OK")
print("Injectare anomalie: OK")
print("Random Forest real: OK")
print("Isolation Forest real: OK")
print("Fleet Risk Score 0-100: OK")

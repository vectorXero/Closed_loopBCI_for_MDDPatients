from tvb_brain import TVBBrain
from features import extract_band_power


brain = TVBBrain()

times, signals = brain.simulate(
    duration=1000.0
)

features = extract_band_power(
    times,
    signals
)

print ("Simulation samples:", len(times))

print ("Number of brain regions:", signals.shape[1])

print ("Theta power:", features[0])

print ("Alpha power:", features[1])

print ("Beta power:", features[2])
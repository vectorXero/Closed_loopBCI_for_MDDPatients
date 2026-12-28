import numpy as np

from tvb.simulator import simulator
from tvb.simulator.lab import (
    connectivity,
    coupling,
    integrators,
    models, 
    monitors
)


class TVBBrain:

    def __init__(self):

        self.connectome = (
            connectivity.Connectivity.from_file() #Loads TVB's default connectivity file
        )

        self.brain_model = models.Generic2dOscillator() #Defines the brain model

        self.brain_coupling = coupling.Linear(
            a=np.array([0.0154]) #Defines the coupling strength
        )

        self.integrator = integrators.HeunDeterministic( #Defines the integration method 
            dt=2 ** -6
        )

    def simulate(self, duration=1000.0):

        sim = simulator.Simulator(
            model=self.brain_model,
            connectivity=self.connectome,
            coupling=self.brain_coupling,
            integrator=self.integrator,
            monitors=(monitors.Raw(),)
        )

        sim.configure()

        times = []
        signals = []

        for output in sim(simulation_length=duration): #Runs simulation

            time, data = output[0]

            if time is not None and data is not None:

                times.append(float(time))
                
                signals.append(
                    data[0, 0, :, 0].copy()
                )
        times = np.array(times)

        signals = np.asarray(signals)

        return times, signals
    
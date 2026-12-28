import numpy as np #handles EEG feature arrays and mathematical operations
import gymnasium as gym #Provides an interface for rl environments
from gymnasium import spaces #Defines action and observation spaces


class BrainEnvironment(gym.Env): #Creates the custom envirnoment

    def __init__(self):

        super().__init__()

        self.action_space = spaces.Discrete(3)  # Define the 3 discrete actions: 0, 1, 2

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape= (3,),
            dtype=np.float32
        )

        self.max_sessions = 10  # Max amount of sessions

        self.session = 0  # Current session count

        self.state = np.array([0.5, 0.5, 0.5], dtype=np.float32)  
    def reset(self, seed=None, options=None): #Starts a new session, allowing reproducible randomness

        super().reset(seed=seed)

        self.session = 0

        self.state = np.array([0.5, 0.5, 0.5], dtype=np.float32)  

        return self.state.copy(), {}
    def step(self, action): #advances the environment by one step 

        if not self.action_space.contains(action):
            raise ValueError("Invalid action")

        changes = np.array([[-0.02, 0.01, 0.00], [0.01, -0.02, 0.01], [0.00, 0.01, -0.02]], dtype=np.float32)

        change = changes[action] #selects the response

        noise = self.np_random.normal(0, 0.005, size=3)

        self.state = np.clip(
            self.state + change + noise, 
                0.0, 
                1.0
        ) .astype(np.float32)

        self.session += 1

        reward = 0.0

        terminated = False

        truncated = self.session >= self.max_sessions #episiode ends when the max sessions is reached

        return (
            self.state.copy(),
            reward,
            terminated,
            truncated,
            {}
        )
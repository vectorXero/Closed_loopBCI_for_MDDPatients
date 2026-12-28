from environment import TVBEnvironment
from agent import PlanningAgent


env = TVBEnvironment()

agent = PlanningAgent

state, _= env.reset(seed=42)


for session in range(5):

    actin = agent.choose_action(state)

    next_state, reward, terminated, truncated, info = (
        env.step(action)
    )

    print(f"\nSimulation step {session + 1}")

    print("Selected condition:", action)

    print("Coupling:", info["coupling_condition"])

    print("Current features:", state)

    print("Next features:", next_state)

    state = next_state

    if terminated or truncated:
        break


    env.close()
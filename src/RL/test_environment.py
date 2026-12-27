from environment import BrainEnvironment


env = BrainEnvironment()

state, info = env.reset(seed=42)

print("Initial Brain State:", state)

for session in range (10):

    action = env.action_space.sample() #Randomly samples an action

    state, reward, terminated, truncated, info = (
        env.step(action)
    )

    print(
        f"Session {session + 1}:"
        f"Action={action}",
        f"State={state}"
    )

    if terminated or truncated:
        print("Episode ended.")
        break

env.close()
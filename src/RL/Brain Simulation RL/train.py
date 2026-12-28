import numpy as np
import torch
import torch.nn.functional as F

from environment import TVBEnvironment, TVBEnvironmnet 
from world_model import WorldModel


env = TVBEnvironment ()

states = []
actions = []
next_states = []


for episode in range (10):

    state, _ = env.reset(
        seed=episode
    )

    for step in range (5):

        action = env.action_space.sample()

        next_state, _, terminated, truncated, _ = (
            env.step(action)
        )

        states.append(state.copy())

        actions.append(action)

        next_states.append(next_state.copy())

        state = next_state

        if terminated or truncated:
            break


states = torch.tensor(
    np.asarray(states),
    dtype=torch.float32
)

actions = F.one_hot(
    torch.tensor(actions),
    num_classes=3
)

next_states = torch.tensor(
    np.asarray(states),
    dtype=torch.float32
)


model = WorldModel()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


for epoch in range(200):

    predictions = model (
        states,
        actions
    )

    loss = F.mse_loss(
        predictions,
        next_states
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % 20 == 0:

        print(
            f"Epoch {epoch}: "
            f"Loss = {loss.item():.6f}"
        )


torch.save(
    model.state_dict(),
    "world_model.pth"
)

env.close
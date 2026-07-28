# Q-Learning Maze Navigation (Simple Version)
import numpy as np
import random

# States(Rooms)
states = ["A", "B", "C", "Goal"]

# Actions
actions = ["Right", "Left"]

# Q -Table
Q = np.zeros((4, 2))

# Rewards
reward = {
    ("A", "Right"): 0,
    ("A", "Left"): -10,

    ("B", "Right"): 0,
    ("B", "Left"): 0,

    ("C", "Right"): 100,
    ("C", "Left"): 0
}

# Starting State
state = 0
print("Initial Q Table")
print(Q)

print("\nRobot Starts Learning...\n")
while state != 3:
    print("Current State: ", states[state])

    # Randomly choose an action
    action = random.choice(actions)
    print("Choosen Action: ", action)

    # Reward
    r = reward.get((states[state], action), -10)
    print("Reward: ", r)

    # Update Q-table
    if action == "Right":
        Q[state][0] = r
        if state < 3:
            state += 1
        else:
            Q[state][1] = r
            if state > 0:
                state -= 1
        print("\nUpdated Q Table")
        print(Q)
        print("------------------------------")

print("\nGoal Reached!")

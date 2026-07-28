# Reinforcement Learning - Reward and Penalty
# Robot Vaccum Cleaner Example

# Environment(House)
house = ["Dirty", "Dirty", "Dirty"]

# Robot starts at the middle room
position = 1

# Initial Score
score = 0

print("ROBOT VACCUM CLEANER")
print("------------------------------------")
print("Initial House: ", house)
print("Robot Position: ", position)

# Action performed by Robot
actions = ["left", "left", "right", "right", "right"]

# Execute each action
for action in actions:
    print("\nAction: ", action)

    # Move Left
    if action == "left":
        position -= 1
    
    # Move Right
    elif action == "right":
        position += 1

    # Check whether the robot hits the wall
    if position < 0 or position > 2:
        print("Robot hit the wall!")
        print("Penalty = -5")
        score -= 5

        # Bring robot back inside the house
        if position < 0:
            position = 0
        else:
            position = 2

    else:
        print("Robot is in Room: ", position)

        # Reward if room is dirty
        if house[position] == "Dirty":
            print("Room Cleaned!")
            house[position] = "Clean"
            score += 10
            print("Reward = +10")

        else: 
            print("Room already clean.")
            print("Reward = 0")
        print("Current Score = ", score)
        print("House = ", house)

print("\nFinal Score = ", score)

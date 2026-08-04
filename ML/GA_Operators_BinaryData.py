# Genetic Algorithm - Demonstration with Binary Data

# Phase 1: Initial Population
A1 = "000000"
A2 = "111111"
A3 = "101010"
A4 = "110011"

print("PHASE 1: INITIAL POPULATION")
print("A1 = ", A1)
print("A2 = ", A2)
print("A3 = ", A3)
print("A4 = ", A4)

# Phase 2: Fitness Function

# Fitness = Number of 1's in the Chromosomes
f1 = A1.count("1")
f2 = A2.count("1")
f3 = A3.count("1")
f4 = A4.count("1")

print("\nPHASE 2: FITNESS VALUES")
print("Fitness of A1 = ", f1)
print("Fitness of A2 = ", f2)
print("Fitness of A3 = ", f3)
print("Fitness of A4 = ", f4)

# Phase 3: Selection

# Select the two chromosomes with highest fitness
parent1 = A2    # Fitness = 6
parent2 = A4    # Fitness = 4

print("\nPHASE 3: SELECTION")
print("Selected Parent 1 = ", parent1)
print("Selected Parent 2 = ", parent2)

# Phase 4: Single Point CrossOver
point = 3
child1 = parent1[:point] + parent2[point:]
child2 = parent2[:point] + parent1[point:]

print("\nPHASE 4: CROSSOVER")
print("CrossOver Point = ", point)
print("Child 1 = ", child1)
print("Child 2 = ", child2)

# Phase 5: Mutation

# Flip One Bit (fixed position = 3)
position = 3
if child1[position] == "0":
    child1 = child1[:position] + "1" + child1[position+1:]
else:
    child1 = child1[:position] + "0" + child1[position+1:]

print("\nPHASE 5: MUTATION")
print("Bit flipped at Position = ", position)
print("Mutated Child = ", child1)

# Add Offspring to the population
print("\nNEW POPULATION")
print("A1 = ", A1)
print("A2 = ", A2)
print("A3 = ", A3)
print("A4 = ", A4)
print("A5 = ", child1)
print("A6 = ", child2)

# phase 6: Termination

print("\nPHASE 6: TERMINATION")
print("Genetic Algorithm Completed.")

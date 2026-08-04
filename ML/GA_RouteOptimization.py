# Genetic Algorithm - Route Optimization

#Step 1: Initial Population
C1 = ["A", "B", "C", "D", "A"]
C2 = ["A", "C", "B", "D", "A"]
C3 = ["A", "D", "C", "B", "A"]
C4 = ["A", "B", "D", "C", "A"]

print("INITIAL POPULATION")
print("C1 = ", C1)
print("C2 = ", C2)
print("C3 = ", C3)
print("C4 = ", C4)

#Step 2: Fitness Values
#(Smaller Distance is Better)
F1 = 20
F2 = 24
F3 = 30
F4 = 18

print("\nFITNESS VALUES")
print("C1 = ", F1, "km")
print("C2 = ", F2, "km")
print("C3 = ", F3, "km")
print("C4 = ", F4, "km")

# Step 3: Selection

if F4 < F1:
    Parent1 = C4
    Parent2 = C1
else:
    Parent1 = C1
    Parent2 = C4

print("\nSELECTED PARENTS")
print("Parent 1 = ", Parent1)
print("Parent 2 = ", Parent2)

# Step 4: CrossOver
#(After 2nd City)
Child1 = Parent1[:2] + Parent2[2:]
Child2 = Parent2[:2] + Parent1[2:]

print("\nAFTER CROSSOVER")
print("Child 1 = ", Child1)
print("Child 2 = ", Child2)

# Step 5: Mutation
# Swap B and D in Child1

temp = Child1[1]
Child1[1] = Child1[3]
Child1[3] = temp

print("\nAFTER MUTATION")
print("Mutated Child = ", Child1)

# Final Population

print("\nNEW POPULATION")
print("C1 = ", C1)
print("C2 = ", C2)
print("C3 = ", C3)
print("C4 = ", C4)
print("C5 = ", Child1)
print("C6 = ", Child2)

print("\nGenetic Algorithm Completed.")

#Starting EEG features 
brain_state = [12.5, 8.2, 5.7]

# A hypothetical change in EEG features
change = [0.5, 0.3, 0.1]

#Calculate the next state
next_state = []

for i in range(3):
    new_value = brain_state[i] / change[i]
    next_state.append(new_value)

print("Original Brain State:", brain_state)
print("Next Brain State:", next_state)
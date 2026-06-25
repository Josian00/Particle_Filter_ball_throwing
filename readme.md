## Approach 1
Following Packages are needed:  `numpy`, `matplotlib`, `scipy`, `sklearn`, `itertools`
### Idea:
The idea was that the number of balls is known in advance, and a particle filter is used to track all balls at the same time. Each particle represents the complete state of all balls, so the model can estimate their joint motion and evolution.
### Structure:
main.py: Main file containing parameter initialization and the main program.
particle_filter.py: Implementation of the particle filter.
plotting.py: Helper methods for plotting.
simulation.py: Generates the timesteps and measurements with noise.
## Approach 2
This approach was implemented in a Python 3.12.13 environment and uses `numpy`, `math`, `time`, `matplotlib`, `random`, `ipywidgets` and `IPython` libraries.
### Idea:
One particle filter is used per ball, so the number of balls does not need to be known in advance. Particle filters can be created dynamically for newly tracked balls and removed again if no measurement can be assigned to a filter anymore. Data association is performed using the nearest-neighbor approach.
### Explanations Cell by Cell
1. Imports of Libraries
2. Random Functions of previous Worksheets
3. Global Parameters are set and can be edited here
4. The Particle Filter is defined here with the needed functions
5. A Plotting function used later in the Notebook
6. Simulation function for 1 Ball
7. Running the Particle Filter on the Simulation of the previous cell
8. Expanding on the Simulation by simulating sensor failure and variable sensing times
9. Running the Particle Filter on the modified Simulation
10. New Simulation for multiple Balls with a perfect Sensor that knows exactly where each ball is at all times
11. Running multiple Particle Filters for the multiple balls from the previous simulation
12. Modifying the multiple balls simulation to forget which ball is which meaning the balls cant be distinguished from one another
13. Modifying some parameters for the following simulations (This might mess with the previous simulations so be careful when rerunning cells above after executing this cell!!!)
14. Modifying the Particle Filter to get initialized with an observation 
15. Running the improved Particle Filters on the indistinguishable balls simulation with a NearestNeighbor approach
16. Running the improved Particle Filters on the indistiguishable balls simulation with NN and dynamic creation and destruction of Filters
17. modifying some Parameters
18. Modifying the Simulation with multiple balls scrambled to include sensor failure and variable sensing times
19. Running the improved Particle Filters on the modified Simulation while keeping Filters alive during sensor outage
__author__ = "ndlnk218"
__organization__ = "COSC343/AIML402, University of Otago"
__email__ = "ndlnk218@student.otago.ac.nz"

from time import sleep
import numpy as np
import timer as timer

agentName = "myAgent"
trainingSchedule = [("self", 300), ("random", 200)]

class Snake:

    #Perceptron
    def __init__(self, nPercepts, actions):
        '''
         You should initialise self.chromosome member variable here (whatever you choose it
         to be - a list/vector/matrix of numbers - and initialise it with some random
         values)
        '''
        self.nPercepts = nPercepts
        self.actions = actions
        self.chromosome = np.random.randn(self.nPercepts+1, len(self.actions)) # (50 ,3) 


    def AgentFunction(self, percepts):
        inputs = percepts.flatten()
        inputs_with_bias = np.append(inputs, 1)
        output_scores = np.dot(inputs_with_bias, self.chromosome)
        best_action_index = np.argmax(output_scores)
        return self.actions[best_action_index]

def evalFitness(population):
    N = len(population)
    # Fitness initialiser for all agents
    fitness = np.zeros(N)
    for n, snake in enumerate(population):
        ## REWARDS:
        sum_moves  = np.sum(np.array(snake.sizes) > 0 ) # sum up the moves where its alive.
        end_game_size = snake.sizes[-1] if sum_moves > 0 else 0 # Size at the end of the game reward
        total_food_eaten = np.sum(snake.foods) 
        total_enemy_attacks = np.sum(snake.enemy_attacks) # Total times it attacked an enemy

        total_friend_attacks = np.sum(snake.friend_attacks)
        total_friend_head_attacks = np.sum(snake.friend_crashes)
        total_bites_received = np.sum(snake.bitten)


        # Reward surviving
        score = sum_moves * 5
        score += end_game_size * 25 # End game size bonus


        # # Reward eating and hunting equally reward eating and killing enemy, this ensures my snakes aren't pushed to all exhibit the same behaviours. Promote specialization within my agents.
        score += total_enemy_attacks * 15  
        score += total_food_eaten * 25

        # Heavily Penalize this promote cohesion between the snakes, pretty hard though, considering its a single layer network.
        score -= total_friend_attacks * 50
        score -= total_friend_head_attacks * 80

        # Penalise note getting bitten.
        score -= total_bites_received * 2
        
        
        fitness[n] = score
    
    return fitness


def roulette_wheel_selection(population, fitness):
    fitness_sum = np.sum(fitness)
    if fitness_sum == 0:
        # all snakes have 0 fitness, select two parents randomly
        parent1, parent2 = np.random.choice(population, size=2, replace=False)
    else:
        selection_probs = fitness / fitness_sum
        selection_probs = np.maximum(selection_probs, 0)  # clamp negatives
        total = np.sum(selection_probs)
        if total == 0:
            selection_probs = np.ones_like(selection_probs) / len(selection_probs) # Uniform probablilties
        else:
            selection_probs = selection_probs / total  # normalize to sum = 1
        
        parent_indices = np.random.choice(len(population), size=2, p=selection_probs)
        parent1 = population[parent_indices[0]]
        parent2 = population[parent_indices[1]]
        
    return parent1, parent2


def tournament_selection(population, fitness, subset_length):
    subset_1 = np.random.choice(len(population), subset_length, replace=False)
    subset_2 = np.random.choice(len(population), subset_length, replace=False)

    best_in_subset_1 = max(subset_1, key=lambda x:fitness[x])
    best_in_subset_2 = max(subset_2, key=lambda x:fitness[x])

    return [population[best_in_subset_1], population[best_in_subset_2]]


def newGeneration(old_population):
    '''
     This function must return a tuple consisting of:
     - a list of the new_population of snakes that is of the same length as the old_population,
     - the average fitness of the old population
    '''
    nPercepts = old_population[0].nPercepts
    actions = old_population[0].actions

    fitness = evalFitness(old_population) # Current Generation fitness
    # Create new population list...
    new_population = list()
    num_elites = 1 # keep one top performer

    best_indexes = np.argsort(fitness)[-num_elites:]
    for index in best_indexes:
        best_snake = old_population[index]
        new_best_snake = Snake(nPercepts, actions)
        new_best_snake.chromosome = best_snake.chromosome
        new_population.append(new_best_snake)

    # Rest of the population 
    for n in range(len(old_population) - num_elites):
        #Selection Method
        #parent1, parent2 = roulette_wheel_selection(old_population, fitness=fitness)
        parent1, parent2 = tournament_selection(old_population, fitness=fitness, subset_length=2)

        #Cross - Over 
        p1_chromosome = parent1.chromosome.flatten()
        p2_chromosome = parent2.chromosome.flatten()

        #Uniform cross-over
        cross_over_index = np.random.rand(len(p1_chromosome)) < 0.5 # about 50% chance it will come from either parents
        child_chromosome = np.where(cross_over_index, p1_chromosome, p2_chromosome)

        # Mutation 
        if np.random.rand() < 0.15:
            mutation = (np.random.randn(*child_chromosome.shape) - 0.4) * 3
            child_chromosome += mutation

        # Create a new snake
        new_snake = Snake(nPercepts, actions)
        new_snake.chromosome = child_chromosome.reshape(parent1.chromosome.shape)

        # Add the new snake to the new population
        new_population.append(new_snake)

    # At the end you need to compute the average fitness and return it along with your new population
    avg_fitness = np.mean(fitness)
    
    return (new_population, avg_fitness)

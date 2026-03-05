# Snakes Assignment: The Simple 3-Step Plan  

This is all you need to do. Focus on one step at a time.  

---

## Step 1: Build the Snake's Brain 🧠  

**Goal:** Make one snake that can make a decision.  

**What to do:**  
You will code this inside the **Snake class** in `my_agent.py`.  
This is a direct copy of the **Perceptron logic from Lab 6**.  

- **`__init__` (Create the brain's structure):**  
  - Your snake's "DNA," `self.chromosome`, is its brain.  
  - It’s a table of numbers (**weights**).  
  - Make it a `(50, 3)` NumPy array:  
    - `49` for what it sees,  
    - `1` for bias,  
    - `3` for the possible actions.  

- **`AgentFunction` (Make a decision):**  
  - This is the **Perceptron's `predict` method**.  
  - **Process:**  
    1. Take the percepts.  
    2. Flatten them.  
    3. Add a `1` for bias.  
    4. Do a **dot product** with `self.chromosome`.  
    5. Use **argmax** to pick the action with the highest score.  

---

## Step 2: Build the "Breeder" to Evolve Brains 🧬  

**Goal:** Take a population of snakes and create a new, better generation.  

**What to do:**  
You will code this inside the **`newGeneration` function**.  
This is a direct copy of the **Genetic Algorithm from the 8-Queens Lab 4**.  

- **Select Parents:**  
  Use **Tournament Selection**. It’s reliable and you’ve already done it.  

- **Breed (Crossover):**  
  Mix the chromosome (the brain) of two parents to create a child’s brain.  

- **Mutate:**  
  Apply a tiny, random change to the child’s brain to keep things from getting stuck.  

- **Elitism (Crucial Tip):**  
  Always copy the **single best snake** from the old generation directly into the new one.  
  This ensures you never lose progress.  

---

## Step 3: Create the Scorecard (The Fitness Function)  

**Goal:** Tell the "Breeder" which snake brains are good and which are bad.  
This is the most important part.  

**What to do:**  
You will code this inside the **`evalFitness` function**.  
A good fitness function is a simple formula:  

- **Good things:**  
  Reward eating food, surviving for a long time, and attacking enemies.  

- **Bad things:**  
  Punish crashing into other snakes or getting bitten.  

**Start with this formula:**  
*(to be filled in based on your assignment requirements)* 
## Exploring Evolutionary Algorithms

This repository contains my **final-year AI machine learning project**. The assignment focused on **evolutionary algorithms** and involved implementing either a **single-layer perceptron** or a **multi-layer perceptron (neural network)**.

The approach:

1. **Population Initialization** – Generate `n` perceptrons with random weightings.  
2. **Evaluation** – Assess each candidate using a **fitness function**.  
3. **Selection & Evolution** – Apply **natural selection** to:
   - Maintain **population diversity**  
   - Guide candidate solutions toward the **most optimal configuration**

The goal was to explore how evolutionary principles can be applied to neural networks and how diversity and selection pressures affect learning performance.

Core learning outcomes here was:
1. Maintaining **population diversity** is crucial, even if counter-intuitive, to prevent premature convergence on sub-optimal solutions.  
2. Iteratively analyzing model performance is imperative when training ML models. In this project, this involved adjusting **selection pressure** and the **fitness function** parameters and observing their impact on the population's evolution.


### Tech Stack

![Python](https://img.shields.io/badge/Python-1E1E1E?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)

### Read full written report.
[View Full Report](cosc343report/COSC343_Assignment_2_report.pdf)
"""
Double-Digest Restriction Mapping with a Genetic Algorithm
Based on the Python lab shown in the user's Bioinformatics Analysis PDF
(printed pages 28–32).

Run:
    python restriction_mapping_ga.py

The script uses a genetic algorithm to search for four internal restriction
sites on a 300 bp DNA molecule, using the observed fragment lengths from the
lab as the target.
"""

import random
from statistics import mean
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# 1. Experimental data and genetic algorithm parameters
# ---------------------------------------------------------------------------

DNA_LENGTH = 300
OBSERVED_FRAGMENTS = sorted([45, 45, 60, 65, 85])

NUM_FRAGMENTS = len(OBSERVED_FRAGMENTS)
NUM_INTERNAL_SITES = NUM_FRAGMENTS - 1

POP_SIZE = 50
GENERATIONS = 500
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
ELITE_SIZE = 2


# ---------------------------------------------------------------------------
# 2. Chromosome and population generation
# ---------------------------------------------------------------------------

def generate_chromosome():
    """Generate a chromosome containing unique internal restriction sites."""
    return sorted(
        random.sample(range(1, DNA_LENGTH), NUM_INTERNAL_SITES)
    )


def generate_population():
    """Generate the initial population."""
    return [
        generate_chromosome()
        for _ in range(POP_SIZE)
    ]


def calculate_fragments(chromosome):
    """Convert restriction-site positions into fragment lengths."""
    positions = [0] + sorted(chromosome) + [DNA_LENGTH]

    fragments = [
        positions[i + 1] - positions[i]
        for i in range(len(positions) - 1)
    ]

    return sorted(fragments)


# ---------------------------------------------------------------------------
# 3. Chromosome repair, crossover, and mutation
# ---------------------------------------------------------------------------

def repair_chromosome(chromosome):
    """
    Remove invalid/duplicate positions and add random positions if needed.

    A valid chromosome has exactly NUM_INTERNAL_SITES unique positions
    strictly between 0 and DNA_LENGTH.
    """
    chromosome = sorted({
        position
        for position in chromosome
        if 0 < position < DNA_LENGTH
    })

    available = [
        position
        for position in range(1, DNA_LENGTH)
        if position not in chromosome
    ]

    missing = NUM_INTERNAL_SITES - len(chromosome)

    if missing > 0:
        chromosome.extend(random.sample(available, missing))

    return sorted(chromosome[:NUM_INTERNAL_SITES])


def crossover(parent1, parent2):
    """Perform single-point crossover and repair both resulting children."""
    if random.random() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()

    point = random.randint(1, NUM_INTERNAL_SITES - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return (
        repair_chromosome(child1),
        repair_chromosome(child2),
    )


def mutate(chromosome):
    """Replace one restriction site with an unused valid position."""
    chromosome = chromosome.copy()

    if random.random() < MUTATION_RATE:
        index = random.randrange(NUM_INTERNAL_SITES)
        used = set(chromosome)

        available = [
            position
            for position in range(1, DNA_LENGTH)
            if position not in used
        ]

        chromosome[index] = random.choice(available)

    return sorted(chromosome)


# ---------------------------------------------------------------------------
# 4. Fitness and parent selection
# ---------------------------------------------------------------------------

def calculate_error(chromosome):
    """Sum absolute differences between observed and predicted fragments."""
    predicted = calculate_fragments(chromosome)

    return sum(
        abs(observed - predicted_size)
        for observed, predicted_size
        in zip(OBSERVED_FRAGMENTS, predicted)
    )


def fitness(chromosome):
    """Higher fitness corresponds to a lower fragment-length error."""
    return 1 / (1 + calculate_error(chromosome))


def tournament_selection(population):
    """Select the fittest chromosome from a random tournament."""
    contestants = random.sample(population, TOURNAMENT_SIZE)

    return max(contestants, key=fitness)


# ---------------------------------------------------------------------------
# 5. Create the next generation
# ---------------------------------------------------------------------------

def get_elites(population):
    """Return copies of the best ELITE_SIZE chromosomes."""
    return [
        individual.copy()
        for individual in sorted(
            population,
            key=fitness,
            reverse=True
        )[:ELITE_SIZE]
    ]


def create_new_population(population):
    """Build a new population using elitism, selection, crossover, mutation."""
    new_population = get_elites(population)

    while len(new_population) < POP_SIZE:
        parent1 = tournament_selection(population)
        parent2 = tournament_selection(population)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutate(child1)
        child2 = mutate(child2)

        new_population.append(child1)

        if len(new_population) < POP_SIZE:
            new_population.append(child2)

    return new_population


# ---------------------------------------------------------------------------
# 6. Genetic algorithm
# ---------------------------------------------------------------------------

def genetic_algorithm(seed=None):
    """Run the genetic algorithm and return its best solution and histories."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    population = generate_population()

    best_history = []
    error_history = []

    for _ in range(GENERATIONS):
        best = min(population, key=calculate_error)

        best_history.append(fitness(best))
        error_history.append(calculate_error(best))

        population = create_new_population(population)

    # Check the final population as well.
    best = min(population, key=calculate_error)
    best_history.append(fitness(best))
    error_history.append(calculate_error(best))

    return best, best_history, error_history


# ---------------------------------------------------------------------------
# 7. Run once, print results, and plot convergence
# ---------------------------------------------------------------------------

def main():
    print(f"DNA length: {DNA_LENGTH} bp")
    print(f"Observed fragments: {OBSERVED_FRAGMENTS}")
    print(f"Number of fragments: {NUM_FRAGMENTS}")
    print(f"Number of internal sites: {NUM_INTERNAL_SITES}")
    print(f"Total observed fragment length: {sum(OBSERVED_FRAGMENTS)} bp")

    best_solution, best_history, error_history = genetic_algorithm(seed=42)
    predicted_fragments = calculate_fragments(best_solution)
    final_error = calculate_error(best_solution)

    print("\nGenetic algorithm result")
    print(f"Best chromosome (restriction sites): {best_solution}")
    print(f"Predicted fragments: {predicted_fragments}")
    print(f"Observed fragments:  {OBSERVED_FRAGMENTS}")
    print(f"Final absolute error: {final_error} bp")

    plt.figure(figsize=(9, 5))
    plt.plot(
        range(len(error_history)),
        error_history,
        label="Best absolute fragment-length error"
    )
    plt.xlabel("Generation")
    plt.ylabel("Best absolute fragment-length error (bp)")
    plt.title("Genetic Algorithm Convergence")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("convergence_plot.png", dpi=300)
    plt.show()


# ---------------------------------------------------------------------------
# 8. Mutation-rate experiment (10 independent runs per rate)
# ---------------------------------------------------------------------------

def mutation_rate_experiment():
    """
    Compare mutation rates 0.01, 0.10, and 0.30.

    For each rate, run the algorithm with ten seeds and report the mean and
    best final error. The original lab page describes this comparison.
    """
    global MUTATION_RATE

    mutation_rates = [0.01, 0.10, 0.30]
    original_rate = MUTATION_RATE
    results = []

    try:
        for rate in mutation_rates:
            MUTATION_RATE = rate
            final_errors = []
            generations_to_solution = []

            for seed in range(10):
                _, _, error_history = genetic_algorithm(seed=seed)
                final_errors.append(error_history[-1])

                zero_generation = next(
                    (
                        generation
                        for generation, error in enumerate(error_history)
                        if error == 0
                    ),
                    None
                )
                generations_to_solution.append(zero_generation)

            successful_runs = [
                generation
                for generation in generations_to_solution
                if generation is not None
            ]

            results.append({
                "mutation_rate": rate,
                "mean_final_error": mean(final_errors),
                "best_final_error": min(final_errors),
                "runs_reaching_zero_error": len(successful_runs),
                "mean_generation_to_zero": (
                    mean(successful_runs) if successful_runs else None
                ),
            })

    finally:
        MUTATION_RATE = original_rate

    print("\nMutation-rate comparison (10 runs per rate)")
    for result in results:
        print(result)

    return results


if __name__ == "__main__":
    main()

    # Uncomment the next line to run the mutation-rate experiment.
    # mutation_rate_experiment()

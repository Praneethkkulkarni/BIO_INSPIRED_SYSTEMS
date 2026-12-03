"""
Gene Expression Algorithm (GEA) for Machine Learning
Task: classify wines into 3 grape varieties (cultivars) by evolving formulas.
"""
import random
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
random.seed(SEED)

# ---------- Step 1: Define the problem ----------
# Find 3 formulas (one score per wine class); the highest score wins.
data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.25, random_state=SEED, stratify=data.target)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

# ---------- Step 2: Initialize parameters ----------
POP_SIZE = 150
GENERATIONS = 80
N_GENES = 3               # one gene per wine class
HEAD = 7                  # head length
TAIL = HEAD + 1           # tail = head * (max_arity - 1) + 1
GENE_LEN = HEAD + TAIL
MUTATION_RATE = 0.04      # per symbol
CROSSOVER_RATE = 0.8
TOURNAMENT = 3
ELITES = 2
PENALTY = 0.0005          # favours shorter formulas

FUNCTIONS = {             # name: (number of arguments, operation)
    "+": (2, np.add),
    "-": (2, np.subtract),
    "*": (2, np.multiply),
    "/": (2, lambda a, b: a / np.where(np.abs(b) < 1e-3, 1.0, b)),
    "neg": (1, np.negative),
}
TERMINALS = list(range(X_train.shape[1])) + [-1.0, 0.5, 1.0, 2.0]
# int = feature index, float = constant


def random_symbol(position):
    """Head may hold functions or terminals; tail holds terminals only."""
    if position < HEAD and random.random() < 0.5:
        return random.choice(list(FUNCTIONS))
    return random.choice(TERMINALS)


# ---------- Step 3: Initialize population ----------
def random_chromosome():
    return [random_symbol(i % GENE_LEN) for i in range(N_GENES * GENE_LEN)]


# ---------- Step 8: Gene expression (genotype -> expression tree) ----------
def express_gene(gene):
    """Read the gene level by level (Karva notation) and build a tree."""
    root = [gene[0], []]
    queue, next_pos = [root], 1
    for node in queue:                      # queue grows while we loop
        symbol = node[0]
        arity = FUNCTIONS[symbol][0] if isinstance(symbol, str) else 0
        for _ in range(arity):
            child = [gene[next_pos], []]
            next_pos += 1
            node[1].append(child)
            queue.append(child)
    return root, len(queue)                 # tree, number of symbols used


def evaluate_tree(node, X):
    symbol, children = node
    if isinstance(symbol, str):
        return FUNCTIONS[symbol][1](*(evaluate_tree(c, X) for c in children))
    if isinstance(symbol, int):
        return X[:, symbol]
    return np.full(len(X), symbol)


def express(chromosome, X):
    scores, size = [], 0
    for g in range(N_GENES):
        tree, used = express_gene(chromosome[g * GENE_LEN:(g + 1) * GENE_LEN])
        scores.append(evaluate_tree(tree, X))
        size += used
    return np.column_stack(scores), size


def predict(chromosome, X):
    return np.argmax(express(chromosome, X)[0], axis=1)


# ---------- Step 4: Evaluate fitness ----------
def fitness(chromosome):
    output, size = express(chromosome, X_train)
    output = np.clip(output, -30, 30)
    prob = np.exp(output) / np.exp(output).sum(axis=1, keepdims=True)   # softmax
    loss = -np.mean(np.log(prob[np.arange(len(y_train)), y_train] + 1e-7))
    return 1 / (1 + loss) - PENALTY * size


# ---------- Step 5: Selection ----------
def select(population, scores):
    contenders = random.sample(range(len(population)), TOURNAMENT)
    return population[max(contenders, key=lambda i: scores[i])]


# ---------- Step 6: Crossover ----------
def crossover(p1, p2):
    if random.random() > CROSSOVER_RATE:
        return p1[:], p2[:]
    if random.random() < 0.5:               # two-point crossover
        a, b = sorted(random.sample(range(len(p1)), 2))
    else:                                   # whole-gene crossover
        a = random.randrange(N_GENES) * GENE_LEN
        b = a + GENE_LEN
    return p1[:a] + p2[a:b] + p1[b:], p2[:a] + p1[a:b] + p2[b:]


# ---------- Step 7: Mutation ----------
def mutate(chromosome):
    child = [random_symbol(i % GENE_LEN) if random.random() < MUTATION_RATE else s
             for i, s in enumerate(chromosome)]
    if random.random() < 0.1:               # IS transposition (head stays valid)
        g = random.randrange(N_GENES) * GENE_LEN
        start, length = random.randrange(len(child) - 3), random.randint(1, 3)
        segment = child[start:start + length]
        pos = random.randint(1, HEAD - 1)
        head = child[g:g + HEAD]
        child[g:g + HEAD] = (head[:pos] + segment + head[pos:])[:HEAD]
    return child


def formula(node):
    symbol, children = node
    if symbol == "neg":
        return f"(-{formula(children[0])})"
    if isinstance(symbol, str):
        return f"({formula(children[0])} {symbol} {formula(children[1])})"
    if isinstance(symbol, int):
        return f"[{data.feature_names[symbol]}]"
    return str(symbol)


# ---------- Step 9: Iterate ----------
def run():
    population = [random_chromosome() for _ in range(POP_SIZE)]
    best, best_score = None, -np.inf

    for gen in range(1, GENERATIONS + 1):
        scores = [fitness(c) for c in population]
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_score:
            best, best_score = population[order[0]][:], scores[order[0]]

        if gen == 1 or gen % 10 == 0:
            acc = np.mean(predict(best, X_train) == y_train)
            print(f"Generation {gen:3d} | fitness {best_score:.4f} | train accuracy {acc:.2%}")

        new_population = [population[i][:] for i in order[:ELITES]]
        while len(new_population) < POP_SIZE:
            c1, c2 = crossover(select(population, scores), select(population, scores))
            new_population += [mutate(c1), mutate(c2)]
        population = new_population[:POP_SIZE]
    return best


# ---------- Step 10: Output the best solution ----------
if __name__ == "__main__":
    best = run()
    pred = predict(best, X_test)

    print("\nBest formulas (features are standardised):")
    for g, name in enumerate(data.target_names):
        tree = express_gene(best[g * GENE_LEN:(g + 1) * GENE_LEN])[0]
        print(f"{name} = {formula(tree)}")
    print("Rule: the class with the highest score is the prediction")

    print(f"\nTest accuracy: {np.mean(pred == y_test):.2%}")
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(" " * 10 + "".join(f"{n:>9}" for n in data.target_names))
    for actual, name in enumerate(data.target_names):
        row = [int(np.sum((y_test == actual) & (pred == p))) for p in range(3)]
        print(f"{name:<10}" + "".join(f"{v:>9}" for v in row))

import tkinter as tk
from tkinter import ttk, messagebox
import random

# ============================================================
# EV CHARGING OPTIMIZATION USING PARTICLE SWARM OPTIMIZATION
# ============================================================

# 6 time slots: 6 PM to 11 PM
TIME_SLOTS = ["6 PM", "7 PM", "8 PM", "9 PM", "10 PM", "11 PM"]
PRICES = [10, 12, 15, 8, 6, 5]  # ₹/kWh

NUM_EVS = 3
MAX_POWER = 10  # kW per EV per hour

# PSO parameters
NUM_PARTICLES = 35
ITERATIONS = 120
W = 0.7
C1 = 1.5
C2 = 1.5


def make_schedule():
    """Create a random valid charging schedule."""
    schedule = []

    requirements = [20, 15, 25]

    for required in requirements:
        values = [random.random() for _ in TIME_SLOTS]

        # Convert random values into charging amounts that sum to required.
        total = sum(values)
        values = [x / total * required for x in values]

        # Keep values within the maximum hourly charging power.
        # If necessary, redistribute the remaining energy.
        values = limit_schedule(values, required)

        schedule.append(values)

    return schedule


def limit_schedule(values, required):
    """Keep each hour <= MAX_POWER while preserving required energy."""
    values = [max(0, min(MAX_POWER, x)) for x in values]

    for _ in range(20):
        difference = required - sum(values)

        if abs(difference) < 0.00001:
            break

        if difference > 0:
            available = [i for i, x in enumerate(values) if x < MAX_POWER - 0.00001]
            if not available:
                break

            add = difference / len(available)
            for i in available:
                values[i] = min(MAX_POWER, values[i] + add)

        else:
            available = [i for i, x in enumerate(values) if x > 0.00001]
            if not available:
                break

            remove = (-difference) / len(available)
            for i in available:
                values[i] = max(0, values[i] - remove)

    return values


def fitness(schedule):
    """Lower cost = better solution."""
    cost = 0

    for ev in range(NUM_EVS):
        for hour in range(len(TIME_SLOTS)):
            cost += schedule[ev][hour] * PRICES[hour]

    # Small penalty for violating energy requirements
    requirements = [20, 15, 25]

    for ev in range(NUM_EVS):
        supplied = sum(schedule[ev])
        if supplied < requirements[ev]:
            cost += (requirements[ev] - supplied) * 1000

    return cost


def optimize():
    """Run Particle Swarm Optimization."""
    particles = [make_schedule() for _ in range(NUM_PARTICLES)]

    velocities = []
    for _ in range(NUM_PARTICLES):
        velocity = []
        for _ in range(NUM_EVS):
            velocity.append([random.uniform(-1, 1) for _ in TIME_SLOTS])
        velocities.append(velocity)

    pbest = [[row[:] for row in particle] for particle in particles]
    pbest_scores = [fitness(p) for p in pbest]

    best_index = pbest_scores.index(min(pbest_scores))
    gbest = [row[:] for row in pbest[best_index]]
    gbest_score = pbest_scores[best_index]

    history = [gbest_score]

    for _ in range(ITERATIONS):
        for p in range(NUM_PARTICLES):

            for ev in range(NUM_EVS):
                for hour in range(len(TIME_SLOTS)):

                    r1 = random.random()
                    r2 = random.random()

                    velocities[p][ev][hour] = (
                        W * velocities[p][ev][hour]
                        + C1 * r1 *
                        (pbest[p][ev][hour] - particles[p][ev][hour])
                        + C2 * r2 *
                        (gbest[ev][hour] - particles[p][ev][hour])
                    )

                    particles[p][ev][hour] += velocities[p][ev][hour]

                # Project this EV's schedule back into a valid schedule
                required = [20, 15, 25][ev]
                particles[p][ev] = limit_schedule(
                    particles[p][ev], required
                )

            score = fitness(particles[p])

            if score < pbest_scores[p]:
                pbest[p] = [row[:] for row in particles[p]]
                pbest_scores[p] = score

            if score < gbest_score:
                gbest = [row[:] for row in particles[p]]
                gbest_score = score

        history.append(gbest_score)

    return gbest, gbest_score, history


# ============================================================
# GUI
# ============================================================

root = tk.Tk()
root.title("EV Charging Optimizer • Particle Swarm Optimization")
root.geometry("1050x700")
root.minsize(950, 620)
root.configure(bg="#111827")

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TButton",
    font=("Segoe UI", 11, "bold"),
    padding=10
)

style.configure(
    "Treeview",
    background="#1f2937",
    foreground="white",
    fieldbackground="#1f2937",
    rowheight=35,
    font=("Segoe UI", 10)
)

style.configure(
    "Treeview.Heading",
    font=("Segoe UI", 10, "bold"),
    padding=8
)

style.map(
    "Treeview",
    background=[("selected", "#2563eb")]
)

# Header
header = tk.Frame(root, bg="#111827")
header.pack(fill="x", padx=30, pady=(25, 10))

title = tk.Label(
    header,
    text="⚡ EV CHARGING OPTIMIZER",
    font=("Segoe UI", 25, "bold"),
    fg="#f9fafb",
    bg="#111827"
)
title.pack(anchor="w")

subtitle = tk.Label(
    header,
    text="Particle Swarm Optimization • Find the cheapest charging schedule",
    font=("Segoe UI", 11),
    fg="#9ca3af",
    bg="#111827"
)
subtitle.pack(anchor="w", pady=(4, 0))

# Information cards
cards = tk.Frame(root, bg="#111827")
cards.pack(fill="x", padx=30, pady=15)

card_data = [
    ("EVs", "3"),
    ("Particles", str(NUM_PARTICLES)),
    ("Iterations", str(ITERATIONS)),
    ("Max Power", "10 kW"),
]

for label, value in card_data:
    frame = tk.Frame(cards, bg="#1f2937", width=220, height=75)
    frame.pack(side="left", fill="x", expand=True, padx=5)
    frame.pack_propagate(False)

    tk.Label(
        frame,
        text=label,
        font=("Segoe UI", 9),
        fg="#9ca3af",
        bg="#1f2937"
    ).pack(pady=(10, 0))

    tk.Label(
        frame,
        text=value,
        font=("Segoe UI", 16, "bold"),
        fg="#f9fafb",
        bg="#1f2937"
    ).pack()

# Price panel
price_frame = tk.Frame(root, bg="#1f2937")
price_frame.pack(fill="x", padx=30, pady=5)

tk.Label(
    price_frame,
    text="Electricity Price",
    font=("Segoe UI", 11, "bold"),
    fg="#f9fafb",
    bg="#1f2937"
).pack(anchor="w", padx=15, pady=(10, 5))

price_text = "    ".join(
    f"{t}: ₹{p}" for t, p in zip(TIME_SLOTS, PRICES)
)

tk.Label(
    price_frame,
    text=price_text + " / kWh",
    font=("Consolas", 10),
    fg="#d1d5db",
    bg="#1f2937"
).pack(anchor="w", padx=15, pady=(0, 12))

# Result area
result_frame = tk.Frame(root, bg="#111827")
result_frame.pack(fill="both", expand=True, padx=30, pady=10)

tree = ttk.Treeview(
    result_frame,
    columns=("ev", *TIME_SLOTS, "total", "required"),
    show="headings"
)

tree.heading("ev", text="Vehicle")
tree.column("ev", width=90, anchor="center")

for slot in TIME_SLOTS:
    tree.heading(slot, text=slot)
    tree.column(slot, width=105, anchor="center")

tree.heading("total", text="Total kWh")
tree.column("total", width=105, anchor="center")

tree.heading("required", text="Required")
tree.column("required", width=105, anchor="center")

tree.pack(fill="both", expand=True)

# Bottom area
bottom = tk.Frame(root, bg="#111827")
bottom.pack(fill="x", padx=30, pady=(5, 25))

cost_label = tk.Label(
    bottom,
    text="Press OPTIMIZE to find the best schedule",
    font=("Segoe UI", 13, "bold"),
    fg="#fbbf24",
    bg="#111827"
)
cost_label.pack(side="left")

status_label = tk.Label(
    bottom,
    text="Ready",
    font=("Segoe UI", 10),
    fg="#9ca3af",
    bg="#111827"
)
status_label.pack(side="left", padx=20)


def show_result(schedule, cost):
    for item in tree.get_children():
        tree.delete(item)

    requirements = [20, 15, 25]

    for ev in range(NUM_EVS):
        row = [f"EV {ev + 1}"]

        for value in schedule[ev]:
            row.append(f"{value:.2f}")

        row.append(f"{sum(schedule[ev]):.2f}")
        row.append(f"{requirements[ev]}")

        tree.insert("", "end", values=row)

    cost_label.config(
        text=f"💰 Optimized Charging Cost: ₹{cost:.2f}",
        fg="#34d399"
    )


def run_optimization():
    status_label.config(text="PSO is searching...")
    root.update()

    schedule, cost, history = optimize()

    show_result(schedule, cost)

    status_label.config(
        text=f"Completed {ITERATIONS} iterations"
    )


button = tk.Button(
    bottom,
    text="⚡ OPTIMIZE",
    command=run_optimization,
    font=("Segoe UI", 12, "bold"),
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    relief="flat",
    padx=25,
    pady=10,
    cursor="hand2"
)
button.pack(side="right")

root.mainloop()

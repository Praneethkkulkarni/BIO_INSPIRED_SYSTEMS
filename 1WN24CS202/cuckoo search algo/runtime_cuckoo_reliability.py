"""
Runtime software reliability with Cuckoo Search (CS).

Idea: while the application runs, failures are logged. Every few new failures
we re-fit a Goel-Okumoto (GO) model  m(t) = a * (1 - exp(-b * t))
using cuckoo search (warm-started from the previous best), then report:
  - estimated remaining faults
  - current failure intensity
  - probability of running the next `window` hours without failure

Only needs numpy:  pip install numpy
"""
import math
import numpy as np

rng = np.random.default_rng(42)


# ---------- 1. Model + objective ----------
def go_mean(t, a, b):
    """Expected cumulative failures by time t."""
    return a * (1.0 - np.exp(-b * t))


def sse(params, t, y):
    """Fit error: sum of squared errors on cumulative failure counts."""
    a, b = params
    return float(np.sum((go_mean(t, a, b) - y) ** 2))


# ---------- 2. Cuckoo Search ----------
def levy_step(size, beta=1.5):
    """Levy flight step (Mantegna's algorithm)."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / beta)


def cuckoo_search(f, lo, hi, start=None, n_nests=15, iters=60, pa=0.25, alpha=0.01):
    lo, hi = np.array(lo, float), np.array(hi, float)
    span = hi - lo
    nests = rng.uniform(lo, hi, (n_nests, len(lo)))
    if start is not None:                      # warm start from previous fit
        nests[0] = np.clip(start, lo, hi)
    fit = np.array([f(n) for n in nests])
    best = nests[fit.argmin()].copy()

    for _ in range(iters):
        # a) new eggs via Levy flights, biased toward the best nest
        for i in range(n_nests):
            new = nests[i] + alpha * span * levy_step(len(lo)) * (nests[i] - best)
            new = np.clip(new + 0.001 * span * rng.normal(size=len(lo)), lo, hi)
            fn = f(new)
            if fn < fit[i]:
                nests[i], fit[i] = new, fn
        # b) host discovers alien eggs: abandon a fraction pa of worst nests
        n_bad = int(pa * n_nests)
        worst = np.argsort(fit)[-n_bad:]
        for i in worst:
            nests[i] = rng.uniform(lo, hi)
            fit[i] = f(nests[i])
        best = nests[fit.argmin()].copy()
    return best, float(fit.min())


# ---------- 3. Simulated runtime failure log ----------
def simulate_failures(a=60, b=0.015, horizon=300):
    """Generate failure times from a GO process (stand-in for real logs)."""
    t, times = 0.0, []
    grid = np.linspace(0, horizon, 3001)
    lam = a * b * np.exp(-b * grid)            # failure intensity
    lam_max = lam[0]
    while t < horizon:                          # thinning method
        t += rng.exponential(1 / lam_max)
        if t < horizon and rng.random() < a * b * math.exp(-b * t) / lam_max:
            times.append(t)
    return np.array(times)


# ---------- 4. Online loop ----------
def main():
    failure_times = simulate_failures()
    print(f"Simulated {len(failure_times)} failures (true a=60, b=0.015)\n")

    window = 10.0          # "will it survive the next 10 hours?"
    refit_every = 8        # re-fit after every 8 new failures
    prev = None

    print(f"{'failures':>8} {'time':>7} {'a_hat':>8} {'b_hat':>8} "
          f"{'remaining':>10} {'intensity':>10} {'R(next10h)':>11}")

    for k in range(refit_every, len(failure_times) + 1, refit_every):
        t = failure_times[:k]
        y = np.arange(1, k + 1, dtype=float)    # cumulative count at each failure
        now = t[-1]

        # search bounds scale with the data seen so far
        lo, hi = [k, 1e-4], [k * 5, 0.5]
        (a, b), err = cuckoo_search(lambda p: sse(p, t, y), lo, hi, start=prev)
        prev = np.array([a, b])

        remaining = a - k
        intensity = a * b * math.exp(-b * now)
        # P(no failure in (now, now+window]) = exp(-(m(now+w) - m(now)))
        rel = math.exp(-(go_mean(now + window, a, b) - go_mean(now, a, b)))

        print(f"{k:>8} {now:>7.1f} {a:>8.1f} {b:>8.4f} "
              f"{remaining:>10.1f} {intensity:>10.4f} {rel:>11.3f}")

    # Example runtime decision
    if rel > 0.95:
        print("\nDecision: reliability target met, safe to keep running / release.")
    else:
        print("\nDecision: reliability below 0.95, keep testing or add monitoring.")


if __name__ == "__main__":
    main()

import numpy as np
import matplotlib.pyplot as plt

PI_TRUE = np.pi

def madhava_leibniz(n: int) -> np.ndarray:
    # pi = sqrt(12) * sum_{k>=0} (-1)^k / (3^k * (2k+1))
    k = np.arange(n, dtype=np.float64)
    terms = ((-1.0) ** k) / (np.power(3.0, k) * (2.0 * k + 1.0))
    return np.sqrt(12.0) * np.cumsum(terms)

def gregory_leibniz(n: int) -> np.ndarray:
    # pi = 4 * sum_{k>=0} (-1)^k / (2k+1)
    k = np.arange(n, dtype=np.float64)
    terms = ((-1.0) ** k) / (2.0 * k + 1.0)
    return 4.0 * np.cumsum(terms)

def wallis_product(n: int) -> np.ndarray:
    # pi/2 = prod_{k>=1} (2k/(2k-1))*(2k/(2k+1))
    k = np.arange(1, n + 1, dtype=np.float64)
    factors = (2*k/(2*k - 1)) * (2*k/(2*k + 1))
    return 2.0 * np.cumprod(factors)

def wallis_product_log(n: int) -> np.ndarray:
    # Same Wallis, but accumulate logs to reduce numerical issues:
    # pi = 2 * exp(sum(log(factors)))
    k = np.arange(1, n + 1, dtype=np.float64)
    factors = (2*k/(2*k - 1)) * (2*k/(2*k + 1))
    log_partial = np.cumsum(np.log(factors))
    return 2.0 * np.exp(log_partial)

def abs_error(estimates: np.ndarray) -> np.ndarray:
    return np.abs(estimates - PI_TRUE)

def digits_correct(err: np.ndarray) -> np.ndarray:
    # digits ~ -log10(error); clamp to avoid inf when err hits 0 in float rounding
    err = np.maximum(err, 1e-300)
    return -np.log10(err)

def time_to_reach(err: np.ndarray, thresholds=(1e-2, 1e-4, 1e-6, 1e-8)):
    # returns iteration index (1-based) when error first goes below each threshold
    out = {}
    for t in thresholds:
        idx = np.argmax(err < t)  # 0 if never true, so handle separately
        if not np.any(err < t):
            out[t] = None
        else:
            out[t] = int(idx + 1)
    return out

def main(n=2000, use_log_wallis=False):
    # Build sequences
    seqs = {
        "Gregory–Leibniz": gregory_leibniz(n),
        "Madhava–Leibniz": madhava_leibniz(n),
        "Wallis (product)": wallis_product_log(n) if use_log_wallis else wallis_product(n),
    }

    # Compute metrics
    metrics = {}
    for name, est in seqs.items():
        err = abs_error(est)
        metrics[name] = {
            "est": est,
            "err": err,
            "digits": digits_correct(err),
            "reach": time_to_reach(err),
        }

    # --- Print a simple "speed" table ---
    print(f"n = {n}\n")
    for name in metrics:
        reach = metrics[name]["reach"]
        print(name)
        for t, it in reach.items():
            print(f"  first iter with abs error < {t:.0e}: {it}")
        print(f"  final estimate: {metrics[name]['est'][-1]:.15f}")
        print(f"  final abs error: {metrics[name]['err'][-1]:.3e}")
        print()

    x = np.arange(1, n + 1)

    # --- Plot 1: Estimates vs iteration ---
    plt.figure()
    for name in metrics:
        plt.plot(x, metrics[name]["est"], label=name)
    plt.axhline(PI_TRUE, linestyle="--", linewidth=1, label="π (true)")
    plt.title("π Estimates vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Estimate")
    plt.legend()
    plt.tight_layout()

    # --- Plot 2: Absolute error (log scale) ---
    plt.figure()
    for name in metrics:
        plt.plot(x, metrics[name]["err"], label=name)
    plt.yscale("log")
    plt.title("Absolute Error vs Iteration (log scale)")
    plt.xlabel("Iteration")
    plt.ylabel("|estimate − π|")
    plt.legend()
    plt.tight_layout()

    # --- Plot 3: Digits correct ---
    plt.figure()
    for name in metrics:
        plt.plot(x, metrics[name]["digits"], label=name)
    plt.title("Approx. Digits Correct vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("−log10(|estimate − π|)")
    plt.legend()
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main(n=2000, use_log_wallis=True)
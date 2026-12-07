import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import graph as g
import simulate as s
import theory as t


ACCENT = "#1F3A5F"      # poster navy
ACCENT_LIGHT = "#5B7FA8"  # lighter navy for the second series
PALE = "#E9EEF4"        # poster block background
GRAY = "#6B7280"

ROOT = Path(__file__).resolve().parent.parent      # repo root, wherever main.py is run from
TAB = ROOT / "poster" / "tables"
POSTER_IMG = ROOT / "poster" / "images"
PAPER_IMG = ROOT / "paper" / "images"
PAPER_IMG.mkdir(parents=True, exist_ok=True)
POSTER_IMG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 20,                     # keep your current size
    "font.family": "serif",
    "font.serif": ["cmr10"],             # Computer Modern, bundled with matplotlib
    "mathtext.fontset": "cm",            # math in Computer Modern too
    "axes.formatter.use_mathtext": True, # avoids a missing minus-sign glyph with cmr10
    "axes.unicode_minus": False,
    "figure.facecolor": "#E9EEF4",   # pale block colour around the plot
    "savefig.facecolor": "#E9EEF4",  # so the saved PDF keeps it
    "axes.facecolor": "white",       # plotting area stays white
})

SEED = 2026
KS = [3, 4, 7, 8, 15]
BRIDGES = [1, 2]
BRIDGE_KS = [3, 4, 7, 8]
N_WALKERS = 10000
V_0 = 0
K_PLOT = 4

#delta settings
EPS = 0.25
R = 30
N_WALKERS_DIST = 10000
N_MAX = 25
N_MAX_BRIDGES = 35
N_REPORT = [2, 5, 10, 15, 20, 25] # times reported in the dist table

#pi(A) settings
K_PI = 4
N_STEPS = 10**6
BURN_IN = 1000 # setting it far above mixing time and expected crossing time
N_BATCHES = 50

N_COMMUTE = 10000

# =============================================================================
# ===================================DATA======================================
# =============================================================================

def t_cross_data(k, N, rng, b = 1):
    """
    Expected crossing time and N simulated crossing times on the barbell with
    community size k and b bridges
    """
    A = g.build_barbell(k, b)
    P, pi = g.transition_matrix(A)
    g.check_graph(A, P, pi, k, b)
    nbrs = g.build_neighbor_list(A)
    t_exact = t.crossing_times(P, b)[V_0]
    T = s.t_cross_sample(nbrs, N, rng, start=V_0)
    return t_exact, T    

def t_cross_analyze(T, t_exact):
    """Mean, SE and difference in standard errors"""
    N = len(T)
    mean = T.mean()
    se = T.std(ddof = 1) / np.sqrt(N)
    n_se = (mean - t_exact) / se  # difference measured in standard errors
    return mean, se, n_se 

def bridges_data(rng):
    """
    Barbell with b bridges, for every k in BRIDGE_KS and b in BRIDGES:
    exact and simulated crossing time, and the spectral gap 1 - lambda_star.
    Writes table_bridges.tex, one row per (k, b).
    Called at the end of main(), so the earlier results keep their random numbers.
    """
    f = open(TAB / "table_bridges.tex", "w")
    for i, k in enumerate(BRIDGE_KS):
        if i > 0:
            f.write("\\addlinespace\n") # separators between groups of k
        for b in BRIDGES:
            if b > k - 1:      # build_barbell needs at least one interior node
                continue
            t_exact, T = t_cross_data(k, N_WALKERS, rng, b)
            mean, se, n_se = t_cross_analyze(T, t_exact)
            P, _ = g.transition_matrix(g.build_barbell(k, b))
            gap = 1 - t.lambda2(P)
            if k == 3 and b == 2:
                print("eigenvalues k=3, b=2:", np.sort(np.linalg.eigvals(P).real))

            print(f"k={k}, b={b}: {mean:.2f} ± {se:.2f}   theory {t_exact:g}   "
                  f"n_se={n_se:+.2f}   gap {gap:.3f}   2b/k^2 {2 * b / k**2:.3f}")
            f.write(f"{k} & {b} & {t_exact:.4g} & {t.fmt(mean, se)} & ${n_se:+.1f}$ "
                    f"& {gap:.3f} & {2 * b / k**2:.3f} \\\\\n")
    f.close()

def pi_data(rng, k=4, n_steps=10**6, burn_in=1000, n_batches=50):
    """
    pi(A) = 1/2 from the time one long walk spends in A, with the naive
    standard error and the batch-means standard error. Writes table_pi.tex.
    """
    A = g.build_barbell(k)
    P, pi = g.transition_matrix(A)
    g.check_graph(A, P, pi, k)
    nbrs = g.build_neighbor_list(A)

    path = s.long_walk(nbrs, rng, burn_in + n_steps, start=V_0)
    Y = (path[burn_in + 1:] < k).astype(float)   # 1 if the walk is in A
    n = len(Y)
    est = Y.mean()
    theory = pi[:k].sum()                        # = 1/2

    se_naive = Y.std(ddof=1) / np.sqrt(n)
    batch_means = Y.reshape(n_batches, -1).mean(axis=1)
    se_batch = batch_means.std(ddof=1) / np.sqrt(n_batches)

    ratio = se_batch / se_naive
    lam2 = t.lambda2(P)
    print(f"batch s.e. / naive s.e. = {ratio:.1f}")
    print(f"predicted ratio sqrt((1+l2)/(1-l2)) = {np.sqrt((1 + lam2) / (1 - lam2)):.1f}")
    print(f"effective n = {n / ratio**2:.0f} of {n}")

    f = open(TAB/"table_pi.tex", "w")
    for name, se, r in (("Naive $s/\\sqrt{n}$", se_naive, 1.0),
                        ("Batch means $s_B/\\sqrt{B}$", se_batch, ratio)):
        n_se = (est - theory) / se
        print(f"pi(A), {name}: {est:.4f} ± {se:.4f}   theory {theory:.1f}   n_se={n_se:+.2f}")
        f.write(f"{name} & {t.fmt(est, se)} & ${n_se:+.1f}$ & {r:.1f} \\\\\n")
    f.close()

def commute_data(rng, k=K_PLOT):
    """Commute-time identity E_u[tau_v] + E_v[tau_u] = 2|E| R(u <-> v)
    (Levin et al., Prop. 10.7), exact and simulated, for one and two bridges."""
    u, v = 0, 2 * k - 1                      # interior node of A, interior node of B
    f = open(TAB / "table_commute.tex", "w")
    for b in (1, 2):
        A = g.build_barbell(k, b)
        P, pi = g.transition_matrix(A)
        nbrs = g.build_neighbor_list(A)
        E = A.sum() / 2
        R = t.effective_resistance(A, u, v)
        if b == 1:
            assert np.isclose(R, 1 + 4 / k)  # series: 2/k + 1 + 2/k (Doyle & Snell)
        exact = t.hitting_times_to(P, v)[u] + t.hitting_times_to(P, u)[v]
        assert np.isclose(2 * E * R, exact)  # the identity itself
        sim = s.commute_sample(nbrs, u, v, N_COMMUTE, rng)
        se = sim.std(ddof=1) / np.sqrt(N_COMMUTE)
        mean = sim.mean()
        n_se = (mean - exact) / se
        print(f"b={b}: |E|={E:.0f}, R={R:.3f}, 2|E|R={2*E*R:.2f}, exact={exact:.2f}, "
              f"simulated={mean:.2f} ± {se:.2f} ({n_se:+.1f} s.e.)")
        f.write(f"{b} & {E:.0f} & {R:.2f} & {2*E*R:.1f} & {exact:.1f} & "
                f"{t.fmt(mean, se)} & ${n_se:+.1f}$ \\\\\n")
    f.close()


# =============================================================================
# ==================================PLOTS======================================
# =============================================================================

def cross_plot(T, t_exact, k):
    """Running mean of T_cross with a +-2 SE region against the theory value"""
    N = len(T)
    m = np.arange(1, N + 1) # number of walkers
    run_mean = np.cumsum(T) / m # computing means for each value of m
    # prevent division by zero for first m = 1 using np.maximum(m - 1, 1)
    run_var = (np.cumsum(T ** 2.0) - m * run_mean ** 2.0) / np.maximum(m - 1, 1)
    run_se = np.sqrt(np.maximum(run_var, 0) / m) # beware of rounding to negatives
    run_se[0] = np.nan # no se for 1 element

    upper = run_mean + 2 * run_se
    lower = run_mean - 2 * run_se

    fig, ax = plt.subplots(figsize=(8.75, 5.625))
    ax.plot(m, run_mean, lw=1.5, color=ACCENT, label=r"Running mean $\overline{T}_N$")
    ax.fill_between(m, lower, upper, color=ACCENT_LIGHT, alpha=0.3, label=r"$\pm 2$ s.e.")
    ax.axhline(t_exact, color="black", ls="--", label=rf"Theory $k^2 = {t_exact:.0f}$")
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of walkers $N$")
    ax.set_ylabel(f"Mean crossing time ($k = {k}$)")
    ax.legend(loc="upper right", fontsize="small")
    fig.tight_layout()
    fig.savefig(POSTER_IMG / "cross_plot.pdf", facecolor=PALE)
    fig.savefig(PAPER_IMG / "cross_plot.pdf", facecolor="white")
    fig.savefig(POSTER_IMG / "cross_plot.png", dpi=400)
    plt.close(fig)

def distance_plot(rng, b = 1):
    """Plot showing D_hat(n) vs D(n) with standard errors"""
    A = g.build_barbell(K_PLOT, b)
    P, pi = g.transition_matrix(A)
    g.check_graph(A, P, pi, K_PLOT, b)
    nbrs = g.build_neighbor_list(A)

    Delta = t.exact_distance(P, pi)
    assert len(Delta) > N_MAX
    D_mean, D_se = s.dist_results(pi, nbrs, rng, N_WALKERS_DIST, R, N_MAX, start = V_0)
    lam2 = t.lambda2(P)
    n = np.arange(N_MAX + 1)

    t_mix = t.mixing_time(Delta, eps=EPS)

    fig, ax = plt.subplots(figsize=(8.75, 5.625))
    ax.semilogy(n, Delta[:N_MAX + 1], lw=2, color=ACCENT, label=r"Exact $\Delta(n)$")
    ax.errorbar(n, D_mean, yerr=2 * D_se, fmt="o", ms=5, capsize=3, color=ACCENT,
                label=r"Simulated $\hat\Delta(n) \pm 2\,$s.e.")
    ax.semilogy(n, 0.5 * lam2**n, "--", color=ACCENT, alpha=0.6,
                label=rf"$\frac{{1}}{{2}}\lambda_2^{{\,n}}$,  $\lambda_2 = {lam2:.3f}$")
    ax.set_xlabel("Step $n$")
    ax.set_ylabel("Distance to equilibrium")
    ax.set_yticks([0.05, 0.1, 0.25, 0.5, 1])
    ax.set_yticklabels(["0.05", "0.1", "0.25", "0.5", "1"])
    ax.annotate(rf"Mixing time $t_{{\mathrm{{mix}}}} = {t_mix}$",
                xy=(t_mix, Delta[t_mix]), xytext=(t_mix + 3, 0.5),
                arrowprops=dict(arrowstyle="->", color="black"), color="black")
    ax.legend(loc="lower left", fontsize="small")
    fig.tight_layout()
    fig.savefig(POSTER_IMG / "dist_plot.pdf", facecolor=PALE)
    fig.savefig(PAPER_IMG / "dist_plot.pdf", facecolor="white")
    fig.savefig(POSTER_IMG / "dist_plot.png", dpi=400)
    plt.close(fig)
   
    report = sorted(set(N_REPORT) | {t_mix})
    report = [el for el in report if el <= N_MAX]

    f = open(TAB / "table_dist.tex", "w")
    for m in report:
        tag = ""
        n_se = (D_mean[m] - Delta[m]) / D_se[m]
        if m == t_mix:
            tag = r" $= t_{\mathrm{mix}}(\tfrac14)$"
            print(f"n={m:2d} (t_mix({EPS})): exact {Delta[m]:.4f}  simulated {D_mean[m]:.4f} ± {D_se[m]:.4f}  n_se={n_se:+.2f}")
        else:
            print(f"n={m:2d}: exact {Delta[m]:.4f}  simulated {D_mean[m]:.4f} ± {D_se[m]:.4f}  n_se={n_se:+.2f}")
        f.write(f"{m}{tag} & {Delta[m]:.4f} & {t.fmt(D_mean[m], D_se[m])} & ${n_se:+.1f}$ \\\\\n")
    f.close()


def bridges_dist_plot(rng):
    """Distance to equilibrium for k = K_PLOT with one and two bridges"""
    fig, ax = plt.subplots(figsize=(8.75, 5.0))
    n = np.arange(N_MAX_BRIDGES + 1)
    colours = {1: ACCENT, 2: ACCENT_LIGHT}

    for b in (1, 2):
        A = g.build_barbell(K_PLOT, b)
        P, pi = g.transition_matrix(A)
        g.check_graph(A, P, pi, K_PLOT, b)
        nbrs = g.build_neighbor_list(A)
    
        Delta = t.exact_distance(P, pi, tol=1e-6)
        assert len(Delta) > N_MAX_BRIDGES
        D_mean, D_se = s.dist_results(pi, nbrs, rng, N_WALKERS_DIST, R, N_MAX_BRIDGES, start = V_0)
        lam2 = t.lambda2(P)
        
        ax.semilogy(n, Delta[:N_MAX_BRIDGES + 1], lw=2, color=colours[b],
                    label=rf"Exact, $b = {b}$")
        ax.errorbar(n, D_mean, yerr=2 * D_se, fmt="o", ms=4, capsize=2,
                    color=colours[b])
        ax.semilogy(n, 0.5 * lam2**n, "--", color=colours[b], alpha=0.6,
                    label=rf"$\frac{{1}}{{2}}\lambda_\star^{{\,n}}$, $\lambda_\star = {lam2:.3f}$")
    floor = 0.5 * np.sum(np.sqrt(2 / np.pi) * np.sqrt(pi * (1 - pi) / N_WALKERS_DIST))
    ax.axhline(floor, color=GRAY, ls=":", lw=1.5, label=rf"Noise floor $\approx {floor:.3f}$")
    ax.set_xlabel("Step $n$")
    ax.set_ylabel("Distance to equilibrium")
    ax.set_yticks([0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1])
    ax.set_yticklabels(["0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1"])
    ax.set_ylim(bottom=0.003)
    ax.legend(loc="upper right", fontsize="small")
    fig.tight_layout()
    fig.savefig(POSTER_IMG / "bridges_dist_plot.pdf", facecolor=PALE)
    fig.savefig(PAPER_IMG / "bridges_dist_plot.pdf", facecolor="white")
    fig.savefig(POSTER_IMG / "bridges_dist_plot.png", dpi=400)
    plt.close(fig)

# =============================================================================
# ==================================CHECKS=====================================
# =============================================================================

def eigvec_check(k=4, b=1):
    """
    Right eigenvector of the second-largest (signed) eigenvalue lambda_2 of P.
    If lambda_2 is the A-versus-B imbalance mode, it has one sign on A
    (nodes 0..k-1) and the other on B (nodes k..2k-1).
    """
    P, _ = g.transition_matrix(g.build_barbell(k, b))
    w, V = np.linalg.eig(P)
    w, V = w.real, V.real            # real for a reversible chain
    i = np.argsort(w)[-2]            # lambda_2: largest eigenvalue below 1
    f = V[:, i] * np.sign(V[0, i])   # fix the sign so f > 0 on node 0
    print(f"k={k}, b={b}: lambda_2 = {w[i]:.3f}, eigenvector {np.round(f, 3)}")
    assert np.all(f[:k] > 0) and np.all(f[k:] < 0), "not an A/B pattern"
    return f

def repeat_check(rng, k=8, b=1, runs=40):
    """
    Reruns one (k, b) case `runs` times with N_WALKERS independent walkers each
    and prints the differences (simulated - theory) in standard errors.
    If the theory and the code are right, they should have mean ~0 and sd ~1.
    """
    z = np.empty(runs)
    for r in range(runs):
        t_exact, T = t_cross_data(k, N_WALKERS, rng, b)
        z[r] = t_cross_analyze(T, t_exact)[2]
    print(f"repeat check k={k}, b={b}, {runs} runs: "
          f"mean n_se = {z.mean():+.2f}, sd = {z.std(ddof=1):.2f}, "
          f"beyond 2 s.e.: {np.sum(np.abs(z) > 2)} of {runs}")
    return z

def seed_check(seed=2027):
    """Settling simulation again with another seed: is n = 7 still beyond 2 s.e.?"""
    rng2 = np.random.default_rng(seed)
    A = g.build_barbell(K_PLOT)
    P, pi = g.transition_matrix(A)
    nbrs = g.build_neighbor_list(A)
    Delta = t.exact_distance(P, pi)
    D_mean, D_se = s.dist_results(pi, nbrs, rng2, N_WALKERS_DIST, R, N_MAX, start=V_0)
    for n in N_REPORT[:2] + [7] + N_REPORT[2:]:
        print(f"seed {seed}, n={n}: n_se = {(D_mean[n] - Delta[n]) / D_se[n]:+.2f}")

# =============================================================================
# ==================================MAIN=======================================
# =============================================================================

def main():
    rng = np.random.default_rng(SEED)
    data = {k : t_cross_data(k, N_WALKERS, rng) for k in KS}
    print("==============================CROSS=================================")
    f = open(TAB/"table_cross.tex", "w") # prepare a LaTex table
    for k in KS:
        t_exact, T = data[k]
        mean, se, n_se = t_cross_analyze(T, t_exact)
        print(f"k={k}: {mean:.2f} ± {se:.2f}   theory {t_exact:.0f}   n_se={n_se:+.2f}")
        # writing a LaTex row
        f.write(f"{k} & {N_WALKERS} & {t.fmt(mean, se)} & {t_exact:.0f} & ${n_se:+.1f}$ \\\\\n")
    f.close()

    t_exact, T = data[K_PLOT]
    cross_plot(T, t_exact, K_PLOT)
    print("==============================DIST==================================")
    distance_plot(rng)
    print("==============================BRIDGES===============================")
    bridges_data(rng)
    print("==============================CHECKS================================")
    repeat_check(rng)
    eigvec_check(4, 1)
    eigvec_check(4, 2)
    seed_check()
    print("==============================PI DATA===============================")
    pi_data(rng, K_PI, N_STEPS, BURN_IN, N_BATCHES)
    print("==============================BRIDGES DIST==========================")
    bridges_dist_plot(rng)
    print("==============================COMMUTE TIME==========================")
    commute_data(rng)

    
if __name__ == "__main__":
    main()

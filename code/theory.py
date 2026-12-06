import numpy as np

def crossing_times(P, b = 1):
    k = len(P) // 2
    Q = P[:k, :k]
    t = np.linalg.solve(np.eye(k) - Q, np.ones(k)) # solves (I - Q)t = 1
    # check that expected values of the interior nodes give (k^2 + b - 1)/b
    assert np.allclose(b * t[:k - b], (k**2 + b - 1))
    # check that expected value from the bridge node gives k^2 - k + 1
    assert np.allclose(b * t[k - b:], (k**2 - k + b))
    return t

def lambda2(P):
    """
    Returns the second largest by the absolute value eigenvalue
    Requires k >= 3
    """
    assert len(P) // 2 >= 3
    evs = np.linalg.eigvals(P).real
    return np.sort(abs(evs))[-2]

def exact_distance(P, pi, tol = 1e-3, start = 0, n_max = 100000):
    """Return delta(n) = d_TV(P^n(s_node, ), pi) until Delta <= tol"""
    mu = np.zeros(len(P))
    mu[start] = 1.0
    Delta = []
    while True:
        d = 0.5 * np.abs(mu - pi).sum()
        Delta += [d]
        if d <= tol:
            break
        mu = mu @ P
        assert len(Delta) < n_max, "no mixing or chain is periodic"
    return np.array(Delta)

def mixing_time(Delta, eps = 0.25):
    """First n with Delta(n) <= eps."""
    assert Delta[-1] <= eps, "distances history too short for this epsilon"
    return int(np.argmax(Delta <= eps))

def hitting_times_to(P, v):
    """h[x] = E_x[tau_v], expected steps from x to node v (h[v] = 0).
    First-step analysis: (I - Q) h = 1 on all nodes except v."""
    # boolean vector with true where nodes are not v
    keep = np.arange(len(P)) != v
    # builds Q eliminating row and column of v from P
    Q = P[np.ix_(keep, keep)]
    h = np.zeros(len(P))
    # solves for h
    h[keep] = np.linalg.solve(np.eye(len(Q)) - Q, np.ones(len(Q)))
    return h

def effective_resistance(A, u, v):
    """Effective resistance R(u <-> v) with unit resistors on every edge.
    Ground v (voltage 0), push 1 A into u; R is then the voltage at u."""
    # graph Laplacian L = D - A
    L = np.diag(A.sum(axis=1)) - A
    keep = np.arange(len(A)) != v
    # currents
    rhs = np.zeros(len(A))
    rhs[u] = 1.0
    # voltages
    phi = np.zeros(len(A))
    # solve for all other voltages using Kirchhoff, keeping phi(v) = 0 since grounded
    phi[keep] = np.linalg.solve(L[np.ix_(keep, keep)], rhs[keep])
    # return voltage which is equal to resistence by the Ohm's law
    return phi[u]

def fmt(val, se, two_if_small=True):
    """Formats the output to the suitable one"""
    exp = int(np.floor(np.log10(se)))
    sig = 2 if (two_if_small and se / (10 ** exp) < 2.5) else 1
    decimals = max(0, sig - 1 - exp)
    return f"${val:.{decimals}f} \\pm {se:.{decimals}f}$"
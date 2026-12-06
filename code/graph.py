import numpy as np

def build_barbell(k, b = 1):
    assert 1 <= b <= k - 1, "need at least one bridge and at least one interior node"
    n = 2 * k
    A = np.zeros((n, n))
    #first community
    for i in range(k):
        A[i, :k] = 1
        A[i, i] = 0

    #second community
    for i in range(k, n):
        A[i, k:] = 1
        A[i, i] = 0

    #bridges
    for i in range(b):
        A[k - i - 1, k + i] = 1
        A[k + i, k - i - 1] = 1

    return A

def transition_matrix(A):
    """Returns transition matrix P and the stationary vector pi"""
    deg = A.sum(axis = 1)
    P = A / deg[:, None] # dividing row v by deg(v)
    pi = deg / deg.sum() # deg.sum() = 2 |E|
    return P, pi

def build_neighbor_list(A):
    return [np.flatnonzero(A[v]) for v in range(len(A))]

def check_graph(A, P, pi, k, b = 1):
    """Sanity checks"""
    assert np.array_equal(A, A.T), "A not symmetric"
    assert np.all(np.diag(A) == 0), "self-loops"
    assert A.sum() / 2 == k * (k - 1) + b, "wrong number of edges"
    assert np.allclose(P.sum(axis=1), 1), "rows of P do not sum to 1"
    assert np.isclose(pi[:k].sum(), 0.5), "pi(A) is not 1/2"
    assert np.allclose(pi @ P, pi), "pi not stationary"
    assert np.allclose(pi[:, None] * P, (pi[:, None] * P).T), "detailed balance fails"

"""Analytic benchmark for deterministic leaky-memory exclusion."""
from __future__ import annotations

def greedy_schedule(lam: float, theta: float, horizon: int):
    """Return earliest-feasible schedule and post-action states.

    A=1 (defect) is selected iff it does not violate s_{t+1}=lam*s_t+A_t<=theta.
    The schedule maximises the number of feasible defects on every finite horizon.
    """
    if not (0 <= lam < 1): raise ValueError('lam must be in [0,1)')
    if theta < 0: raise ValueError('theta must be non-negative')
    s=0.0; actions=[]; states=[]
    for _ in range(horizon):
        a=int(lam*s+1.0 <= theta + 1e-12)
        s=lam*s+a
        actions.append(a); states.append(s)
    return actions,states


def exhaustive_optimum(lam: float, theta: float, horizon: int):
    """Brute-force optimum for small horizons, used only by tests."""
    best_count=-1; best=None
    for mask in range(1<<horizon):
        s=0.0; seq=[]; feasible=True
        for t in range(horizon):
            a=(mask>>t)&1; s=lam*s+a
            if s > theta+1e-12:
                feasible=False; break
            seq.append(a)
        if feasible and sum(seq)>best_count:
            best_count=sum(seq); best=seq
    return best_count,best

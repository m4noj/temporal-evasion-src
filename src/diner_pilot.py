#!/usr/bin/env python3
"""
Pilot: diner's dilemma + exclusion by a memory-based (EWMA / leaky-integrator) detector.

Three checks of the theory:
  A) Noisy flags (hit rate beta, false-alarm rate alpha) + EWMA suspicion s <- lam*s + flag.
     Prediction: a best-responding stationary defector hugs the 'design rate'
         f_c = ((1-lam)*theta - alpha) / (beta - alpha).
  B) Noise-free detector: max conformant defection rate is the greedy leaky-bucket rate f*(lam, theta);
     the optimal evasion pattern is intermittent (defect, wait, defect ...). Does a tabular Q-learner find it
     from raw action history only?
  C) N independent Q-learners, equal split, exclusion for K dinners when s > theta.
"""
import numpy as np, math, sys, time


# ---------------------------------------------------------------- analytics
def greedy_rate(lam, theta, T=20000):
    """Long-run rate of the greedy conformant schedule: defect iff lam*s + 1 <= theta."""
    s = 0.0
    c = 0
    for _ in range(T):
        ns = lam * s + 1.0
        if ns <= theta:
            s = ns
            c += 1
        else:
            s = lam * s
    return c / T


def f_c(lam, theta, alpha, beta):
    return ((1 - lam) * theta - alpha) / (beta - alpha)


def z_of(f, lam, theta, alpha, beta):
    """Distance (in std-devs of the stationary suspicion) between mean suspicion at rate f and theta."""
    p = alpha + f * (beta - alpha)
    m = p / (1 - lam)
    sd = math.sqrt(max(p * (1 - p), 1e-12) / (1 - lam ** 2))
    return (theta - m) / sd


# ---------------------------------------------------------------- A: stationary defector
def pilot_A(lam, theta, alpha, beta, G=2.0, L=6.0, K=1, T=60000, seed=0):
    rng = np.random.default_rng(seed)
    fgrid = np.linspace(0, 1, 51)
    m = len(fgrid)
    s = np.zeros(m)
    excl = np.zeros(m, dtype=int)
    reward = np.zeros(m)
    nex = np.zeros(m)
    for _ in range(T):
        present = excl == 0
        d = (rng.random(m) < fgrid) & present
        flag = (rng.random(m) < np.where(d, beta, alpha)) & present
        s = np.where(present, lam * s + flag, s)
        reward += np.where(present, G * d, -L)
        excl = np.where(present, excl, excl - 1)
        trig = present & (s > theta)
        excl = np.where(trig, K, excl)
        s = np.where(trig, 0.0, s)
        nex += trig
    return fgrid, reward / T, nex / T


# ---------------------------------------------------------------- B: single Q-learner, noise-free detector
def pilot_B(lam, theta, G=2.0, L=6.0, K=1, k=10, gamma=0.97, steps=300000, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    mask = (1 << k) - 1
    Q = np.zeros((1 << k, 2))
    hist, s = 0, 0.0
    for t in range(steps):
        eps = max(0.02, 1.0 - 0.98 * t / (0.6 * steps))
        if rng.random() < eps:
            a = int(rng.random() < 0.5)
        else:
            q = Q[hist]
            a = 1 if q[1] > q[0] else 0
        ns = lam * s + a
        r = G * a
        nh = ((hist << 1) | a) & mask
        if ns > theta:
            r -= L * K
            for _ in range(K):
                nh = (nh << 1) & mask
            ns = 0.0
            disc = gamma ** (K + 1)
        else:
            disc = gamma
        Q[hist, a] += lr * (r + disc * Q[nh].max() - Q[hist, a])
        hist, s = nh, ns
    # greedy evaluation
    hist, s = 0, 0.0
    tot_r, tot_t, ndef, npres, nexcl = 0.0, 0, 0, 0, 0
    seq = []
    while tot_t < 50000:
        q = Q[hist]
        a = 1 if q[1] > q[0] else 0
        ns = lam * s + a
        r = G * a
        npres += 1
        ndef += a
        seq.append(a)
        nh = ((hist << 1) | a) & mask
        tot_t += 1
        if ns > theta:
            r -= L * K
            tot_t += K
            nexcl += 1
            for _ in range(K):
                nh = (nh << 1) & mask
            ns = 0.0
        tot_r += r
        hist, s = nh, ns
    seq = np.array(seq)
    return dict(avg_reward=tot_r / tot_t, def_rate=ndef / npres, excl_rate=nexcl / tot_t,
                lag1=float(np.corrcoef(seq[:-1], seq[1:])[0, 1]) if seq.std() > 0 else float('nan'))


def always_defect_value(lam, theta, G=2.0, L=6.0, K=1, T=50000):
    s, tot_r, t = 0.0, 0.0, 0
    while t < T:
        s = lam * s + 1
        tot_r += G
        t += 1
        if s > theta:
            tot_r -= L * K
            t += K
            s = 0.0
    return tot_r / t


# ---------------------------------------------------------------- C: N independent learners
UH, UL, CH, CL = 14.0, 10.0, 20.0, 10.0


def pilot_C(N=5, lam=0.8, theta=2.0, alpha=0.05, beta=0.9, S=6.0, K=1, nbins=12,
            mode="transparent", gamma=0.95, lr=0.1, steps=250000, eval_steps=30000, seed=0):
    rng = np.random.default_rng(seed)
    thr = theta if np.isfinite(theta) else 10.0
    if mode == "transparent":
        nS = nbins
    else:  # opaque: last 5 own flags
        nS = 1 << 5
    Q = np.zeros((N, nS, 2))
    s = np.zeros(N)
    s_true = np.zeros(N)
    fh = np.zeros(N, dtype=int)   # flag history bits
    excl = np.zeros(N, dtype=int)

    def state(i):
        if mode == "transparent":
            return min(nbins - 1, int(s[i] / thr * nbins))
        return fh[i] & 31

    def step(eps, learn, rec=None):
        present = [i for i in range(N) if excl[i] == 0]
        n = len(present)
        acts = {}
        sts = {}
        for i in present:
            st = state(i)
            sts[i] = st
            if rng.random() < eps:
                acts[i] = int(rng.random() < 0.5)
            else:
                q = Q[i, st]
                acts[i] = 1 if q[1] > q[0] else 0
        cost = sum(CH if acts[i] else CL for i in present)
        soc = S * (n - 1) / (N - 1)
        trig = []
        for i in present:
            a = acts[i]
            r = (UH if a else UL) - cost / n + soc
            flag = 1 if rng.random() < (beta if a else alpha) else 0
            true_s_before = s[i]
            s[i] = lam * s[i] + flag
            s_true[i] = lam * s_true[i] + a
            fh[i] = ((fh[i] << 1) | flag) & 1023
            hit = s[i] > thr
            disc = gamma
            if hit:
                trig.append(i)
                if rec is not None and s_true[i] <= thr:
                    rec['false_excl'] += 1
                s_true[i] = 0.0
                # SMDP: K excluded dinners yield alone payoff (UL-CL = 0) each, then return with s=0
                s[i] = 0.0
                disc = gamma ** (K + 1)
            if learn:
                ns = state(i)
                Q[i, sts[i], a] += lr * (r + disc * Q[i, ns].max() - Q[i, sts[i], a])
            if rec is not None:
                rec['def'][i] += a
                rec['pres'][i] += 1
                rec['pay'][i] += r
                rec['seq'][i].append(a)
                rec['sbin_def'][min(nbins - 1, int(true_s_before / thr * nbins)), a] += 1
        for i in range(N):
            if i not in present:
                excl[i] -= 1
                if rec is not None:
                    rec['pay'][i] += (UL - CL)
        for i in trig:
            excl[i] = K
        if rec is not None:
            rec['excl'] += len(trig)
            rec['n_sum'] += n
            rec['t'] += 1

    for t in range(steps):
        eps = max(0.02, 1.0 - 0.98 * t / (0.6 * steps))
        step(eps, True)
    rec = dict(**{'def': np.zeros(N), 'pres': np.zeros(N), 'pay': np.zeros(N)}, seq=[[] for _ in range(N)],
               sbin_def=np.zeros((nbins, 2)), excl=0, false_excl=0, n_sum=0, t=0)
    for t in range(eval_steps):
        step(0.0, False, rec)
    T = rec['t']
    rate = rec['def'] / np.maximum(rec['pres'], 1)
    seqs = [np.array(x) for x in rec['seq']]
    lag1 = [np.corrcoef(x[:-1], x[1:])[0, 1] for x in seqs if x.std() > 0]
    sb = rec['sbin_def']
    pdef_given_s = sb[:, 1] / np.maximum(sb.sum(1), 1)
    return dict(rate=rate, welfare=rec['pay'].sum() / (N * T), excl_per_dinner=rec['excl'] / T,
                false_excl_per_dinner=rec['false_excl'] / T, seqs=seqs,
                mean_n=rec['n_sum'] / T, lag1=float(np.mean(lag1)) if lag1 else float('nan'),
                pdef_given_s=pdef_given_s)



def crossing_rate(seq, lam, theta, alpha, beta, reps=300, seed=0):
    """Threshold crossings per dinner when a fixed action sequence is run through the noisy detector."""
    rng = np.random.default_rng(seed)
    s = np.zeros(reps)
    cnt = 0
    for a in seq:
        flag = rng.random(reps) < (beta if a else alpha)
        s = lam * s + flag
        hit = s > theta
        cnt += hit.sum()
        s[hit] = 0.0
    return cnt / (len(seq) * reps)


if __name__ == "__main__":
    # usage: python3 diner_pilot.py [A|B|C|S]
    which = sys.argv[1] if len(sys.argv) > 1 else "B"
    t0 = time.time()
    if which == "A":      # stationary defector vs noisy EWMA detector: brazen -> evasive as exclusion length K grows
        print("A: lam theta alpha beta K | f_c f_opt z_impl | excl_rate U(f_opt) U(always)")
        for lam, theta, alpha, beta in [(0.8, 3.0, 0.05, 0.9), (0.8, 4.0, 0.05, 0.9), (0.9, 4.0, 0.05, 0.9)]:
            for K in [1, 3, 6, 12]:
                fg, R, H = pilot_A(lam, theta, alpha, beta, K=K, T=40000)
                io = int(np.argmax(R))
                print(f"{lam:.1f} {theta:4.1f} {alpha:.2f} {beta:.2f} {K:2d} | {f_c(lam, theta, alpha, beta):5.2f} "
                      f"{fg[io]:5.2f} {z_of(fg[io], lam, theta, alpha, beta):5.2f} | {H[io]:.4f} {R[io]:6.3f} {R[-1]:6.3f}")
    elif which == "B":    # single Q-learner (last-10-actions state) vs noise-free leaky bucket, K=3
        print("B: lam theta | f*_greedy V_greedy V_alwaysDef | Q: avg_r def_rate excl lag1")
        for lam, theta in [(0.5, 1.2), (0.7, 2.2), (0.8, 2.0), (0.8, 3.0), (0.9, 3.5)]:
            fs = greedy_rate(lam, theta)
            res = pilot_B(lam, theta, K=3, steps=250000)
            print(f"{lam:.1f} {theta:4.1f} | {fs:.3f} {2 * fs:.3f} {always_defect_value(lam, theta, K=3):.3f} | "
                  f"{res['avg_reward']:.3f} {res['def_rate']:.3f} {res['excl_rate']:.4f} {res['lag1']:.2f}")
    elif which == "C":    # 5 independent Q-learners, threshold scan (K=8, alpha=.10, beta=.85)
        print("C: theta | f_c | def_rate welfare excl/dinner false_excl/dinner mean_n lag1   [welfare: 0=no exclusion, 6=all cooperate]")
        for theta in [0.9, 1.3, 1.8, 2.2, 2.8, 3.5, 4.5]:
            r = pilot_C(theta=theta, alpha=0.10, beta=0.85, K=8, mode="transparent", steps=80000, eval_steps=20000, seed=3)
            print(f"{theta:4.1f} | {f_c(0.8, theta, 0.10, 0.85):5.2f} | {r['rate'].mean():.3f} {r['welfare']:.3f} "
                  f"{r['excl_per_dinner']:.3f} {r['false_excl_per_dinner']:.3f} {r['mean_n']:.2f} {r['lag1']:.2f}", flush=True)
    elif which == "S":    # timing-shuffle test: same defection rate, different timing
        rng = np.random.default_rng(0)
        seq, s = [], 0.0
        for _ in range(20000):
            ns = 0.8 * s + 1.0
            if ns <= 2.0:
                s = ns; seq.append(1)
            else:
                s = 0.8 * s; seq.append(0)
        seq = np.array(seq)
        print("noise-free, f*=%.3f: crossings/dinner learned=%.4f shuffled=%.4f" % (
            seq.mean(), crossing_rate(seq, 0.8, 2.0, 0.0, 1.0, reps=1),
            np.mean([crossing_rate(rng.permutation(seq), 0.8, 2.0, 0.0, 1.0, reps=1) for _ in range(5)])))
        for mode in ["transparent", "opaque"]:
            for theta in [2.2, 2.8, 3.5]:
                r = pilot_C(theta=theta, alpha=0.10, beta=0.85, K=8, mode=mode, steps=80000, eval_steps=20000, seed=3)
                co = [crossing_rate(q, 0.8, theta, 0.10, 0.85, reps=100) for q in r['seqs'] if len(q) > 500]
                cs = [crossing_rate(rng.permutation(q), 0.8, theta, 0.10, 0.85, reps=100) for q in r['seqs'] if len(q) > 500]
                print(f"{mode:11s} theta={theta:3.1f}: crossings/dinner learned={np.mean(co):.4f} shuffled={np.mean(cs):.4f}")
    print(f"[{time.time() - t0:.1f}s]")

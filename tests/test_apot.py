"""Checks of the identities the rules rely on.  Run:  python tests/test_apot.py
(pytest-compatible as well)."""
import argparse
import os
import sys
import tempfile
import warnings

import numpy as np
import ot

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from apot import overlap, rules, runlog, solvers  # noqa: E402

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)


def _batch(m=12, d=3, shift=1.0):
    X = rng.normal(size=(m, d))
    Y = rng.normal(size=(m, d)) + shift
    return ot.dist(X, Y)


def test_pot_curve_convex_piecewise_linear():
    C, m = _batch(), 12
    grid = np.arange(0, m + 1) / m
    c = np.array([0.0] + [float((solvers.plan_pot(C, s) * C).sum()) for s in grid[1:]])
    slopes = np.diff(c) * m
    assert np.all(np.diff(slopes) >= -1e-9)
    mid = (grid[:-1] + grid[1:]) / 2
    c_mid = np.array([float((solvers.plan_pot(C, s) * C).sum()) for s in mid])
    assert np.allclose(c_mid, (c[:-1] + c[1:]) / 2, atol=1e-9)


def test_price_equals_pot_plus_penalty():
    C = _batch()
    for lam in np.quantile(C, [0.1, 0.3, 0.6, 0.9]):
        P = solvers.plan_price(C, lam)
        s = P.sum()
        trunc = float((ot.emd(np.ones(12) / 12, np.ones(12) / 12, np.minimum(C, lam)) * np.minimum(C, lam)).sum())
        pot = float((solvers.plan_pot(C, s) * C).sum()) if s > 1e-12 else 0.0
        assert abs(trunc - (pot + lam * (1 - s))) < 1e-9


def test_aot_equals_inequality_lp():
    from scipy.optimize import linprog
    m = 10
    C = 0.3 * _batch(m) - 4.0 * rng.dirichlet(np.ones(4), m) @ rng.dirichlet(np.ones(4), m).T
    A = np.vstack([np.kron(np.eye(m), np.ones(m)), np.kron(np.ones(m), np.eye(m))])
    lp = linprog(C.ravel(), A_ub=A, b_ub=np.ones(2 * m) / m, bounds=(0, None), method="highs")
    P = solvers.plan_aot(C)
    assert abs(lp.fun - float((P * C).sum())) < 1e-9


def test_elbow_kneedle_matches_chord():
    C = _batch(20)
    args = argparse.Namespace(rule="elbow", eps=0.0, grid_lo=0.05, grid_hi=1.0, grid_n=20, elbow_mode="kneedle")
    s_knee = rules.build_rule(args).plan(rules.Batch(C=C))[1]["s_req"]
    args.elbow_mode = "chord"
    s_chord = rules.build_rule(args).plan(rules.Batch(C=C))[1]["s_req"]
    assert abs(s_knee - s_chord) <= 0.05 + 1e-9  # one grid step


def test_oracle_recovery_under_separation():
    K, n = 5, 30
    hits = 0
    for _ in range(50):
        centers = rng.normal(scale=20, size=(K, 4))
        ys = rng.integers(0, K, n)
        yt = rng.choice(K, n, p=rng.dirichlet(np.ones(K)))
        C = ot.dist(centers[ys] + rng.normal(scale=0.5, size=(n, 4)), centers[yt] + rng.normal(scale=0.5, size=(n, 4)))
        same = ys[:, None] == yt[None, :]
        lam = 0.5 * (C[same].max() + C[~same].min())
        P = solvers.plan_price(C, lam)
        hits += abs(P.sum() - overlap.batch_overlap(ys, yt, K)) < 1e-9 and P[~same].sum() < 1e-12
    assert hits == 50


def test_expected_overlap_closed_form_vs_mc():
    prior = np.array([3646, 3475, 4690, 10401, 4691, 2075, 5796, 4000, 4549, 2281, 4236, 5548], float)
    labels = np.repeat(np.arange(12), prior.astype(int))
    for m in (36, 72):
        cf = overlap.expected_overlap(m, prior)
        mc = overlap.overlap_mc(labels, m, 12, n_batches=4000).mean()
        assert abs(cf - mc) < 0.01, (m, cf, mc)
    # stratified source with a remainder (m not divisible by C)
    labels10 = rng.integers(0, 10, 50000)
    cf = overlap.expected_overlap(57, np.bincount(labels10, minlength=10))
    mc = overlap.overlap_mc(labels10, 57, 10, n_batches=4000).mean()
    assert abs(cf - mc) < 0.01, (cf, mc)


def test_expected_overlap_counts_matches_stratified_and_mc():
    prior = rng.dirichlet(np.ones(10))
    # equal class counts = the stratified closed form
    assert abs(overlap.expected_overlap_counts(np.full(10, 6), prior) - overlap.expected_overlap(60, prior)) < 1e-12
    # arbitrary class counts (a non-uniform source sampler) against Monte Carlo
    ns = np.array([0, 0, 9, 1, 4, 0, 12, 3, 2, 5])
    nt = rng.multinomial(ns.sum(), prior, size=20000)
    mc = np.minimum(ns, nt).sum(1).mean() / ns.sum()
    assert abs(overlap.expected_overlap_counts(ns, prior) - mc) < 0.01, mc


def test_source_sampler_follows_class_shares():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    from common import BalancedBatchSampler
    labels, p = np.repeat(np.arange(8), 40), np.array([0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0])
    np.random.seed(0)
    counts = np.array([np.bincount(labels[b], minlength=8) for b in BalancedBatchSampler(labels, 16, p)])
    assert np.all(counts.sum(1) == 16) and counts[:, 4:].sum() == 0
    assert np.all(np.abs(counts - 16 * p) < 1)  # floor or ceil of the wanted count
    counts = np.array([np.bincount(labels[b], minlength=8) for b in BalancedBatchSampler(labels, 16)])
    assert np.all(counts == 2)  # default: the stratified m-POT sampler


def test_norm_mass_keeps_the_loss_weight_of_a_fixed_mass():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    import torch
    from common import transport_step
    m, T = 20, 1000
    M = torch.from_numpy(_batch(m)).float()
    ys = torch.from_numpy(np.repeat(np.arange(4), m // 4))
    rule = rules.FixedRule(0.6)
    rule.warm_frac = 0.5
    for step in (250, 900):  # inside and after the warm-up: the factor is 0.3 / 0.6 at both
        raw = transport_step(rule, M, ys, None, None, None, None, step, T, None)
        scaled = transport_step(rule, M, ys, None, None, None, None, step, T, None, norm_mass=0.3)
        assert abs(float(scaled / raw) - 0.5) < 1e-6, (step, float(scaled / raw))


def test_source_pool_moves_the_target_and_leaves_the_source_partial():
    n_s, n_t = 36, 12  # a pool of 3 source samples per target sample
    C = ot.dist(rng.normal(size=(n_s, 3)), rng.normal(size=(n_t, 3)) + 1.0)
    a = np.full(n_s, 1.0 / n_t)  # a source sample holds as much as a target one
    for eps in (0.0, 0.5):
        P = solvers.plan_pot(C, 1.0, eps, a)
        assert abs(P.sum() - 1.0) < 1e-6 and np.allclose(P.sum(0), 1.0 / n_t, atol=1e-6), eps  # whole target moved
        assert P.sum(1).max() <= 1.0 / n_t + 1e-6, eps  # no source sample over its capacity
    used = (solvers.plan_pot(C, 1.0, 0.0, a).sum(1) > 1e-12).sum()
    assert used == n_t, used  # the exact plan pairs each target sample with one source sample
    # the share of target samples with a same-class partner grows with the pool
    prior = np.ones(10) / 10
    shares = [overlap.expected_overlap_counts(np.full(10, k), prior, 10) for k in (1, 2, 4)]
    assert shares[0] < shares[1] < shares[2] <= 1.0 and abs(shares[0] - overlap.expected_overlap(10, prior)) < 1e-12


def test_fill_rule_is_mpot_first_then_follows_the_fill_rate():
    rng = np.random.default_rng(0)
    K, m, T = 10, 20, 100
    base = rules.RampRule(0.3, eps=0.0, s0=0.01, ramp_frac=0.5)
    rule = rules.FillRule(rules.RampRule(0.3, eps=0.0, s0=0.01, ramp_frac=0.5), K, start=0.4, ramp=0.2, window=10)
    ys = np.repeat(np.arange(K), 2)
    yt = rng.integers(0, 4, m)  # the target only has classes 0..3
    C = (ys[:, None] != yt[None, :]) + 0.1 * rng.random((m, m))
    pt = np.eye(K)[yt]  # perfect predictions
    for step in range(T):
        b = rules.Batch(C=C, ys=ys, pt=pt, step=step, total_steps=T)
        P, info = rule.plan(b)
        if step < 40:  # before the switch: the base rule's plan, no rescaling
            assert np.allclose(P, base.plan(b)[0]) and "loss_scale" not in info
        else:
            assert abs(info["loss_scale"] * P.sum() - base.mass(b)) < 1e-9
    shares, probs = rule.class_shares(), rule.sampler_probs()
    assert shares[:4].sum() > 0.95 and abs(probs.sum() - 1) < 1e-12 and probs.min() >= 0.05 / K - 1e-12
    # after the ramp the mass is the formula on the batch at hand
    b = rules.Batch(C=C, ys=ys, yt=yt, pt=pt, step=T - 1, total_steps=T)
    assert abs(rule.mass(b) - overlap.expected_overlap_counts(np.bincount(ys, minlength=K), shares, m)) < 1e-12
    # mass from the predicted labels: with perfect predictions it is the true overlap of the batch pair,
    # and a prediction onto a class without a source sample lowers it
    for how in ("pseudo", "oracle"):
        r2 = rules.FillRule(rules.RampRule(0.3), K, start=0.4, ramp=0.2, window=10, mass_from=how)
        assert abs(r2.mass(b) - overlap.batch_overlap(ys, yt, K)) < 1e-12
    ys2 = np.repeat(np.arange(4), 5)  # a class-aware source batch: only classes 0..3
    C2 = (ys2[:, None] != yt[None, :]) + 0.0
    r3 = rules.FillRule(rules.RampRule(0.3), K, start=0.4, ramp=0.2, window=10, mass_from="pseudo")
    wrong = pt.copy(); wrong[0] = np.eye(K)[9]
    full = r3.mass(rules.Batch(C=C2, ys=ys2, pt=pt, step=T - 1, total_steps=T))
    assert r3.mass(rules.Batch(C=C2, ys=ys2, pt=wrong, step=T - 1, total_steps=T)) <= full
    assert {"sh_formula", "sh_pseudo", "sh_soft"} <= set(r3.plan(rules.Batch(C=C2, ys=ys2, pt=pt, step=0, total_steps=T))[1])
    from DeepDA.common import BalancedBatchSampler
    sampler = BalancedBatchSampler(np.repeat(np.arange(K), 50), m)
    sampler.set_probs(probs)
    got = np.mean([np.bincount(np.repeat(np.arange(K), 50)[i], minlength=K) for i in sampler], 0) / m
    assert np.abs(got - probs).max() < 0.02


def test_class_capacity_formula_plan_and_overlap():
    rng = np.random.default_rng(0)
    K = m = 20
    ys = np.arange(K)
    # uniform capacities = the m-POT batch: same value as the count formula
    assert abs(overlap.expected_overlap_capacity(np.full(K, 1 / m), np.ones(K), m) - overlap.expected_overlap(m, np.ones(K))) < 1e-12
    p = rng.dirichlet(np.ones(K)); cap = 0.9 * p + 0.1 / K
    mc = np.mean([np.minimum(cap, np.bincount(rng.choice(K, m, p=p), minlength=K) / m).sum() for _ in range(20000)])
    assert abs(overlap.expected_overlap_capacity(cap, p, m) - mc) < 0.01
    yt = rng.choice(K, m, p=p)
    a = cap[ys] / np.bincount(ys, minlength=K)[ys]
    ov = overlap.capacity_overlap(ys, a, yt, K)
    C = (ys[:, None] != yt[None, :]) + 0.01 * rng.random((m, m))
    P = solvers.plan_pot(C, ov, 0.0, a)  # moving exactly the overlap never has to cross a class
    assert np.all(P.sum(1) <= a + 1e-9) and np.all(P.sum(0) <= 1 / m + 1e-9) and abs(P.sum() - ov) < 1e-9
    assert P[ys[:, None] != yt[None, :]].sum() < 1e-9
    rule = rules.ExpectedRule(K, prior="given", prior_vec=p, src="capacity")
    assert abs(rule.mass(rules.Batch(C=C, ys=ys, a=a)) - overlap.expected_overlap_capacity(cap, p, m)) < 1e-12


def test_rules_run_and_respect_mass():
    ns = argparse.Namespace(**{a.dest: a.default for a in rules.add_rule_args(argparse.ArgumentParser())._group_actions})
    m, K = 20, 4
    ys = np.repeat(np.arange(K), m // K)
    yt = rng.integers(0, K, m)
    pt = rng.dirichlet(np.ones(K), m)
    f = rng.normal(size=(m, 8))
    C = ot.dist(f, f + 0.3)
    b = rules.Batch(C=C, ys=ys, yt=yt, pt=pt, fs=f, ft=f + 0.3, C_signed=C - np.median(C), step=5, total_steps=100)
    for r in rules.RULES:
        ns.rule = r
        rule = rules.build_rule(ns, n_classes=K, prior_vec=np.ones(K) / K)
        P, info = rule.plan(b)
        assert P.shape == C.shape and np.all(P >= -1e-12), r
        assert P.sum(1).max() <= 1 / m + 1e-7 and P.sum(0).max() <= 1 / m + 1e-7 or r == "uot", r
        if "s_req" in info and r not in ("elbow",):
            assert abs(P.sum() - info["s_req"]) < 1e-6, (r, P.sum(), info["s_req"])
        name = runlog.run_name(rules.rule_name_fields(ns))
        assert name.startswith("rule" + r)


def test_ramp_matches_official_pda_schedule():
    """Official run_mOT.py: s = mass/T * i + 0.01 for i <= T/2, then mass/2 (mass = 0.65)."""
    T, mass = 5000, 0.65
    ns = argparse.Namespace(rule="ramp", eps=0.0, mass=0.325, ramp_s0=0.01, ramp_frac=0.5, warm_frac=0.0)
    rule = rules.build_rule(ns)
    gap = 0.0
    for i in range(0, T + 1, 50):
        official = mass / T * i + 0.01 if i <= T / 2 else mass / 2
        ours = rule.mass(rules.Batch(C=None, step=i, total_steps=T))
        gap = max(gap, abs(official - ours))
    assert gap <= 0.0101, gap


def test_warm_frac_scales_every_mass_rule():
    m, K, T = 20, 4, 1000
    ns = argparse.Namespace(**{a.dest: a.default for a in rules.add_rule_args(argparse.ArgumentParser())._group_actions})
    ys = np.repeat(np.arange(K), m // K)
    yt = rng.integers(0, K, m)
    f = rng.normal(size=(m, 8))
    C = ot.dist(f, f + 0.3)
    ns.warm_frac = 0.5
    for r in ["fixed", "oracle", "expected", "pseudo", "elbow", "curv", "cluster", "price"]:
        ns.rule = r
        if r == "price":
            ns.target_mass = 0.6
        rule = rules.build_rule(ns, n_classes=K, prior_vec=np.ones(K) / K)
        masses = []
        for step in (0, 125, 250, 500, 900):
            b = rules.Batch(C=C, ys=ys, yt=yt, pt=rng.dirichlet(np.ones(K), m), fs=f, ft=f + 0.3, step=step, total_steps=T)
            masses.append(rule.plan(b)[0].sum())
        if r != "price":  # price adapts lam by dual ascent, so its mass lags the target
            assert masses[0] <= 0.0101 + 1e-9 and masses[1] <= masses[3] + 1e-9, (r, masses)
        assert runlog.run_name(rules.rule_name_fields(ns)).endswith("_wf0.5_eps0"), r


def test_price_mass_mode_follows_mpot_ramp_then_price_mass():
    m, K, T = 20, 4, 1000
    ns = argparse.Namespace(**{a.dest: a.default for a in rules.add_rule_args(argparse.ArgumentParser())._group_actions})
    ns.rule, ns.target_mass, ns.warm_frac, ns.eps, ns.price_mode = "price", 0.3, 0.5, 0.0, "mass"
    rule = rules.build_rule(ns, n_classes=K)
    ramp = rules.RampRule(0.3, 0.0, 0.01, 0.5)
    f = rng.normal(size=(m, 8))
    late = []
    for step in range(0, T, 5):
        C = ot.dist(f, f + 0.3 + 0.01 * rng.normal(size=(m, 8)))
        b = rules.Batch(C=C, step=step, total_steps=T)
        P, info = rule.plan(b)
        if step < T // 2:  # warm-up: exactly the m-POT ramp plan, whatever the price is
            s = ramp.mass(b)
            assert abs(P.sum() - s) < 1e-6 and np.allclose(P, solvers.plan_pot(C, s)), (step, P.sum(), s)
        else:  # after it: partial OT at the mass of the exact price plan
            assert abs(P.sum() - info["sh_price"]) < 1e-6, (step, P.sum(), info["sh_price"])
            assert abs(info["sh_price"] - float(solvers.plan_price(C, info["lam"]).sum())) < 1e-9
            late.append(info["sh_price"])
    assert abs(np.mean(late) - 0.3) < 0.03, np.mean(late)  # the background controller is calibrated by the hand-over
    assert runlog.run_name(rules.rule_name_fields(ns)) == "ruleprice_kap0.5_tm0.3_dlr0.05_pmmass_wf0.5_eps0", \
        runlog.run_name(rules.rule_name_fields(ns))
    ns.price_mode = "plan"
    assert "pm" not in runlog.run_name(rules.rule_name_fields(ns)).replace("dlr", "")


def test_neighbour_consensus_cost_drives_the_plan_and_not_the_loss():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import torch
    import apps
    from common import NeighbourConsensus, label_cost, transport_step
    # bank: unseen neighbours are left out, the bank keeps raw predictions, own prediction counts once
    nb = np.array([[1, 2], [0, 2], [0, 1], [0, 1]])
    nc = NeighbourConsensus(nb, 3, device="cpu")
    p0, p1 = torch.tensor([[1.0, 0, 0]]), torch.tensor([[0, 1.0, 0]])
    assert torch.allclose(nc.consensus(torch.tensor([0]), p0), p0)                      # no neighbour seen yet
    q = nc.consensus(torch.tensor([1]), p1)
    assert torch.allclose(q, torch.tensor([[0.5, 0.5, 0]])) and torch.allclose(nc.bank[1], p1[0])
    q = nc.consensus(torch.tensor([3]), torch.tensor([[0, 0, 1.0]]))
    assert torch.allclose(q, torch.full((1, 3), 1 / 3))
    # one image predicted as class 1 inside a neighbourhood of class 0: the plan follows the consensus
    ys = torch.arange(2)
    pred = torch.tensor([[0.3, 0.7]])
    M = 1.0 * label_cost(ys, pred, 2)
    M_plan = 1.0 * label_cost(ys, torch.tensor([[0.8, 0.2]]), 2)
    rule = rules.FixedRule(0.5)

    class Log:
        def add(self, step, P, *a, **k):
            self.P = P
    own, cons = Log(), Log()
    transport_step(rule, M, ys, None, None, None, None, 0, 10, own)
    loss = transport_step(rule, M, ys, None, None, None, None, 0, 10, cons, M_plan=M_plan)
    assert own.P[1, 0] > own.P[0, 0] and cons.P[0, 0] > cons.P[1, 0]
    assert abs(float(loss) - float((torch.from_numpy(cons.P).float() * M).sum())) < 1e-6   # loss on the model's own cost
    # the flag is off by default and then leaves the run name alone
    a0 = apps.parse("office", ["--n_shared", "25"])
    a1 = apps.parse("office", ["--n_shared", "25", "--nc_k", "10"])
    a2 = apps.parse("office", ["--n_shared", "25", "--nc_k", "10", "--nc_refresh", "500"])
    n0, n1, n2 = (runlog.run_name(apps.fields("office", a)) for a in (a0, a1, a2))
    assert "nck" not in n0 and "ncr" not in n0 and "_nck10_" in n1 and "ncr" not in n1 and "_nck10_ncr500_" in n2


def test_agreement_gate_limits_pairs_and_mass():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import torch
    import apps
    from common import NeighbourConsensus, label_cost, transport_step
    K = 5
    ys = torch.arange(K)                                   # one source image per class
    cur = torch.tensor([0, 0, 1, 3, 4])                    # current consensus labels of 5 target images
    fixed = torch.tensor([0, 0, 2, 3, 1])                  # fixed votes: agree on images 0, 1 (class 0) and 3 (class 3)
    q = torch.full((5, K), 0.05)
    q[torch.arange(5), cur] = 0.8
    nc = NeighbourConsensus(np.zeros((5, 1), dtype=int), K, device="cpu")
    penalty, cap = nc.gate(ys, q, fixed)
    allowed = penalty == 0
    assert allowed.sum() == 3 and allowed[0, 0] and allowed[0, 1] and allowed[3, 3]
    assert abs(cap - 2 / 5) < 1e-9                          # class 0 has one source slot for two agreed images, class 3 one
    M = label_cost(ys, q, K)

    class Log:
        def add(self, step, P, *a, **k):
            self.P = P
    for eps in (0.0, 0.5):
        log = Log()
        transport_step(rules.FixedRule(0.9, eps), M, ys, None, None, None, None, 0, 10, log, M_plan=M + penalty, mass_cap=cap)
        P = log.P
        assert abs(P.sum() - cap) < 1e-6, (eps, P.sum())
        assert P[~allowed.numpy()].sum() < 1e-6, (eps, P[~allowed.numpy()].sum())
    log = Log()                                             # nothing agreed: nothing moves and the loss is zero
    loss = transport_step(rules.FixedRule(0.9, 0.5), M, ys, None, None, None, None, 0, 10, log, M_plan=M + 100.0, mass_cap=0.0)
    assert log.P.sum() == 0 and float(loss) == 0.0
    st = nc.stats(np.array([0, 0, 1, 3, 4]), np.ones(K, bool), fixed)
    assert "agree" in st and "agreed_right" in st and "blocked_right" in st
    a = apps.parse("office", ["--n_shared", "25", "--nc_k", "10", "--nc_gate", "1"])
    b = apps.parse("office", ["--n_shared", "25", "--nc_k", "10", "--nc_refresh", "500", "--nc_gate", "1"])
    assert "_nck10_ncg1_" in runlog.run_name(apps.fields("office", a)) and "_nck10_ncr500_ncg1_" in runlog.run_name(apps.fields("office", b))
    assert "ncg" not in runlog.run_name(apps.fields("office", apps.parse("office", ["--n_shared", "25", "--nc_k", "10"])))


def test_confidence_gate_restricts_confident_images_only():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import torch
    import apps
    from common import confidence_gate, transport_step
    K = 5
    ys = torch.arange(K)                                   # one source image per class
    vote = torch.tensor([0, 0, 2, 3, 1])                   # fixed votes of 5 target images
    conf = torch.tensor([0.9, 0.8, 0.3, 0.75, 0.2])        # images 0, 1 (class 0) and 3 (class 3) are confident at 0.7
    penalty, cap = confidence_gate(ys, vote, conf, 0.7, K)
    blocked = (penalty > 0).numpy()
    assert blocked[:, [2, 4]].sum() == 0                   # the other images keep the plain cost
    assert (~blocked[:, 0]).sum() == 1 and not blocked[0, 0] and not blocked[0, 1] and not blocked[3, 3]
    assert abs(cap - 4 / 5) < 1e-9                         # 2 free images + class 0 (one slot for two images) + class 3
    rng = np.random.default_rng(0)
    M = torch.from_numpy(rng.random((K, K)))

    class Log:
        def add(self, step, P, *a, **k):
            self.P = P
    for eps in (0.0, 0.5):
        log = Log()
        transport_step(rules.FixedRule(0.9, eps), M, ys, None, None, None, None, 0, 10, log, M_plan=M + penalty, mass_cap=cap)
        assert abs(log.P.sum() - cap) < 1e-6 and log.P[blocked].sum() < 1e-6, (eps, log.P.sum(), log.P[blocked].sum())
    penalty0, cap0 = confidence_gate(ys, vote, conf, 0.95, K)   # no confident image: exactly the plain plan
    assert float(penalty0.sum()) == 0 and cap0 == 1.0
    plain, gated = Log(), Log()
    transport_step(rules.FixedRule(0.4, 0.5), M, ys, None, None, None, None, 0, 10, plain)
    transport_step(rules.FixedRule(0.4, 0.5), M, ys, None, None, None, None, 0, 10, gated, M_plan=M + penalty0, mass_cap=cap0)
    assert np.allclose(plain.P, gated.P)
    a = apps.parse("office", ["--n_shared", "25", "--cg_tau", "0.7"])
    assert "_cgt0.7_" in runlog.run_name(apps.fields("office", a)) and "cgk" not in runlog.run_name(apps.fields("office", a))
    assert "cgt" not in runlog.run_name(apps.fields("office", apps.parse("office", ["--n_shared", "25"])))


def test_teacher_vote_is_a_majority_rule_and_gates_every_image():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import torch
    import apps
    from common import TeacherVote, teacher_gate, transport_step
    K = 5
    nb = [[1, 2, 3, 4], [0, 2, 3, 4], [0, 1, 3, 4], [0, 1, 2, 4], [0, 1, 2, 3], [0, 1, 2, 3]]   # 6 target images, 4 neighbours
    tv = TeacherVote(nb, K, 2.0, device="cpu")                         # own weight = half the neighbours
    assert tv.vote(torch.tensor([0]), torch.tensor([4])).tolist() == [4]   # neighbours not seen yet are left out
    t = tv.vote(torch.arange(5), torch.tensor([0, 1, 1, 1, 1]))
    assert t.tolist() == [1, 1, 1, 1, 1]                                # image 0: four neighbours on class 1 lead by 4 > 2
    assert tv.cls[:5].tolist() == [0, 1, 1, 1, 1] and not bool(tv.seen[5])  # the store keeps the model's class, not the teacher
    t = tv.vote(torch.arange(5), torch.tensor([0, 1, 1, 2, 2]))
    assert t[0].item() == 0                                             # two neighbours on class 1, two on class 2: no lead above 2
    assert tv.vote(torch.tensor([5]), torch.tensor([3])).tolist() == [3]    # tie (2 against 2) keeps the own class
    assert tv.vote(torch.tensor([5]), torch.tensor([1])).tolist() == [1]
    st = tv.stats(labels=np.array([1, 1, 1, 2, 2, 1]), shared=np.array([False, True, True, False, False]))
    assert st["seen"] == 1.0 and np.isnan(st["changed"]) and abs(st["model_acc"] - 5 / 6) < 1e-6 and st["model_kept"] == 2
    assert abs(st["model_absent"] - 1 / 6) < 1e-6 and 0 <= st["differ"] <= 1
    assert tv.stats()["changed"] == 0.0                                 # nothing was stored in between
    ys = torch.arange(K)                                                # one source image per class
    teacher = torch.tensor([0, 0, 2, 3, 3])
    penalty, cap = teacher_gate(ys, teacher, K)
    blocked = (penalty > 0).numpy()
    assert (~blocked).sum() == 5 and all(not blocked[teacher[j], j] for j in range(5))   # one allowed source image per target image
    assert abs(cap - 3 / 5) < 1e-9                                      # classes 0, 2, 3: one slot each
    rng = np.random.default_rng(0)
    M = torch.from_numpy(rng.random((K, K)))

    class Log:
        def add(self, step, P, *a, **k):
            self.P = P
    for eps in (0.0, 0.5):
        log = Log()
        transport_step(rules.FixedRule(0.9, eps), M, ys, None, None, None, None, 0, 10, log, M_plan=M + penalty, mass_cap=cap)
        assert abs(log.P.sum() - cap) < 1e-6 and log.P[blocked].sum() < 1e-6, (eps, log.P.sum(), log.P[blocked].sum())
    a = apps.parse("office", ["--n_shared", "25", "--tv_k", "10", "--tv_self", "5"])
    b = apps.parse("office", ["--n_shared", "25", "--tv_k", "10", "--tv_self", "3"])
    assert "_tvk10_tvs5_" in runlog.run_name(apps.fields("office", a)) and "_tvk10_tvs3_" in runlog.run_name(apps.fields("office", b))
    assert "tvk" not in runlog.run_name(apps.fields("office", apps.parse("office", ["--n_shared", "25"])))


def test_vote_marginal_capacity_mass_and_gate():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import torch
    import apps
    from common import TeacherVote, VoteMarginal, teacher_gate, transport_step
    K, n, m = 6, 24, 6
    rng = np.random.default_rng(0)
    nb = np.stack([rng.choice(np.delete(np.arange(n), i), 4, replace=False) for i in range(n)])
    ys = torch.arange(K)                                                # one source image per class

    def fresh(kind, **kw):
        tv = TeacherVote(nb, K, 2.0, device="cpu")
        return tv, VoteMarginal(tv, kind, s_ref=0.3, warm_frac=0.5, **kw)

    # step 0, nothing seen but the batch: both capacities are flat, the mass is at the floor of the warm-up
    for kind, total in (("box", 2.0), ("coh2", 1.0)):
        tv, vm = fresh(kind)
        idx = torch.arange(m)
        teacher = tv.vote(idx, torch.tensor([0, 0, 1, 1, 2, 2]))
        cap, pen, limit, asked, ref = vm.step(ys, teacher, 0, 100, m)
        assert abs(cap.sum() - total) < 1e-9 and (cap > 0).all()
        assert asked == 0.01 and ref == 0.01                             # warm-up floor at step 0
        assert ((pen == 0).numpy() == (ys[:, None] == teacher[None, :]).numpy()).all()   # the gate of idea 14
        assert abs(limit - float(np.minimum(cap, np.bincount(teacher.numpy(), minlength=K) / m).sum())) < 1e-12
    # box with kappa = 1 is m-POT's marginal, and its mass limit is the limit of the plain teacher gate
    tv, vm = fresh("box", kappa=1.0)
    teacher = tv.vote(torch.arange(m), torch.tensor([0, 0, 1, 1, 2, 2]))
    cap, pen, limit, asked, ref = vm.step(ys, teacher, 80, 100, m)
    assert np.allclose(cap, 1.0 / K) and abs(limit - teacher_gate(ys, teacher, K)[1]) < 1e-12
    # all images seen: a class whose claimants are graph neighbours gets more capacity than a scattered one
    tv, vm = fresh("coh2", leak=0.2)
    cls = rng.integers(2, K, n)
    cls[nb[0]] = 0; cls[0] = 0                                           # image 0 and its neighbours: a coherent class 0
    tv.cls, tv.seen = torch.tensor(cls), torch.ones(n, dtype=torch.bool)
    teacher = tv.vote(torch.arange(m), torch.tensor(cls[:m]))
    cap, pen, limit, asked, ref = vm.step(ys, teacher, 80, 100, m)
    assert abs(cap.sum() - 1) < 1e-9 and cap.min() >= 0.2 / K - 1e-12   # even leak: no class at zero
    assert abs(cap[1] - 0.2 / K) < 1e-12 and cap[0] > cap[2:].mean()     # class 1 has no claimant; class 0 is coherent
    assert 0 < asked <= 1 and ref == 0.3 and limit <= 1 + 1e-9
    st = vm.stats(100, shared=np.array([True] * 3 + [False] * 3), true_share=np.array([1 / 3] * 3 + [0] * 3))
    assert st["evid"] == 1.0 and 0 <= st["cap_absent"] <= 1 and len(vm.hist) == 1 and vm.asked == []
    # in the trainer: mass = min(asked, limit), source rows respect the capacity, the loss is rescaled to the reference mass
    M = torch.from_numpy(rng.random((K, K)))

    class Log:
        def add(self, step, P, *a, **k):
            self.P = P
    for eps in (0.0, 0.5):
        log = Log()
        loss = transport_step(rules.RampRule(0.3, eps), M, ys, None, None, None, None, 80, 100, log, cap=cap,
                              M_plan=M + pen, mass_cap=limit, mass_req=asked, loss_ref=ref)
        assert abs(log.P.sum() - min(asked, limit)) < 1e-6 and log.P[(pen > 0).numpy()].sum() < 1e-6
        assert (log.P.sum(1) <= cap + 1e-6).all()
        assert abs(float(loss) - float((torch.from_numpy(log.P) * M).sum()) * ref / log.P.sum()) < 1e-6
    # without a mass request the rule's own mass is used, as before
    log = Log()
    transport_step(rules.RampRule(0.3, 0.0), M, ys, None, None, None, None, 80, 100, log)
    assert abs(log.P.sum() - 0.3) < 1e-6
    a = apps.parse("office", ["--n_shared", "25", "--tv_k", "10", "--tv_self", "3", "--tv_cap", "box", "--tv_kappa", "2"])
    b = apps.parse("office", ["--n_shared", "25", "--tv_k", "10", "--tv_self", "3", "--tv_cap", "coh2", "--tv_leak", "0.2"])
    assert "_tvk10_tvs3_tvcapbox_tvkap2_" in runlog.run_name(apps.fields("office", a))
    assert "_tvk10_tvs3_tvcapcoh2_tvleak0.2_" in runlog.run_name(apps.fields("office", b))
    assert "tvcap" not in runlog.run_name(apps.fields("office", apps.parse("office", ["--n_shared", "25", "--tv_k", "10"])))


def test_run_naming_and_skip():
    assert runlog.fmt(1) == runlog.fmt(1.0) == "1"
    assert runlog.fmt(0.90) == "0.9" and runlog.fmt(4e-4) == "0.0004"
    with tempfile.TemporaryDirectory() as d:
        r = runlog.open_run(d, [("a", 1), ("b", 0.5)], {"x": 1})
        assert r is not None and os.path.basename(r.dir) == "a1_b0.5"
        assert runlog.open_run(d, [("a", 1.0), ("b", 0.5)], {"x": 1}) is None  # held by us
        r.finish({"acc": 0.5})
        r.release()
        assert runlog.open_run(d, [("a", 1.0), ("b", 0.50)], {"x": 1}) is None  # done -> skip
        assert os.path.exists(os.path.join(r.dir, "done.json"))



def test_warmpot_flags_names_and_defaults():
    import apps
    base = ["--n_shared", "25", "--rule", "ramp", "--mass", "0.325", "--eps", "0.5", "--eta1", "0.03", "--eta2", "7.5",
            "--iters", "5000", "--bottleneck", "256", "--test_10crop", "0", "--aug", "crop", "--seed", "1"]
    plain = runlog.run_name(apps.fields("office", apps.parse("office", base)))
    assert plain == ("dsoffice-home_taskA2C_pda25_m65_k1_ruleramp_s0.325_s00.01_rf0.5_eps0.5_e10.03_e27.5_e31_"
                     "it5000_bn256_tc0_augcrop_seed1")  # existing m-POT runs keep their names
    wp = apps.parse("office", base + ["--dist_power", "1", "--label_log", "logsoftmax", "--src_beta", "0.35",
                                      "--plan_weights", "1"])
    assert "_k1_dp1_lsm1_srcb0.35_pw1_ruleramp_" in runlog.run_name(apps.fields("office", wp))


def test_warmpot_matches_official_code():
    """Cost, plan, transport loss and weighted source loss against WARMPOT's official warmpot.py / sinkhorn.py /
    utils.py on the same features and logits (CPU, float64 plan)."""
    import importlib.util
    import torch
    import torch.nn.functional as F
    # folder with WARMPOT's official warmpot.py / sinkhorn.py / utils.py; the test is skipped where it is absent
    off = os.environ.get("WARMPOT_CODE", "/home/doanpt/locnd/Mini-batch_Keypoint-Guided-Relative_OT/Baselines/WARMPOT")
    if not os.path.isdir(off):
        return
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "DeepDA"))
    from common import jdot_cost, transport_step

    def load(name):
        spec = importlib.util.spec_from_file_location("wp_" + name, os.path.join(off, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    wsink, wutil = load("sinkhorn"), load("utils")
    g = torch.Generator().manual_seed(0)
    K, m, eta1, eta2, eps, beta, mass, T = 65, 65, 0.5, 7.0, 7.0, 0.35, 0.8, 5000
    for step in (0, 1250, 2500, 4000):
        g_s, g_t = torch.randn(m, 256, generator=g) * 3, torch.randn(m, 256, generator=g) * 3
        logits_s, logits_t = torch.randn(m, K, generator=g) * 4, torch.randn(m, K, generator=g) * 4
        ys = torch.randperm(K, generator=g)[:m]
        # official (warmpot.py, lines of the training loop)
        ys_one = F.one_hot(ys, num_classes=K).float()
        M_off = eta1 * torch.cdist(g_s, g_t) + eta2 * (-torch.mm(ys_one, torch.log_softmax(logits_t, 1).T))
        # ours
        M, _, _, _ = jdot_cost(g_s, g_t, ys, logits_t, K, eta1, eta2, dist_power=1, log_softmax=True)
        rule = rules.RampRule(mass, eps, 0.01, 0.5)
        loss, P = transport_step(rule, M, ys, None, F.softmax(logits_t, 1), g_s, g_t, step, T, None,
                                 src_beta=beta, return_plan=True)
        s_ours = float(P.sum())
        s_off = (step * mass / 2500 + 0.01) if step <= 2500 else mass
        a, b = ot.unif(m) / beta, ot.unif(m)
        pi = wsink.entropic_partial_wasserstein_logscale(a, b, M_off.detach().numpy().astype(np.float64), m=s_ours, reg=eps)
        pi = torch.from_numpy(pi).float()
        assert abs(s_ours - min(s_off, 1.0)) <= 0.0101, (step, s_ours, s_off)   # ramp end: 0.80 vs 0.81 at step 2500
        assert torch.allclose(M.float(), M_off.float(), rtol=1e-4, atol=1e-3), float((M - M_off).abs().max())
        assert torch.allclose(P, pi, rtol=1e-3, atol=1e-7), float((P - pi).abs().max())
        assert abs(float(loss) - float(torch.sum(pi * M_off))) <= 1e-3 * max(1.0, abs(float(loss)))
        w = P.sum(1); w = w / (w.sum() + 1e-5)
        ours_ce = (w * F.cross_entropy(logits_s, ys, reduction="none")).sum()
        off_ce = wutil.CrossEntropyWeighted()(logits_s, ys_one, pi.sum(1))
        assert abs(float(ours_ce) - float(off_ce)) <= 1e-4 * max(1.0, abs(float(off_ce)))


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)

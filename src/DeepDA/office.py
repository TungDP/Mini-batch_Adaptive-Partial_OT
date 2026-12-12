"""Office-Home / VisDA-2017 domain adaptation and Office-Home partial DA (65 -> 25 classes)
with a pluggable mass rule.

Protocol of the m-POT reference code: ResNet-50 (ImageNet) + bottleneck + new head, SGD
(lr 1e-3, momentum 0.9, nesterov, wd 5e-4) with the inv schedule, class-stratified source
batches, DeepJDOT cost eta1 ||g_s - g_t||^2 + eta2 CE, loss = CE_src + eta3 <P, M>.  The
target images are both the unlabelled training set and the test set (transductive).
Partial DA keeps the target images of the 25 alphabetically-first class names (the BA3US /
m-POT protocol), whatever label numbering the list files use.

    python src/DeepDA/office.py --dset office-home --s Art --t Clipart --rule expected --seed 1
    python src/DeepDA/office.py --dset visda --m 72 --rule oracle --test_10crop 0
    python src/DeepDA/office.py --dset office-home --n_shared 25 --s Art --t Clipart \
        --bottleneck 256 --eta1 0.003 --eta2 0.75 --eta3 10 --iters 5000 --test_10crop 0
"""
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import apps  # noqa: E402
from apot.overlap import expected_overlap  # noqa: E402
from apot import solvers  # noqa: E402
from apot.rules import FillRule, build_rule  # noqa: E402
from apot.runlog import MassLog, open_run  # noqa: E402
from common import (BalancedBatchSampler, ImageList, Indexed, NeighbourConsensus, ResNetFc, TeacherVote,  # noqa: E402
                    bn_stats_frozen, confidence_gate, teacher_gate, VoteMarginal,
                    image_test, image_test_10crop, image_test_center, image_train, image_train_crop, infinite,
                    inv_lr_scheduler, jdot_cost, label_cost, transport_step)

REPO = apps.REPO


def list_path(dset, domain):
    if dset == "office-home":
        return os.path.join(REPO, "data", "office-home", f"{domain}.txt")
    return os.path.join(REPO, "data", "visda-2017", f"{domain}_list.txt")


def shared_class_ids(lines, n_shared):
    """Label ids of the n_shared alphabetically-first class names (folder names)."""
    name_of = {}
    for line in lines:
        path, y = line.split()
        name_of.setdefault(int(y), path.split("/")[-2])
    names = sorted(name_of.values())[:n_shared]
    return sorted(y for y, n in name_of.items() if n in names), names


@torch.no_grad()
def evaluate(net, loaders, ten_crop):
    net.eval()
    probs, labels = [], None
    if ten_crop:
        for loader in loaders:
            out, ys = [], []
            for x, y in loader:
                out.append(torch.softmax(net(x.cuda())[1].float(), 1).cpu())
                ys.append(y)
            probs.append(torch.cat(out))
            labels = torch.cat(ys)
        prob = sum(probs) / len(probs)
    else:
        out, ys = [], []
        for x, y in loaders:
            out.append(torch.softmax(net(x.cuda())[1].float(), 1).cpu())
            ys.append(y)
        prob, labels = torch.cat(out), torch.cat(ys)
    net.train()
    pred = prob.argmax(1)
    acc = (pred == labels).float().mean().item()
    per_class = {c: ((pred == labels) & (labels == c)).sum().item() / max(1, (labels == c).sum().item())
                 for c in labels.unique().tolist()}
    return acc, float(np.mean(list(per_class.values()))), per_class, pred.numpy(), labels.numpy()


def main():
    args = apps.parse("office")
    src_lines = [l for l in open(list_path(args.dset, args.s)) if l.strip()]
    tgt_lines = [l for l in open(list_path(args.dset, args.t)) if l.strip()]
    n_classes = len({int(l.split()[1]) for l in src_lines})
    shared_names = None
    if args.n_shared:
        keep, shared_names = shared_class_ids(tgt_lines, args.n_shared)
        tgt_lines = [l for l in tgt_lines if int(l.split()[1]) in keep]

    fields = apps.fields("office", args)
    task = dict(fields)["task"]
    config = dict(vars(args), shared_classes=shared_names)
    run = open_run(args.out_root, fields, config, args.overwrite, args.print_name)
    if run is None:
        return

    probe = None  # class shares predicted once by a fixed model, before anything is trained
    if "probe" in (args.src_prior, args.src_capacity, args.prior):
        if "probe" not in (args.src_prior, args.src_capacity):
            raise ValueError("--prior probe needs --src_prior probe or --src_capacity probe")
        from probe import probe_class_shares
        probe = probe_class_shares(src_lines, tgt_lines, n_classes, REPO, args.weights, args.num_workers)
        np.savez(os.path.join(run.dir, "probe.npz"), hard=probe[0], soft=probe[1], pred=probe[2])

    nc_nb = None  # neighbour-consensus cost: target neighbour graph from frozen features, before anything is trained
    nc_vote = None  # agreement gate: fixed vote of every target image
    if args.nc_gate and not args.nc_k:
        raise ValueError("--nc_gate needs --nc_k")
    if args.nc_k and args.nc_gate:
        from probe import fixed_vote
        nc_nb, nc_vote = fixed_vote(src_lines, tgt_lines, n_classes, REPO, args.nc_k, args.weights, args.num_workers)
    elif args.nc_k:
        from probe import target_knn
        nc_nb = target_knn(tgt_lines, REPO, args.nc_k, args.weights, args.num_workers)

    cg_vote = cg_conf = None  # confidence gate: fixed vote of every target image and its confidence
    if args.cg_tau:
        if args.nc_k:
            raise ValueError("--cg_tau is not combined with --nc_k")
        from probe import fixed_vote
        _, cg_vote, cg_conf = fixed_vote(src_lines, tgt_lines, n_classes, REPO, args.cg_k, args.weights, args.num_workers,
                                         return_conf=True)
        np.savez(os.path.join(run.dir, "cg.npz"), vote=cg_vote, conf=cg_conf)

    tv_nb = None  # running teacher vote: target neighbour graph from frozen features, before anything is trained
    if args.tv_k:
        if args.nc_k or args.cg_tau:
            raise ValueError("--tv_k is not combined with --nc_k or --cg_tau")
        from probe import target_knn
        tv_nb = target_knn(tgt_lines, REPO, args.tv_k, args.weights, args.num_workers)
    if args.tv_cap != "none":
        if not args.tv_k or args.rule != "ramp":
            raise ValueError("--tv_cap needs --tv_k and --rule ramp")
        if args.src_prior != "uniform" or args.src_capacity != "none" or args.pool_k or args.fill_start or args.norm_mass:
            raise ValueError("--tv_cap sets the source marginal, the mass and the loss scale itself: do not combine it "
                             "with --src_prior, --src_capacity, --pool_k, --fill_start or --norm_mass")
        if args.k != 1:
            raise ValueError("--tv_cap is written for k = 1 (one batch pair per step)")
    if args.src_beta < 0:
        raise ValueError("--src_beta must be >= 0")
    if args.src_beta or args.plan_weights:  # WARMPOT sets the source marginal and the source loss itself
        if (args.src_prior != "uniform" or args.src_capacity != "none" or args.pool_k or args.fill_start
                or args.tv_cap != "none"):
            raise ValueError("--src_beta / --plan_weights (WARMPOT) are not combined with --src_prior, --src_capacity, "
                             "--pool_k, --fill_start or --tv_cap")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    train_tf = image_train_crop() if args.aug == "crop" else image_train()
    src_ds = ImageList(src_lines, REPO, train_tf)
    tgt_ds = ImageList(tgt_lines, REPO, train_tf)
    src_labels = np.array([y for _, y in src_ds.imgs])
    tgt_labels = np.array([y for _, y in tgt_ds.imgs])
    bs = args.k * args.m
    prior = np.bincount(tgt_labels, minlength=n_classes) / len(tgt_labels)
    src_prior = None  # class shares of the source batch (None = uniform, the m-POT sampler)
    if args.src_prior == "true":
        src_prior, absent = prior.copy(), prior == 0
        if args.src_leak > 0 and absent.any():
            src_prior = (1 - args.src_leak) * src_prior + args.src_leak * absent / absent.sum()
    elif args.src_prior == "probe":
        src_prior = (1 - args.probe_floor) * probe[0] + args.probe_floor / n_classes
    cap = None  # class capacities of the source marginal (None = every source sample holds 1/m, as in m-POT)
    if args.src_capacity != "none":
        if src_prior is not None or args.pool_k or args.fill_start:
            raise ValueError("--src_capacity keeps the m-POT sampler: do not combine it with --src_prior, --pool_k or --fill_start")
        if args.src_capacity == "true":
            cap, absent = prior.copy(), prior == 0
            if args.src_leak > 0 and absent.any():
                cap = (1 - args.src_leak) * cap + args.src_leak * absent / absent.sum()
        else:
            cap = (1 - args.probe_floor) * probe[0] + args.probe_floor / n_classes
    src_sampler = BalancedBatchSampler(src_labels, bs, src_prior)
    src_loader = DataLoader(src_ds, batch_sampler=src_sampler,
                            num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    tgt_loader = DataLoader(Indexed(tgt_ds) if args.nc_k or args.cg_tau or args.tv_k else tgt_ds, batch_size=bs, shuffle=True, drop_last=True,
                            num_workers=args.num_workers, persistent_workers=args.num_workers > 0)
    pool_loader = None  # source pool: pool_k images of every class per step, only used by the transport term
    if args.pool_k:
        pool_loader = DataLoader(src_ds, batch_sampler=BalancedBatchSampler(src_labels, args.pool_k * n_classes),
                                 num_workers=2 * args.num_workers, persistent_workers=args.num_workers > 0)
    test_bs = 64
    if args.test_10crop:
        test_loaders = [DataLoader(ImageList(tgt_lines, REPO, t), batch_size=test_bs, shuffle=False,
                                   num_workers=args.num_workers) for t in image_test_10crop()]
    else:
        test_tf = image_test_center() if args.aug == "crop" else image_test()
        test_loaders = DataLoader(ImageList(tgt_lines, REPO, test_tf), batch_size=test_bs, shuffle=False,
                                  num_workers=args.num_workers)

    net = ResNetFc(n_classes, args.bottleneck, args.weights).cuda()
    optimizer = torch.optim.SGD(net.get_parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp))
    ce = nn.CrossEntropyLoss()

    if args.prior == "sampler" and src_prior is None:
        raise ValueError("--prior sampler needs --src_prior")
    prior_vec = {"sampler": src_prior, "probe": probe[1] if probe else None}.get(args.prior, prior)
    rule = build_rule(args, n_classes=n_classes, prior_vec=prior_vec, seed=args.seed)
    fill_hist = []
    if args.fill_start > 0:
        if src_prior is not None or args.pool_k or args.norm_mass:
            raise ValueError("--fill_start replaces --src_prior, --pool_k and --norm_mass")
        rule = FillRule(rule, n_classes, args.fill_start, args.fill_ramp, args.fill_window, args.fill_floor,
                        args.fill_mass)
    run.log(f"{task} src={len(src_ds)} tgt={len(tgt_ds)} classes={n_classes} rule={rule.name} "
            f"E[ov](uniform)={expected_overlap(args.m, np.ones(n_classes)):.4f} "
            f"E[ov](true prior)={expected_overlap(args.m, prior, n_classes):.4f}"
            + ("" if src_prior is None else f" src_prior={args.src_prior} leak={args.src_leak:g} "
               f"source share on target classes={src_prior[prior > 0].sum():.3f}")
            + ("" if cap is None else f" src_capacity={args.src_capacity} capacity on target classes={cap[prior > 0].sum():.3f}")
            + ("" if probe is None else f" fixed-model accuracy (diagnostic)={(probe[2] == tgt_labels).mean():.3f}"))

    if args.src_beta or args.plan_weights or args.dist_power != 2 or args.label_log != "eps":
        run.log(f"WARMPOT parts: feature distance power {args.dist_power}; label cost log {args.label_log}; source marginal sums to "
                f"{1 / args.src_beta if args.src_beta else 1.0:.4g}; source loss weighted by the plan: {bool(args.plan_weights)}")
    nc = None
    if args.nc_k:
        nc = NeighbourConsensus(nc_nb, n_classes, feat_dim=args.bottleneck if args.nc_refresh else 0)
        run.log(f"neighbour consensus: k={args.nc_k} refresh={args.nc_refresh} gate={args.nc_gate} "
                f"graph purity (diagnostic)={(tgt_labels[nc_nb] == tgt_labels[:, None]).mean():.3f}"
                + ("" if nc_vote is None else f" fixed-vote accuracy (diagnostic)={(nc_vote == tgt_labels).mean():.3f}"))
        if nc_vote is not None:
            nc_vote = torch.as_tensor(nc_vote, dtype=torch.long, device="cuda")
    if cg_vote is not None:
        tr = cg_conf >= args.cg_tau  # the label columns of this line are diagnostics only
        run.log(f"confidence gate: tau={args.cg_tau} k={args.cg_k} confident images {tr.mean():.3f}  "
                f"(diagnostic) vote right on all {(cg_vote == tgt_labels).mean():.3f}, on confident "
                f"{(cg_vote[tr] == tgt_labels[tr]).mean() if tr.any() else float('nan'):.3f}, "
                f"confident votes on absent classes {(prior[cg_vote[tr]] == 0).mean() if tr.any() else float('nan'):.3f}")
        cg_vote = torch.as_tensor(cg_vote, dtype=torch.long, device="cuda")
        cg_conf = torch.as_tensor(cg_conf, dtype=torch.float32, device="cuda")
    tv = None
    if args.tv_k:
        tv = TeacherVote(tv_nb, n_classes, args.tv_self)
        run.log(f"running teacher vote: k={args.tv_k} own weight={args.tv_self:g} "
                f"graph purity (diagnostic)={(tgt_labels[tv_nb] == tgt_labels[:, None]).mean():.3f}")
    vm = None
    if args.tv_cap != "none":
        vm = VoteMarginal(tv, args.tv_cap, args.tv_kappa, args.tv_leak, args.mass, args.ramp_frac)
        run.log(f"vote marginal: {args.tv_cap} "
                + (f"kappa={args.tv_kappa:g}" if args.tv_cap == "box" else f"leak={args.tv_leak:g}")
                + f"  loss rescaled to mass {args.mass:g}, warm-up over {args.ramp_frac:g} of training")
    masslog = MassLog(run, n_classes=n_classes if args.log_class_mass else 0)
    src_iter, tgt_iter = infinite(src_loader), infinite(tgt_loader)
    pool_iter = infinite(pool_loader) if pool_loader is not None else None
    best, best_step, last, last_pc = 0.0, 0, 0.0, 0.0
    t_int = time.time()
    for step in tqdm(range(args.iters), mininterval=30, disable=not sys.stdout.isatty()):
        optimizer = inv_lr_scheduler(optimizer, step, gamma=0.001, power=0.75, lr=args.lr)
        optimizer.zero_grad()
        xs_all, ys_all = next(src_iter)
        tgt_batch = next(tgt_iter)
        xt_all, yt_all = tgt_batch[0], tgt_batch[1]
        if pool_iter is not None:  # pool features: no gradient, batch statistics, running statistics untouched
            xp, yp = next(pool_iter)
            with torch.no_grad(), bn_stats_frozen(net):
                g_p = torch.cat([net(xp[j:j + args.m].cuda(non_blocking=True))[0] for j in range(0, len(xp), args.m)])
            yp = yp.cuda(non_blocking=True)
        for i, idx in enumerate(np.split(np.arange(bs), args.k)):
            xs, ys = xs_all[idx].cuda(non_blocking=True), ys_all[idx].cuda(non_blocking=True)
            xt, yt = xt_all[idx].cuda(non_blocking=True), yt_all[idx]
            with torch.autocast("cuda", enabled=bool(args.amp)):
                g_s, logits_s = net(xs)
                with torch.set_grad_enabled(bool(args.eta3)):  # transport off: no graph is kept for the target pass
                    g_t, logits_t = net(xt)
                cls_loss = ce(logits_s.float(), ys)
            src_g, src_y = (g_s, ys) if pool_iter is None else (g_p, yp)
            M, M_embed, agree, pred_t = jdot_cost(src_g, g_t, src_y, logits_t, n_classes, args.eta1, args.eta2,
                                                  args.dist_power, args.label_log == "logsoftmax")
            M_plan, mass_cap, mass_req, loss_ref = None, None, None, None
            if nc is not None:  # the plan reads the label cost from the neighbour consensus; the loss keeps M
                t_idx = tgt_batch[2][idx].cuda(non_blocking=True)
                q = nc.consensus(t_idx, pred_t, g_t)
                M_plan = args.eta1 * M_embed.detach() + args.eta2 * label_cost(src_y, q, n_classes)
                if nc_vote is not None:  # agreement gate: only pairs both votes agree on, mass at most their overlap
                    penalty, mass_cap = nc.gate(src_y, q, nc_vote[t_idx])
                    M_plan = M_plan + penalty
            if cg_vote is not None:  # confidence gate: confident images only to their voted class, the rest plain m-POT
                t_idx = tgt_batch[2][idx].cuda(non_blocking=True)
                penalty, mass_cap = confidence_gate(src_y, cg_vote[t_idx], cg_conf[t_idx], args.cg_tau, n_classes)
                M_plan = M.detach() + penalty
            if tv is not None:  # running teacher vote: every image only to the source images of its teacher class
                t_idx = tgt_batch[2][idx].cuda(non_blocking=True)
                teacher = tv.vote(t_idx, pred_t.argmax(1))
                if vm is None:
                    penalty, mass_cap = teacher_gate(src_y, teacher, n_classes)
                else:  # source marginal and mass from the vote; the gate is the same
                    step_cap, penalty, mass_cap, mass_req, loss_ref = vm.step(src_y, teacher, step, args.iters, len(yt))
                M_plan = M.detach() + penalty
            t_loss = transport_step(rule, M, src_y, yt, pred_t, src_g, g_t, step, args.iters, masslog, i,
                                    M_embed, agree, args.aot_alpha, args.aot_beta, args.norm_mass,
                                    cap if vm is None else step_cap, M_plan, mass_cap, mass_req, loss_ref,
                                    args.src_beta, bool(args.plan_weights))
            if args.plan_weights:  # WARMPOT: source cross-entropy weighted by the row sums of the plan (sum 1)
                t_loss, P_t = t_loss
                w = P_t.sum(1)
                w = w / (w.sum() + 1e-5)
                cls_loss = (w * nn.functional.cross_entropy(logits_s.float(), ys, reduction="none")).sum()
            # eta3 = 0 switches the transport off (the plan is still solved and logged)
            scaler.scale((cls_loss + args.eta3 * t_loss if args.eta3 else cls_loss) / args.k).backward()
        scaler.step(optimizer)
        scaler.update()
        if args.fill_start > 0 and rule.active(step + 1, args.iters):
            src_sampler.set_probs(rule.sampler_probs())
        if nc is not None and args.nc_refresh and (step + 1) % args.nc_refresh == 0:
            run.log(f"neighbour graph rebuilt from model features: {nc.refresh()}")

        if (step + 1) % args.test_interval == 0 or step + 1 == args.iters:
            sec_it = (time.time() - t_int) / args.test_interval
            t_eval = time.time()
            last, last_pc, class_acc, last_pred, last_labels = evaluate(net, test_loaders, args.test_10crop)
            t_eval = time.time() - t_eval
            if last > best:
                best, best_step = last, step + 1
            recent = masslog.s[-args.test_interval * args.k:]
            run.row("metrics.csv", {"step": step + 1, "acc": last, "acc_per_class": last_pc,
                                    "mean_s": float(np.mean(recent))})
            run.row("class_acc.csv", {"step": step + 1, **{f"c{c}": a for c, a in class_acc.items()}})
            run.log(f"step {step + 1}  acc {last:.4f}  per-class {last_pc:.4f}  best {best:.4f}  "
                    f"mean s {np.mean(recent):.3f}  {sec_it:.3f} s/it  eval {t_eval:.0f} s")
            if nc is not None:  # diagnostics; the label columns are for scoring only
                st = nc.stats(tgt_labels, prior > 0, nc_vote)
                run.row("nc.csv", {"step": step + 1, **st})
                run.log("consensus: " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in st.items()))
            if tv is not None:  # diagnostics; the label columns are for scoring only
                st = tv.stats(tgt_labels, prior > 0)
                if vm is not None:
                    st.update(vm.stats(step + 1, prior > 0, prior))
                run.row("tv.csv", {"step": step + 1, **st})
                run.log("teacher vote: " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in st.items()))
            if args.fill_start > 0:
                shares, on = rule.class_shares(), rule.active(step + 1, args.iters)
                eff = float(np.exp(-(shares[shares > 0] * np.log(shares[shares > 0])).sum()))
                msg = f"fill: sampler {'on' if on else 'off'}  classes in effect {eff:.1f}"
                if args.n_shared:  # diagnostic only (uses the list of target classes)
                    msg += f"  share on target classes {shares[keep].sum():.3f}"
                run.log(msg)
                fill_hist.append((step + 1, rule.sent.copy(), rule.offered.copy()))
            t_int = time.time()

    if fill_hist:
        np.savez(os.path.join(run.dir, "fill.npz"), step=np.array([h[0] for h in fill_hist]),
                 sent=np.stack([h[1] for h in fill_hist]), offered=np.stack([h[2] for h in fill_hist]),
                 shared=np.isin(np.arange(n_classes), keep) if args.n_shared else np.ones(n_classes, bool))
    if args.log_class_mass:
        masslog.save_class_mass(shared=keep if args.n_shared else None)
    np.savez(os.path.join(run.dir, "final_pred.npz"), pred=last_pred, labels=last_labels)  # last evaluation
    if tv is not None:  # graph, the model's stored classes and their teacher at the end
        np.savez(os.path.join(run.dir, "tv.npz"), nb=tv_nb, cls=tv.cls.cpu().numpy(), teacher=tv.teacher_all().cpu().numpy())
    if vm is not None:  # the capacity in use at every evaluation
        np.savez(os.path.join(run.dir, "tvcap.npz"), step=np.array([h[0] for h in vm.hist]),
                 cap=np.stack([h[1] for h in vm.hist]), shared=prior > 0)
    run.finish({"last_acc": last, "last_acc_per_class": last_pc, "best_acc": best, "best_step": best_step,
                "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "entropic_fallbacks": dict(solvers.FALLBACKS), **masslog.summary()})


if __name__ == "__main__":
    main()

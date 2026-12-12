"""Argument parsers and run names of every trainer, in one light module (no torch import).

Both the trainers and scripts/launch.py build run names through `run_dir(app, argv)`, so the
launcher never re-implements a name: it parses a job's argv with the trainer's own parser.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from apot.rules import add_rule_args, rule_name_fields  # noqa: E402
from apot.runlog import run_name  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(REPO, "results")
N_CLASSES = {"digits": 10, "office-home": 65, "visda": 12}


def _common(p, out_sub):
    p.add_argument("--out_root", default=os.path.join(RESULTS, *out_sub))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tag", default="", help="free label for protocol variants")
    p.add_argument("--overwrite", action="store_true", help="re-run even if done.json exists")
    p.add_argument("--print_name", action="store_true", help="print the run directory and exit")


# ------------------------------------------------------------------------------- digits
def digits_parser():
    p = argparse.ArgumentParser(description="digits DA")
    p.add_argument("--source", default="svhn", choices=["svhn", "usps", "mnist"])
    p.add_argument("--target", default="mnist", choices=["mnist", "usps"])
    p.add_argument("--data_dir", default=os.path.join(REPO, "data"))
    p.add_argument("--m", type=int, default=500)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--n_epochs", type=int, default=10)
    p.add_argument("--src_epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--eta1", type=float, default=0.1)
    p.add_argument("--eta2", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    _common(p, ("DeepDA", "digits"))
    add_rule_args(p)
    return p


def digits_finalize(a):
    if a.rule == "cluster" and a.K == 0:
        a.K = N_CLASSES["digits"]
    return a


def digits_fields(a):
    return [("src", a.source), ("tgt", a.target), ("m", a.m), ("k", a.k)] + rule_name_fields(a) + \
        [("e1", a.eta1), ("e2", a.eta2), ("lr", a.lr), ("ep", a.n_epochs), ("se", a.src_epochs),
         ("seed", a.seed), ("tag", a.tag)]


# ------------------------------------------------------------------------------- office
def office_parser():
    p = argparse.ArgumentParser(description="Office-Home / VisDA DA and Office-Home partial DA")
    p.add_argument("--dset", default="office-home", choices=["office-home", "visda"])
    p.add_argument("--s", default=None, help="source domain (visda: train)")
    p.add_argument("--t", default=None, help="target domain (visda: validation)")
    p.add_argument("--n_shared", type=int, default=0, help="partial DA: keep this many target classes")
    p.add_argument("--m", type=int, default=65)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--test_interval", type=int, default=500)
    p.add_argument("--test_10crop", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eta1", type=float, default=0.01)
    p.add_argument("--eta2", type=float, default=0.5)
    p.add_argument("--eta3", type=float, default=1.0, help="weight of the transport loss")
    p.add_argument("--bottleneck", type=int, default=512)
    p.add_argument("--aug", default="rrc", choices=["rrc", "crop"],
                   help="rrc: RandomResizedCrop (JUMBOT/m-POT DA code); crop: Resize+RandomCrop (m-POT/BA3US PDA code)")
    p.add_argument("--weights", default="IMAGENET1K_V1", choices=["IMAGENET1K_V1", "IMAGENET1K_V2"])
    p.add_argument("--amp", type=int, default=0, help="mixed-precision forward")
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--log_class_mass", type=int, default=0,
                   help="diagnostic: save the mass sent from each source class (class_mass.npz)")
    p.add_argument("--src_prior", default="uniform", choices=["uniform", "true", "probe"],
                   help="class shares of the source batch (true: the target class prior, diagnostic)")
    p.add_argument("--src_capacity", default="none", choices=["none", "true", "probe"],
                   help="class capacities of the source side of the transport (the sampler and the source loss stay "
                        "those of m-POT): true = target class shares with --src_leak (diagnostic), probe = shares "
                        "predicted once by a fixed model with --probe_floor")
    p.add_argument("--probe_floor", type=float, default=0.05,
                   help="--src_prior probe (class shares predicted once by a fixed model, see DeepDA/probe.py): "
                        "share of the source batch spread evenly over all classes")
    p.add_argument("--src_leak", type=float, default=0.0,
                   help="diagnostic: share of --src_prior moved onto the classes the target does not have")
    p.add_argument("--pool_k", type=int, default=0,
                   help="source pool for the transport term: this many images of every class per step, forwarded "
                        "without gradient (0 = off: the source batch itself, as in m-POT)")
    p.add_argument("--norm_mass", type=float, default=0.0,
                   help="rescale the transport loss by norm_mass / (mass moved): its weight stays that of a "
                        "fixed mass norm_mass (0 = off, the m-POT loss)")
    p.add_argument("--fill_start", type=float, default=0.0,
                   help="fill-rate sampler: from this fraction of training on, draw the source batch by the "
                        "fill rate of each class and take the mass from the formula (0 = off; base rule fixed/ramp)")
    p.add_argument("--fill_mass", default="formula", choices=["formula", "pseudo", "oracle"],
                   help="fill-rate sampler: where the mass comes from after the switch (formula on the fill estimate; "
                        "pseudo = class overlap with the predicted target labels; oracle = with the true ones, diagnostic)")
    p.add_argument("--fill_ramp", type=float, default=0.2, help="fraction of training to move from the base mass to the formula")
    p.add_argument("--fill_window", type=int, default=500, help="steps the running fill rate looks back over")
    p.add_argument("--fill_floor", type=float, default=0.05, help="share of the source batch spread evenly over all classes")
    p.add_argument("--nc_k", type=int, default=0,
                   help="neighbour-consensus cost: the plan reads the label cost from the mean prediction over a target "
                        "image and its nc_k nearest TARGET neighbours (graph from frozen ImageNet features, built once; "
                        "0 = off, the m-POT cost).  Sampler, capacity, mass and loss are untouched")
    p.add_argument("--nc_refresh", type=int, default=0,
                   help="neighbour-consensus cost: rebuild the neighbour graph from the model's own features every this "
                        "many steps (0 = keep the frozen-feature graph)")
    p.add_argument("--cg_tau", type=float, default=0.0,
                   help="confidence gate (0 = off): a target image whose fixed vote (frozen features + linear probe on the "
                        "source + mean over the image and its cg_k nearest target neighbours, made before training) has "
                        "confidence >= cg_tau is matched only to source images of the voted class; all other target "
                        "images keep the m-POT cost.  Not combined with --nc_k")
    p.add_argument("--cg_k", type=int, default=10, help="confidence gate: number of target neighbours in the fixed vote")
    p.add_argument("--nc_gate", type=int, default=0,
                   help="neighbour-consensus cost, agreement gate (1 = on): a pair carries mass only if the source class is "
                        "the label given to the target image by BOTH the current consensus and a fixed vote made before "
                        "training (frozen features + linear probe + neighbour vote); the mass of a batch is at most the "
                        "class overlap of the agreed labels")
    p.add_argument("--tv_k", type=int, default=0,
                   help="running teacher vote (0 = off): at every step a target image is matched only to source images of "
                        "its teacher class = top class of tv_self x (the class the model gives it now) + the latest classes "
                        "the model gave to its tv_k nearest TARGET neighbours (graph from frozen ImageNet features, built "
                        "once; no classifier is fitted on them).  A tie keeps the image's own class.  Nothing is switched "
                        "or frozen at any step.  Not combined with --nc_k or --cg_tau")
    p.add_argument("--tv_self", type=float, default=5.0,
                   help="running teacher vote: weight of the image's own class (tv_k / 2 = the image changes class only "
                        "when another class leads its own by more than half of the neighbours)")
    p.add_argument("--tv_cap", type=str, default="none", choices=["none", "box", "coh2"],
                   help="running teacher vote, source marginal and mass (none = m-POT's uniform marginal and ramp mass). "
                        "box: every class may send tv_kappa / K (no class signal). coh2: capacity from the squared graph "
                        "coherence of each class's claimants, with an even leak tv_leak. With either one the mass asked is "
                        "the expected overlap of the capacity with the vote-confirmed class shares (grown over ramp_frac "
                        "of training), limited per batch by what the gated pairs can carry, and the transport loss is "
                        "rescaled to the weight of the mass --mass. Needs --tv_k and --rule ramp")
    p.add_argument("--tv_kappa", type=float, default=2.0, help="tv_cap box: capacity of every class in images per batch")
    p.add_argument("--tv_leak", type=float, default=0.2, help="tv_cap coh2: share of the capacity spread evenly over all classes")
    # WARMPOT (Naram et al., ICML 2025; official code warmpot.py): its three parts, each off by default.
    p.add_argument("--dist_power", type=int, default=2, choices=[1, 2],
                   help="power of the feature distance in the cost: 2 = squared (DeepJDOT / m-POT), 1 = plain "
                        "distance ||g_s - g_t|| (WARMPOT)")
    p.add_argument("--label_log", default="eps", choices=["eps", "logsoftmax"],
                   help="log of the target prediction in the label cost: eps = log(softmax + 1e-10) (m-POT / DeepJDOT "
                        "code), logsoftmax = log_softmax (WARMPOT code); they differ only where a class probability is "
                        "under about 1e-10")
    p.add_argument("--src_beta", type=float, default=0.0,
                   help="WARMPOT: every source image of the batch holds 1 / (m src_beta) instead of 1 / m, so the "
                        "source marginal sums to 1 / src_beta (0 = off, the m-POT marginal)")
    p.add_argument("--plan_weights", type=int, default=0,
                   help="WARMPOT (1 = on): the source cross-entropy is weighted by the row sums of the plan, "
                        "normalised to sum 1 (0 = off, the plain mean of m-POT)")
    _common(p, ("DeepDA", "office"))
    add_rule_args(p)
    return p


def office_finalize(a):
    if a.dset == "visda":
        a.s, a.t = a.s or "train", a.t or "validation"
    a.s, a.t = a.s or "Art", a.t or "Clipart"
    if a.rule == "cluster" and a.K == 0:
        a.K = N_CLASSES[a.dset]
    return a


def office_fields(a):
    task = f"{a.s[0]}2{a.t[0]}" if a.dset == "office-home" else "S2R"
    return [("ds", a.dset), ("task", task), ("pda", a.n_shared or None), ("m", a.m), ("k", a.k),
            ("sp", a.src_prior if a.src_prior != "uniform" else None), ("cap", a.src_capacity if a.src_capacity != "none" else None), ("leak", a.src_leak or None),
            ("pf", a.probe_floor if "probe" in (a.src_prior, a.src_capacity) and a.probe_floor != 0.05 else None),
            ("pool", a.pool_k or None), ("nm", a.norm_mass or None), ("fill", a.fill_start or None),
            ("fm", a.fill_mass if a.fill_start and a.fill_mass != "formula" else None),
            ("fr", a.fill_ramp if a.fill_start and a.fill_ramp != 0.2 else None),
            ("fw", a.fill_window if a.fill_start and a.fill_window != 500 else None),
            ("ff", a.fill_floor if a.fill_start and a.fill_floor != 0.05 else None),
            ("nck", a.nc_k or None), ("ncr", a.nc_refresh if a.nc_k and a.nc_refresh else None),
            ("ncg", 1 if a.nc_k and a.nc_gate else None), ("cgt", a.cg_tau or None),
            ("cgk", a.cg_k if a.cg_tau and a.cg_k != 10 else None),
            ("tvk", a.tv_k or None), ("tvs", a.tv_self if a.tv_k else None),
            ("tvcap", a.tv_cap if a.tv_cap != "none" else None), ("tvkap", a.tv_kappa if a.tv_cap == "box" else None),
            ("tvleak", a.tv_leak if a.tv_cap == "coh2" else None),
            ("dp", a.dist_power if a.dist_power != 2 else None), ("lsm", 1 if a.label_log == "logsoftmax" else None),
            ("srcb", a.src_beta or None),
            ("pw", 1 if a.plan_weights else None)] + \
        rule_name_fields(a) + \
        [("e1", a.eta1), ("e2", a.eta2), ("e3", a.eta3), ("it", a.iters), ("bn", a.bottleneck),
         ("tc", a.test_10crop), ("aug", a.aug if a.aug != "rrc" else None),
         ("w", "v2" if a.weights == "IMAGENET1K_V2" else None),
         ("amp", 1 if a.amp else None), ("seed", a.seed), ("tag", a.tag)]


# ------------------------------------------------------------------------------- deep generative model
def dgm_parser():
    p = argparse.ArgumentParser(description="mini-batch OT generative model (CIFAR-10 / CelebA)")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "celeba"])
    p.add_argument("--data_dir", default=os.path.join(REPO, "data"))
    p.add_argument("--m", type=int, default=100)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100, help="multiplied by k, as in the reference")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--fid_every", type=int, default=10, help="epochs between FID evaluations")
    p.add_argument("--fid_n", type=int, default=11000, help="generated images per FID evaluation")
    p.add_argument("--num_workers", type=int, default=8)
    _common(p, ("DeepGM",))
    add_rule_args(p)
    p.set_defaults(rule="fixed", mass=0.7)
    return p


def dgm_finalize(a):
    if a.rule == "cluster" and a.K == 0:
        a.K = 10
    return a


def dgm_fields(a):
    return [("ds", a.dataset), ("m", a.m), ("k", a.k)] + rule_name_fields(a) + \
        [("lat", a.latent), ("lr", a.lr), ("ep", a.epochs), ("seed", a.seed), ("tag", a.tag)]


# ------------------------------------------------------------------------------- gradient flow
def flow_parser():
    p = argparse.ArgumentParser(description="mini-batch OT gradient flow (Feydy et al. shapes)")
    p.add_argument("--n", type=int, default=1000, help="particles per measure")
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--k", type=int, default=4, help="k x k mini-batch pairs per step")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--T", type=float, default=5.0, help="flow time; steps = T / lr")
    p.add_argument("--eval_every", type=int, default=250)
    _common(p, ("GradientFlow",))
    add_rule_args(p)
    p.set_defaults(rule="fixed", mass=0.8)
    return p


def flow_finalize(a):
    if a.rule == "cluster" and a.K == 0:
        a.K = 8
    return a


def flow_fields(a):
    return [("n", a.n), ("m", a.m), ("k", a.k)] + rule_name_fields(a) + \
        [("lr", a.lr), ("T", a.T), ("seed", a.seed), ("tag", a.tag)]


# ------------------------------------------------------------------------------- color transfer
def color_parser():
    p = argparse.ArgumentParser(description="mini-batch OT color transfer")
    p.add_argument("--source", default="ocean_day.jpg", help="file in src/ColorTransfer/images")
    p.add_argument("--target", default="ocean_sunset.jpg")
    p.add_argument("--n_colors", type=int, default=3000, help="K-means palette size per image")
    p.add_argument("--m", type=int, default=100)
    p.add_argument("--k", type=int, default=1, help="k x k mini-batch pairs per step")
    p.add_argument("--T", type=int, default=10000, help="steps")
    _common(p, ("ColorTransfer",))
    add_rule_args(p)
    p.set_defaults(rule="fixed", mass=0.9)
    return p


def color_finalize(a):
    if a.rule == "cluster" and a.K == 0:
        a.K = 8
    return a


def color_fields(a):
    pair = f"{os.path.splitext(a.source)[0]}-{os.path.splitext(a.target)[0]}"
    return [("pair", pair), ("nc", a.n_colors), ("m", a.m), ("k", a.k)] + rule_name_fields(a) + \
        [("T", a.T), ("seed", a.seed), ("tag", a.tag)]


APPS = {
    "digits": (digits_parser, digits_finalize, digits_fields, "src/DeepDA/digits.py"),
    "office": (office_parser, office_finalize, office_fields, "src/DeepDA/office.py"),
    "dgm": (dgm_parser, dgm_finalize, dgm_fields, "src/DeepGM/train.py"),
    "flow": (flow_parser, flow_finalize, flow_fields, "src/GradientFlow/flow.py"),
    "color": (color_parser, color_finalize, color_fields, "src/ColorTransfer/transfer.py"),
}


def parse(app, argv=None):
    parser, finalize, _, _ = APPS[app]
    return finalize(parser().parse_args(argv))


def fields(app, args):
    return APPS[app][2](args)


def run_dir(app, argv):
    a = parse(app, argv)
    return os.path.join(a.out_root, run_name(fields(app, a)))


def script(app):
    return os.path.join(REPO, APPS[app][3])

"""Pieces shared by the digits and Office-Home / VisDA trainers.

Sampler, image lists, transforms, networks and the LR schedule are copied from the m-POT
reference code (UT-Austin-Data-Science-Group/Mini-batch-OT, itself from JUMBOT) so that the
protocol matches the published baselines.  ``transport_step`` is the one place where a
transport rule meets the network.
"""
import contextlib
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from apot.rules import Batch  # noqa: E402


# ---------------------------------------------------------------- sampler (stratified source)
class BalancedBatchSampler(torch.utils.data.sampler.BatchSampler):
    """m // C samples of every class per batch; the remainder goes to classes drawn at random.
    probs (indexed by class label) replaces the uniform class shares: a class gets
    floor(batch_size * p) samples and the remainder is drawn by the fractional parts."""

    def __init__(self, labels, batch_size, probs=None):
        labels = np.asarray(labels)
        self.classes = sorted(set(labels.tolist()))
        n_classes = len(self.classes)
        self._n_samples, self._n_remain = divmod(batch_size, n_classes)
        if self._n_samples == 0:
            raise ValueError(f"batch_size should be bigger than the number of classes, got {batch_size}")
        self._class_iters = [InfiniteSliceIterator(np.where(labels == c)[0], c) for c in self.classes]
        self._n_batches = len(labels) // batch_size
        if self._n_batches == 0:
            raise ValueError(f"Dataset is not big enough to generate batches with size {batch_size}")
        self._batch_size, self._want = batch_size, None
        if probs is not None:
            self.set_probs(probs)

    def set_probs(self, probs):
        """Class shares of the batches drawn from now on (the sampler runs in the main process)."""
        p = np.asarray(probs, dtype=np.float64)[self.classes]
        self._want = self._batch_size * p / p.sum()

    def _counts(self):
        n = np.floor(self._want).astype(int)
        r = int(round(self._want.sum())) - n.sum()
        if r > 0:
            frac = self._want - n
            n[np.random.choice(len(n), r, replace=False, p=frac / frac.sum())] += 1
        return n

    def __iter__(self):
        for _ in range(self._n_batches):
            indices = []
            if self._want is None:
                add_class = set(np.random.choice(self.classes, self._n_remain, replace=False))
                for it in self._class_iters:
                    indices.extend(it.get(self._n_samples + (1 if it.class_ in add_class else 0)))
            else:
                for it, n in zip(self._class_iters, self._counts()):
                    if n:
                        indices.extend(it.get(n))
            np.random.shuffle(indices)
            yield indices
        for it in self._class_iters:
            it.reset()

    def __len__(self):
        return self._n_batches


class InfiniteSliceIterator:
    def __init__(self, array, class_):
        self.array, self.i, self.class_ = array, 0, class_

    def reset(self):
        self.i = 0

    def get(self, n):
        len_ = len(self.array)
        if len_ < n:
            self.reset()
            np.random.shuffle(self.array)
            mul, rest = divmod(n, len_)
            return np.concatenate((np.tile(self.array, mul), self.array[:rest]))
        if len_ - self.i < n:
            self.reset()
        if self.i == 0:
            np.random.shuffle(self.array)
        i = self.i
        self.i += n
        return self.array[i: self.i]


@contextlib.contextmanager
def bn_stats_frozen(net):
    """Forward in train mode (batch statistics) without moving the BatchNorm running statistics."""
    bns = [m for m in net.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, v in zip(bns, momenta):
            m.momentum = v


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


# ---------------------------------------------------------------- image lists and transforms
class ImageList(Dataset):
    """Lines '<path> <label>'; paths in the lists start with '/data/...', resolved from root."""

    def __init__(self, lines, root=".", transform=None):
        self.imgs = []
        for line in lines:
            p, y = line.split()
            self.imgs.append((os.path.join(root, p.lstrip("/")), int(y)))
        self.transform = transform

    def __getitem__(self, i):
        path, y = self.imgs[i]
        with open(path, "rb") as f, Image.open(f) as img:
            img = img.convert("RGB")
        return (self.transform(img) if self.transform else img), y

    def __len__(self):
        return len(self.imgs)


class Indexed(Dataset):
    """Wraps a dataset so that every item also carries its position: (x, y, i)."""

    def __init__(self, ds):
        self.ds = ds

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y, i

    def __len__(self):
        return len(self.ds)


class NeighbourConsensus:
    """Prediction bank over the target set and a fixed neighbour graph (nb[j] = the k nearest target images of j).

    consensus(idx, pred) stores the model's current predictions of the batch and returns, for every batch image,
    the mean of its own prediction and the stored predictions of its neighbours (neighbours not seen yet are
    left out).  The bank holds the model's raw predictions, never the consensus, so nothing is smoothed twice.
    With refresh() the graph is rebuilt from the features the model gave each image the last time it was seen."""

    def __init__(self, nb, n_classes, feat_dim=0, device="cuda"):
        self.nb = torch.as_tensor(np.asarray(nb), dtype=torch.long, device=device)
        n = self.nb.shape[0]
        self.bank = torch.zeros(n, n_classes, device=device)
        self.seen = torch.zeros(n, dtype=torch.bool, device=device)
        self.feat = torch.zeros(n, feat_dim, device=device) if feat_dim else None

    @torch.no_grad()
    def consensus(self, idx, pred, feat=None):
        idx, pred = idx.to(self.bank.device), pred.detach().float()
        self.bank[idx] = pred
        self.seen[idx] = True
        if self.feat is not None and feat is not None:
            self.feat[idx] = feat.detach().float()
        nb = self.nb[idx]
        ok = self.seen[nb].unsqueeze(-1).float()
        return (pred + (self.bank[nb] * ok).sum(1)) / (1 + ok.sum(1))

    @torch.no_grad()
    def refresh(self):
        """Rebuild the graph from the stored model features (cosine); False if some image was never seen."""
        if self.feat is None or not bool(self.seen.all()):
            return False
        f = F.normalize(self.feat, dim=1)
        sim = f @ f.t()
        sim.fill_diagonal_(-float("inf"))
        self.nb = sim.topk(self.nb.shape[1], dim=1).indices
        return True

    @torch.no_grad()
    def gate(self, ys, q, fixed_vote, penalty=100.0):
        """Agreement gate.  A pair (source i, target j) may carry mass only if the class of i is the label that BOTH
        the current consensus q_j and the fixed vote (made once, before training) give to j.
        Returns the penalty matrix to add to the plan cost and the largest mass the allowed pairs can carry
        (class overlap between the source batch and the agreed target labels)."""
        cur = q.argmax(1)
        ok = cur == fixed_vote
        allowed = (ys[:, None] == cur[None, :]) & ok[None, :]
        n_cls = q.shape[1]
        ns = torch.bincount(ys, minlength=n_cls)
        nt = torch.bincount(cur[ok], minlength=n_cls)
        return penalty * (~allowed).float(), float(torch.minimum(ns, nt).sum()) / max(len(ys), q.shape[0])

    @torch.no_grad()
    def stats(self, labels=None, shared=None, fixed_vote=None):
        """Bank diagnostics.  Label-free: classes in effect among the predicted labels.  With target labels
        (scoring only): accuracy of the bank and of its consensus, neighbour purity, predictions on absent classes."""
        pred = self.bank.argmax(1)
        ok = self.seen[self.nb].unsqueeze(-1).float()
        cons = ((self.bank + (self.bank[self.nb] * ok).sum(1)) / (1 + ok.sum(1))).argmax(1)
        h = torch.bincount(pred[self.seen], minlength=self.bank.shape[1]).float()
        h = h[h > 0] / h.sum().clamp(min=1)
        out = {"seen": float(self.seen.float().mean()), "classes_eff": float(torch.exp(-(h * h.log()).sum()))}
        if labels is not None:
            y = torch.as_tensor(labels, device=pred.device)
            out.update(bank_acc=float((pred == y).float().mean()), cons_acc=float((cons == y).float().mean()),
                       purity=float((y[self.nb] == y[:, None]).float().mean()))
            if shared is not None:
                sh = torch.as_tensor(shared, device=pred.device)
                cnt, true = torch.bincount(pred, minlength=len(sh)).float(), torch.bincount(y, minlength=len(sh)).float()
                out.update(pred_absent=float((~sh[pred]).float().mean()), cons_absent=float((~sh[cons]).float().mean()),
                           kept=int(((cnt >= 0.25 * true) & sh).sum()))
        if fixed_vote is not None:  # agreement gate: how often the two votes agree, and how right each side is
            ag = cons == fixed_vote
            out["agree"] = float(ag.float().mean())
            if labels is not None:
                out.update(fixed_acc=float((fixed_vote == y).float().mean()),
                           agreed_right=float((cons[ag] == y[ag]).float().mean()) if bool(ag.any()) else 0.0,
                           blocked_right=float((cons[~ag] == y[~ag]).float().mean()) if bool((~ag).any()) else 0.0)
        return out


@torch.no_grad()
def confidence_gate(ys, vote, conf, tau, n_classes, penalty=100.0):
    """Confidence gate.  A target image whose fixed vote (made once, before training) has confidence >= tau may only
    be matched to source images of the voted class; every other target image keeps the plain cost.
    Returns the penalty matrix to add to the plan cost and the largest mass the allowed pairs can carry.
    With no confident image the penalty is zero and the limit is 1: the plan is the plain m-POT plan."""
    trusted = conf >= tau
    blocked = trusted[None, :] & (ys[:, None] != vote[None, :])
    ns = torch.bincount(ys, minlength=n_classes)
    nt = torch.bincount(vote[trusted], minlength=n_classes)
    carry = float((~trusted).sum() + torch.minimum(ns, nt).sum())
    return penalty * blocked.float(), min(1.0, carry / max(len(ys), len(vote)))


class TeacherVote:
    """Running neighbour vote over the target set: one rule at every step, nothing is switched or frozen.

    The store holds the class the model gave to every target image the last time it was in a batch.
    vote(idx, cls) stores the classes of the batch and returns the teacher class of every batch image: the top class of
        w_self x (its own class now) + the stored classes of its k neighbours   (neighbours not seen yet are left out).
    A tie keeps the image's own class.  With w_self = k / 2 an image therefore changes class only when another class
    leads its own class by more than half of the neighbours.  No target label is read."""

    def __init__(self, nb, n_classes, w_self, device="cuda"):
        self.nb = torch.as_tensor(np.asarray(nb), dtype=torch.long, device=device)
        self.n_classes, self.w_self = n_classes, float(w_self)
        self.cls = torch.zeros(self.nb.shape[0], dtype=torch.long, device=device)
        self.seen = torch.zeros(self.nb.shape[0], dtype=torch.bool, device=device)
        self.prev = None  # teacher classes at the last stats() call

    @torch.no_grad()
    def _teacher(self, own, nb):
        votes = torch.zeros(len(own), self.n_classes, device=self.cls.device)
        votes.scatter_add_(1, self.cls[nb], self.seen[nb].float())
        votes.scatter_add_(1, own[:, None], torch.full((len(own), 1), self.w_self + 1e-3, device=self.cls.device))
        return votes.argmax(1)

    @torch.no_grad()
    def vote(self, idx, cls):
        idx, cls = idx.to(self.cls.device), cls.detach().to(self.cls.device)
        self.cls[idx] = cls
        self.seen[idx] = True
        return self._teacher(cls, self.nb[idx])

    @torch.no_grad()
    def teacher_all(self):
        """Teacher class of every target image from the store alone (own class = the stored class)."""
        return self._teacher(self.cls, self.nb)

    @torch.no_grad()
    def stats(self, labels=None, shared=None):
        """Store diagnostics over the images seen so far.  Label-free: share of images whose teacher class is not the
        model's class (differ), share whose teacher class changed since the last call (changed).  With target labels
        (scoring only): accuracy of the model's stored classes and of the teacher, target classes kept (predicted for
        at least a quarter of their images), predictions on absent classes."""
        s, teacher = self.seen, self.teacher_all()
        mean = lambda x: float(x[s].float().mean()) if bool(s.any()) else float("nan")
        out = {"seen": float(s.float().mean()), "differ": mean(teacher != self.cls),
               "changed": mean(teacher != self.prev) if self.prev is not None else float("nan")}
        self.prev = teacher.clone()
        if labels is not None:
            y = torch.as_tensor(labels, device=self.cls.device)
            out.update(model_acc=mean(self.cls == y), teacher_acc=mean(teacher == y))
            if shared is not None:
                sh = torch.as_tensor(shared, device=self.cls.device)
                true = torch.bincount(y, minlength=len(sh)).float()
                kept = lambda p: int(((torch.bincount(p[s], minlength=len(sh)).float() >= 0.25 * true) & sh).sum())
                out.update(model_absent=mean(~sh[self.cls]), teacher_absent=mean(~sh[teacher]),
                           model_kept=kept(self.cls), teacher_kept=kept(teacher))
        return out


@torch.no_grad()
def teacher_gate(ys, teacher, n_classes, penalty=100.0):
    """Every target image may only be matched to source images of its teacher class (the confidence gate with every
    image trusted).  Returns the penalty matrix to add to the plan cost and the largest mass the allowed pairs can carry."""
    return confidence_gate(ys, teacher, torch.ones(len(teacher), device=teacher.device), 0.5, n_classes, penalty)


class VoteMarginal:
    """Source marginal and mass read from the running teacher vote (pilot of 9 December 2026).  Label-free; one rule
    at every step.  It sits on top of the teacher gate: a target image is still matched only to its teacher class.

    kind "box":  every source class may send kappa / K (K classes; m-POT is kappa = 1).  No class signal: the
                 capacity only stops binding, so that the gate and the mass decide.          HAND-SET: kappa (2)
    kind "coh2": capacity_c = e x [(1 - leak) x s_c / sum(s) + leak / K] + (1 - e) / K, with
                 s_c = (graph coherence of the claimants of c) ^ 2,
                 coherence_c = mean over the seen images stored as c of the share of their neighbours that are seen and
                 stored as c too, and e = share of the target images seen so far (the capacity is uniform at step 0
                 and moves to the score during the first pass over the target).     HAND-SET: the power 2, leak (0.2)
    Mass asked = expected class overlap of the capacity with a random target batch whose class shares are
                 e x (share of all target images whose stored class equals their teacher class) + (1 - e) x uniform
                 (or x capacity for "coh2"), grown linearly over the first warm_frac of training (floor 0.01).  The
                 shares are NOT normalised: images whose class the vote does not confirm count for no class.
    Mass limit = sum_c min(capacity_c, teacher count_c / m): what the gated pairs of this batch can carry.
    Loss       = <P, M> x warmed(s_ref) / (mass moved): the term keeps the weight it has in m-POT."""

    def __init__(self, tv, kind, kappa=2.0, leak=0.2, s_ref=0.325, warm_frac=0.5):
        if kind not in ("box", "coh2"):
            raise ValueError(f"unknown vote marginal {kind}")
        self.tv, self.kind, self.kappa, self.leak, self.s_ref, self.warm_frac = tv, kind, kappa, leak, s_ref, warm_frac
        self.cap = np.full(tv.n_classes, 1.0 / tv.n_classes)
        self.evid = 0.0
        self.hist = []          # (step, capacity) at every stats() call
        self.asked, self.limit = [], []

    def _count(self, w):
        tv = self.tv
        return torch.zeros(tv.n_classes, dtype=torch.double, device=tv.cls.device).scatter_add_(0, tv.cls, w)

    def _warmed(self, s, step, total_steps):
        w = min(1.0, step / max(1.0, self.warm_frac * total_steps))
        return s if w >= 1.0 else max(0.01, s * w)

    @torch.no_grad()
    def step(self, ys, teacher, step, total_steps, m, penalty=100.0):
        """Call AFTER tv.vote() of the batch.  Returns the class capacities, the gate penalty, the mass limit, the
        mass asked and the reference mass of the loss."""
        from scipy.stats import binom
        tv, K = self.tv, self.tv.n_classes
        n = tv.cls.shape[0]
        seen = tv.seen.double()
        ns = float(seen.sum())
        e = ns / n
        if self.kind == "box":
            cap, base = np.full(K, self.kappa / K), np.full(K, 1.0 / K)
        else:
            same = ((tv.cls[tv.nb] == tv.cls[:, None]) & tv.seen[tv.nb]).double().mean(1) * seen
            h, ed = self._count(seen) / max(ns, 1.0), self._count(same) / max(ns, 1.0)
            sc = ((ed / h.clamp_min(1e-12)) ** 2).cpu().numpy()
            sc = sc / max(sc.sum(), 1e-12)
            cap = e * ((1 - self.leak) * sc + self.leak / K) + (1 - e) / K
            base = cap
        confirmed = ((tv.teacher_all() == tv.cls) & tv.seen).double()
        share = e * self._count(confirmed).cpu().numpy() / n + (1 - e) * base
        j = np.arange(m + 1)
        pmf = binom.pmf(j[None, :], m, np.clip(share, 0.0, 1.0)[:, None])
        asked = self._warmed(float((pmf * np.minimum(cap[:, None], j[None, :] / m)).sum()), step, total_steps)
        in_batch = (torch.bincount(ys, minlength=K) > 0).cpu().numpy()
        nt = torch.bincount(teacher, minlength=K).cpu().numpy() / m
        limit = float(np.minimum(cap * in_batch, nt).sum())
        self.cap, self.evid = cap, e
        self.asked.append(asked)
        self.limit.append(limit)
        pen = penalty * (ys[:, None] != teacher.to(ys.device)[None, :]).float()
        return cap, pen, limit, asked, self._warmed(self.s_ref, step, total_steps)

    def stats(self, step, shared=None, true_share=None):
        """Numbers since the last call.  Label-free: seen share, mass asked, mass limit, largest capacity in images
        per batch.  With the list of target classes and their true shares (scoring only): capacity on absent classes,
        the largest capacity of an absent class in images, target classes under the m-POT capacity and under half of
        their true share, the usable share sum_c min(capacity_c, true share_c)."""
        K, cap = self.tv.n_classes, self.cap
        self.hist.append((step, cap.copy()))
        out = {"evid": float(self.evid), "mass_asked": float(np.mean(self.asked)) if self.asked else float("nan"),
               "mass_limit": float(np.mean(self.limit)) if self.limit else float("nan"),
               "cap_max_img": float(cap.max() * K)}
        self.asked, self.limit = [], []
        if shared is not None:
            sh = np.asarray(shared, bool)
            absent_any = bool((~sh).any())  # standard DA: no absent class (the max over an empty set would crash)
            out.update(cap_absent=float(cap[~sh].sum() / cap.sum()) if absent_any else 0.0,
                       cap_max_absent_img=float(cap[~sh].max() * K) if absent_any else 0.0,
                       cap_under_uniform=int((cap[sh] < 1.0 / K - 1e-12).sum()))
            if true_share is not None:
                p = np.asarray(true_share, float)
                out.update(cap_starved=int((cap[sh] < 0.5 * p[sh]).sum()), cap_usable=float(np.minimum(cap, p).sum()))
        return out


class ResizeImage:
    def __init__(self, size):
        self.size = (int(size), int(size))

    def __call__(self, img):
        th, tw = self.size
        return img.resize((th, tw))


class PlaceCrop:
    def __init__(self, size, start_x, start_y):
        self.size = (int(size), int(size))
        self.start_x, self.start_y = start_x, start_y

    def __call__(self, img):
        th, tw = self.size
        return img.crop((self.start_x, self.start_y, self.start_x + tw, self.start_y + th))


class ForceFlip:
    def __call__(self, img):
        return img.transpose(Image.FLIP_LEFT_RIGHT)


_NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def image_train(resize_size=256, crop_size=224):
    return transforms.Compose([ResizeImage(resize_size), transforms.RandomResizedCrop(crop_size),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(), _NORM])


def image_test(resize_size=256, crop_size=224):
    c = (resize_size - crop_size - 1) / 2
    return transforms.Compose([ResizeImage(resize_size), PlaceCrop(crop_size, c, c), transforms.ToTensor(), _NORM])


def image_train_crop(resize_size=256, crop_size=224):
    """Training augmentation of the m-POT / BA3US partial-DA code (no random resizing)."""
    return transforms.Compose([transforms.Resize((resize_size, resize_size)), transforms.RandomCrop(crop_size),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(), _NORM])


def image_test_center(resize_size=256, crop_size=224):
    """Test transform of the m-POT / BA3US partial-DA code."""
    return transforms.Compose([transforms.Resize((resize_size, resize_size)), transforms.CenterCrop(crop_size),
                               transforms.ToTensor(), _NORM])


def image_test_10crop(resize_size=256, crop_size=224):
    first, center, last = 0, (resize_size - crop_size - 1) / 2, resize_size - crop_size - 1
    starts = [(first, first), (last, last), (last, first), (first, last), (center, center)]
    out = []
    for flip in (True, False):
        for sx, sy in starts:
            t = [ResizeImage(resize_size)] + ([ForceFlip()] if flip else []) + \
                [PlaceCrop(crop_size, sx, sy), transforms.ToTensor(), _NORM]
            out.append(transforms.Compose(t))
    return out


# ---------------------------------------------------------------- networks
def init_weights(m):
    name = m.__class__.__name__
    if name.find("Conv2d") != -1 or name.find("ConvTranspose2d") != -1:
        nn.init.kaiming_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    elif name.find("BatchNorm") != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
    elif name.find("Linear") != -1:
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class ResNetFc(nn.Module):
    """ResNet-50 + bottleneck + new classifier; forward returns (features, logits)."""

    def __init__(self, class_num, bottleneck_dim=512, weights="IMAGENET1K_V1"):
        super().__init__()
        r = models.resnet50(weights=weights)
        self.feature_layers = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2,
                                            r.layer3, r.layer4, r.avgpool)
        self.bottleneck = nn.Linear(r.fc.in_features, bottleneck_dim)
        self.bottleneck.apply(init_weights)
        self.fc = nn.Linear(bottleneck_dim, class_num)
        self.fc.apply(init_weights)

    def forward(self, x):
        x = self.bottleneck(self.feature_layers(x).flatten(1))
        return x, self.fc(x)

    def get_parameters(self):
        return [{"params": self.feature_layers.parameters(), "lr_mult": 1, "decay_mult": 2},
                {"params": self.bottleneck.parameters(), "lr_mult": 10, "decay_mult": 2},
                {"params": self.fc.parameters(), "lr_mult": 10, "decay_mult": 2}]


def inv_lr_scheduler(optimizer, iter_num, gamma, power, lr=0.001, weight_decay=0.0005):
    lr = lr * (1 + gamma * iter_num) ** (-power)
    for g in optimizer.param_groups:
        g["lr"] = lr * g["lr_mult"]
        g["weight_decay"] = weight_decay * g["decay_mult"]
    return optimizer


def weights_init_digits(m):
    name = m.__class__.__name__
    if name.find("Conv") != -1:
        m.weight.data.normal_(0.0, 0.02)
    elif name.find("BatchNorm") != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)
    elif name.find("Linear") != -1:
        m.weight.data.normal_(0.0, 0.1)
        m.bias.data.fill_(0)


class Classifier1(nn.Module):
    def __init__(self, nclass=10, in_feature=128):
        super().__init__()
        self.fc = nn.Linear(in_feature, nclass)

    def forward(self, x):
        return self.fc(x)


class SVHNGenerator(nn.Module):
    def __init__(self, input_channel=3):
        super().__init__()
        ch = [input_channel, 32, 32, 64, 64, 128, 128]
        self.convs = nn.ModuleList([nn.Conv2d(ch[i], ch[i + 1], 3, 1, 1) for i in range(6)])
        self.bns = nn.ModuleList([nn.BatchNorm2d(ch[i + 1]) for i in range(6)])
        self.linear1 = nn.Linear(128 * 4 * 4, 128)

    def forward(self, x):
        h = x
        for i in range(6):
            h = F.relu(self.bns[i](self.convs[i](h)))
            if i % 2 == 1:
                h = F.max_pool2d(h, kernel_size=2, stride=2)
        return torch.sigmoid(self.linear1(h.flatten(1)))


class USPSGenerator(nn.Module):
    def __init__(self, input_channel=1):
        super().__init__()
        self.c1 = nn.Conv2d(input_channel, 32, kernel_size=5, stride=1, padding=0)
        self.c2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=0)
        self.c3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=0)
        self.linear1 = nn.Linear(128 * 4 * 4, 128)
        self.bn1, self.bn2, self.bn3 = nn.BatchNorm2d(32), nn.BatchNorm2d(64), nn.BatchNorm2d(128)

    def forward(self, x):
        h = F.max_pool2d(F.relu(self.bn1(self.c1(x))), kernel_size=2, stride=2)
        h = F.relu(self.bn2(self.c2(h)))
        h = F.max_pool2d(F.relu(self.bn3(self.c3(h))), kernel_size=2, stride=2)
        return torch.sigmoid(self.linear1(h.flatten(1)))


# ---------------------------------------------------------------- the transport step
def jdot_cost(g_s, g_t, ys, logits_t, n_classes, eta1, eta2, dist_power=2, log_softmax=False):
    """DeepJDOT / JUMBOT ground cost: eta1 ||g(x_s) - g(x_t)||^2 + eta2 CE(y_s, f(g(x_t))).
    dist_power = 1: the plain distance ||g(x_s) - g(x_t)|| (WARMPOT's cost).
    log_softmax: CE from log_softmax(logits) (WARMPOT's code) instead of log(softmax + 1e-10)."""
    pred_t = F.softmax(logits_t.float(), 1)
    ys_oh = F.one_hot(ys, num_classes=n_classes).float()
    M_embed = torch.cdist(g_s.float(), g_t.float())
    if dist_power == 2:
        M_embed = M_embed ** 2
    logp = torch.log_softmax(logits_t.float(), 1) if log_softmax else torch.log(pred_t + 1e-10)
    M_sce = -torch.mm(ys_oh, logp.t())
    agree = torch.mm(ys_oh, pred_t.t())  # p(x)^T q(z) for the AOT cost
    return eta1 * M_embed + eta2 * M_sce, M_embed, agree, pred_t


def label_cost(ys, prob, n_classes):
    """CE(y_s, prob_t) for every source/target pair, as in jdot_cost but for any target probabilities."""
    return -torch.mm(F.one_hot(ys, num_classes=n_classes).float(), torch.log(prob.float() + 1e-10).t())


def transport_step(rule, M, ys, yt, pred_t, g_s, g_t, step, total_steps, masslog, k_idx=0,
                   M_embed=None, agree=None, aot_alpha=0.0, aot_beta=0.0, norm_mass=0.0, cap=None, M_plan=None,
                   mass_cap=None, mass_req=None, loss_ref=None, src_beta=0.0, return_plan=False):
    """Choose the plan for one batch pair with `rule` and return the transport loss <P, M>
    (or <P, C_signed> for the AOT rule).  Logs the moved mass and, when target labels are
    available, the batch overlap and cross-class mass.
    norm_mass > 0 rescales the loss by norm_mass / (mass moved), with the rule's warm-up applied
    to norm_mass: the term then weighs as much as under a fixed mass norm_mass, whatever is moved.
    cap (one value per class): class capacities of the source marginal.  The samples of class c share
    cap[c] instead of holding 1/m each; the sampler and the source loss are untouched.
    M_plan: cost the PLAN is solved on when it differs from M (neighbour-consensus cost); the loss stays <P, M>.
    mass_cap: upper limit on the mass of this batch (agreement gate; rules built on Rule.plan).
    mass_req: mass asked for this batch, already warmed; it replaces the rule's own mass (rules built on Rule.plan).
    loss_ref: the loss is rescaled by loss_ref / (mass moved): the term weighs as much as under the mass loss_ref.
    src_beta > 0 (WARMPOT): every source sample holds 1 / (n_s src_beta), so the source marginal sums to 1 / src_beta.
    return_plan: also return the plan as a tensor (WARMPOT weights the source loss by its row sums)."""
    need = set(rule.needs)
    C_signed_t = None
    if "C_signed" in need:
        C_signed_t = aot_alpha * M_embed - aot_beta * agree
    ys_np = ys.cpu().numpy() if ys is not None else None
    if M.shape[0] != M.shape[1]:  # source pool (more source than target samples): a source sample holds as much as a target one
        a = np.full(M.shape[0], 1.0 / M.shape[1])
    elif cap is not None:
        a = np.asarray(cap, dtype=np.float64)[ys_np] / np.bincount(ys_np, minlength=len(cap))[ys_np]
    elif src_beta > 0:  # WARMPOT: ot.unif(n_s) / beta
        a = np.full(M.shape[0], 1.0 / (M.shape[0] * src_beta))
    else:
        a = None
    b = Batch(
        C=(M if M_plan is None else M_plan).detach().double().cpu().numpy(),
        ys=ys_np,
        yt=yt.cpu().numpy() if ("yt" in need and yt is not None) else None,
        pt=pred_t.detach().cpu().numpy() if "pt" in need else None,
        fs=g_s.detach().float().cpu().numpy() if "fs" in need else None,
        ft=g_t.detach().float().cpu().numpy() if "ft" in need else None,
        C_signed=C_signed_t.detach().double().cpu().numpy() if C_signed_t is not None else None,
        a=a, mass_cap=mass_cap, mass_req=mass_req,
        step=step, total_steps=total_steps,
    )
    t0 = time.perf_counter()
    P, info = rule.plan(b)
    ms = 1000 * (time.perf_counter() - t0)
    if masslog is not None:
        masslog.add(step, P, info, b.C, ms, b.ys, yt.cpu().numpy() if yt is not None else None, k=k_idx, a=b.a)
    P_t = torch.from_numpy(P).float().to(M.device)
    cost = C_signed_t if rule.loss_on_signed else M
    loss = torch.sum(P_t * cost.float())
    if norm_mass > 0:
        loss = loss * (rule._warmed(norm_mass, b) / max(float(P.sum()), 1e-12))
    if loss_ref is not None:
        loss = loss * (loss_ref / max(float(P.sum()), 1e-12))
    if "loss_scale" in info:  # fill-rate sampler: the term keeps the weight of the base (m-POT) mass
        loss = loss * info["loss_scale"]
    if return_plan:
        return loss, P_t
    return loss

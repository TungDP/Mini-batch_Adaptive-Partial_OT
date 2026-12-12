"""Target class shares from a fixed model, estimated once before training (no target label is read).

Fixed model: the frozen ImageNet ResNet-50 that every run starts from, plus a linear classifier fitted on
its features of the source domain.  The model being trained never touches the estimate, so there is no
feedback between the estimate and the training.

    hard  histogram of the predicted target labels       -> class shares of the source sampler
    soft  mean predicted class probability on the target -> target side of the mass formula
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import models

from common import ImageList, image_test_center

KNN_BLOCK_ABOVE = 20000  # target_knn: targets larger than this are processed in row blocks (memory); smaller ones as before
KNN_BLOCK = 4096


@torch.no_grad()
def _features(lines, root, net, num_workers):
    out = [net(x.cuda(non_blocking=True)).float().cpu().numpy()
           for x, _ in DataLoader(ImageList(lines, root, image_test_center()), batch_size=128, num_workers=num_workers)]
    f = np.concatenate(out).astype(np.float64)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def target_knn(tgt_lines, root, k, weights="IMAGENET1K_V1", num_workers=6):
    """k nearest target neighbours of every target image (cosine, frozen ImageNet ResNet-50 features).
    Built once before training; no label is read and the model being trained never touches it."""
    net = models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net = net.cuda().eval()
    f = torch.from_numpy(_features(tgt_lines, root, net, num_workers)).cuda()
    del net
    n = f.shape[0]
    if n > KNN_BLOCK_ABOVE:  # large targets (VisDA, 55k images: the full n x n matrix needs 12 GB): rows in blocks
        nb = np.empty((n, k), dtype=np.int64)
        for i in range(0, n, KNN_BLOCK):
            sim = f[i:i + KNN_BLOCK] @ f.t()
            rows = torch.arange(sim.shape[0], device=sim.device)
            sim[rows, rows + i] = -float("inf")
            nb[i:i + KNN_BLOCK] = sim.topk(k, dim=1).indices.cpu().numpy()
            del sim
        del f
        torch.cuda.empty_cache()
        return nb
    sim = f @ f.t()  # the path of every run so far (all targets under KNN_BLOCK_ABOVE images)
    sim.fill_diagonal_(-float("inf"))
    nb = sim.topk(k, dim=1).indices.cpu().numpy()
    del f, sim
    torch.cuda.empty_cache()
    return nb


def fixed_vote(src_lines, tgt_lines, n_classes, root, k, weights="IMAGENET1K_V1", num_workers=6, return_conf=False):
    """Neighbour graph and fixed vote of every target image, made once before training (no target label is read).
    Fixed model = frozen ImageNet ResNet-50 features + linear classifier fitted on the source.  The vote of image j is
    the top class of the mean predicted probability over j and its k nearest target neighbours.
    return_conf: also return the confidence of every vote = that mean probability of the top class."""
    from scipy.special import softmax
    from sklearn.linear_model import LogisticRegression

    net = models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net = net.cuda().eval()
    fs, ft = _features(src_lines, root, net, num_workers), _features(tgt_lines, root, net, num_workers)
    del net
    torch.cuda.empty_cache()
    f = torch.from_numpy(ft).cuda()
    sim = f @ f.t()
    sim.fill_diagonal_(-float("inf"))
    nb = sim.topk(k, dim=1).indices.cpu().numpy()
    del f, sim
    torch.cuda.empty_cache()
    ys = np.array([int(l.split()[1]) for l in src_lines])
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(fs, ys)
    z = np.full((len(ft), n_classes), -np.inf)
    z[:, clf.classes_] = clf.decision_function(ft)
    p = softmax(z, 1)
    pbar = (p + p[nb].sum(1)) / (k + 1)
    if return_conf:
        return nb, pbar.argmax(1), pbar.max(1)
    return nb, pbar.argmax(1)


def probe_class_shares(src_lines, tgt_lines, n_classes, root, weights="IMAGENET1K_V1", num_workers=6):
    from scipy.special import softmax
    from sklearn.linear_model import LogisticRegression

    net = models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()
    net = net.cuda().eval()
    fs, ft = _features(src_lines, root, net, num_workers), _features(tgt_lines, root, net, num_workers)
    del net
    torch.cuda.empty_cache()
    ys = np.array([int(l.split()[1]) for l in src_lines])
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(fs, ys)
    z = np.zeros((len(ft), n_classes))
    z[:, clf.classes_] = clf.decision_function(ft)
    if len(clf.classes_) < n_classes:
        z[:, np.setdiff1d(np.arange(n_classes), clf.classes_)] = -np.inf
    pred = z.argmax(1)
    return np.bincount(pred, minlength=n_classes) / len(pred), softmax(z, 1).mean(0), pred

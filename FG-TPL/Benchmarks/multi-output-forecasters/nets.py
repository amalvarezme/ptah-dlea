"""Neural forecasters with and without the extra inputs.  PYTHONPATH=. python nets.py OUT.npz MODEL...

Every net adds a core to the same linear highway on the unemployment window, and starts from the highway alone:
- lstnet: convolution, GRU and seasonal GRU with economy and group embeddings (the design of the companion PSANH study, rewritten here);
- itransformer: one token for each series, attention between series;
- timexer: patches of the unemployment rate as tokens, attention to one token for each extra series;
- tsmixer: alternate mixing over time and over series.
Suffixes: "/u" only the unemployment rate; "/x" all inputs; "/m" all inputs and the paths of all the series as targets."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import common as cm
import numpy as np
import torch
from joblib import Parallel, delayed
from torch import nn

SEEDS, EPOCHS, W = (0, 1, 2), 150, 32
HIDE, SPARED = float(os.environ.get("HIDE", .15)), os.environ.get("SPARE_TOTAL") == "1"  # SPARE_TOTAL=1: the training of every result stored before full.json of L159


class Net(nn.Module):
    def __init__(self, kind, channels, countries, regions, outputs):
        super().__init__()
        self.kind, self.outputs, c = kind, outputs, channels
        self.country, self.region = nn.Embedding(countries, 8), nn.Embedding(regions, 4)
        nn.init.normal_(self.country.weight, std=.05)
        self.highway = nn.Linear(cm.L - 1 + 1 + 4, cm.H)
        self.season = nn.Embedding(countries * 4, cm.H)
        nn.init.zeros_(self.season.weight)
        self.drop = nn.Dropout(.2)
        layer = lambda: nn.TransformerEncoderLayer(W, 4, 2 * W, .2, batch_first=True, norm_first=True)
        if kind == "lstnet":
            self.conv, self.gru, self.skip = nn.Conv1d(2 * c + 1, W, 3, padding=1), nn.GRU(W, W, batch_first=True), nn.GRU(W, W // 2, batch_first=True)
            width = W + 4 * (W // 2) + c
        elif kind == "itransformer":
            self.token, self.name, self.enc, width = nn.Linear(2 * cm.L + 1, W), nn.Parameter(.02 * torch.randn(c, W)), nn.TransformerEncoder(layer(), 2, enable_nested_tensor=False), W
        elif kind == "timexer":
            self.patch, self.pos, self.glob = nn.Linear(4, W), nn.Parameter(.02 * torch.randn(cm.L // 2 + 1, W)), nn.Linear(2 * cm.L + 1, W)
            self.exo, self.name = nn.Linear(2 * cm.L + 1, W), nn.Parameter(.02 * torch.randn(max(c - 1, 1), W))
            self.enc, self.cross, self.norm = nn.ModuleList([layer() for _ in range(2)]), nn.ModuleList([nn.MultiheadAttention(W, 4, .2, batch_first=True) for _ in range(2)]), nn.ModuleList([nn.LayerNorm(W) for _ in range(2)])
            width = W * (cm.L // 2 + 1)
        else:
            self.inp = nn.Linear(2 * c + 1, W)
            self.time, self.feat = nn.ModuleList([nn.LayerNorm(W) for _ in range(2)]), nn.ModuleList([nn.Sequential(nn.LayerNorm(W), nn.Linear(W, W), nn.ReLU(), nn.Dropout(.2), nn.Linear(W, W)) for _ in range(2)])
            self.mix = nn.ModuleList([nn.Sequential(nn.Linear(cm.L, cm.L), nn.ReLU(), nn.Dropout(.2), nn.Linear(cm.L, cm.L)) for _ in range(2)])
            width = W + c
        self.head = nn.Linear(width + 12 + 4, cm.H * outputs)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def core(self, z, m, level, brk):
        n, both = len(z), torch.cat([z, m, brk[..., None]], 2)
        series = torch.cat([z, m], 1).transpose(1, 2)
        series = torch.cat([series, level[..., None]], 2)
        if self.kind == "lstnet":
            h = self.drop(torch.relu(self.conv(both.transpose(1, 2)))).transpose(1, 2)
            a = self.gru(h)[1][-1]
            s = self.skip(h.reshape(n, cm.L // 4, 4, W).transpose(1, 2).reshape(n * 4, cm.L // 4, W))[1][-1].reshape(n, -1)
            return torch.cat([self.drop(a), self.drop(s), level], 1)
        if self.kind == "itransformer":
            return self.enc(self.token(series) + self.name)[:, 0]
        if self.kind == "timexer":
            p = torch.cat([z[..., 0].reshape(n, -1, 2), m[..., 0].reshape(n, -1, 2)], 2)
            t = torch.cat([self.patch(p), self.glob(series[:, 0])[:, None]], 1) + self.pos
            e = self.exo(series[:, 1:]) + self.name if series.shape[1] > 1 else None
            for enc, cross, norm in zip(self.enc, self.cross, self.norm):
                t = enc(t)
                if e is not None:
                    q = norm(t[:, -1:])
                    t = torch.cat([t[:, :-1], t[:, -1:] + cross(q, e, e, need_weights=False)[0]], 1)
            return t.reshape(n, -1)
        h = self.inp(both)
        for a, b, f in zip(self.time, self.mix, self.feat):
            h = h + b(a(h).transpose(1, 2)).transpose(1, 2)
            h = h + f(h)
        return torch.cat([h.mean(1), level], 1)

    def forward(self, z, m, level, brk, season, country, region):
        s = nn.functional.one_hot(season, 4).float()
        base = self.highway(torch.cat([z[:, :-1, 0], level[:, :1], s], 1)) + self.season(country * 4 + season)
        out = self.head(torch.cat([self.core(z, m, level, brk), self.drop(self.country(country)), self.region(region), s], 1)).reshape(len(z), self.outputs, cm.H)
        return torch.cat([out[:, :1] + base[:, None], out[:, 1:]], 1)


def tensors(d, idx, stats, extra):
    z, m, level, stats = cm.windows(d, idx, stats)
    k = slice(None) if extra else slice(0, 1)
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    return (f(z[..., k]), f(m[..., k]), f(level[:, k]), f(d["brk"][idx]), torch.tensor(d["end"][idx] % 4), torch.tensor(d["country"][idx]), torch.tensor(d["region"][idx])), stats


def targets(d, idx, y, s, multi):
    """Scaled targets [n, series, horizons]; the other series follow the mask of the unemployment rate."""
    out = (y[idx] / s[d["country"][idx]][:, None])[:, None]
    if multi:
        f = d["future"][idx].transpose(0, 2, 1)[:, 1:]
        f = np.where(np.isnan(y[idx])[:, None], np.nan, f)
        out = np.concatenate([out, np.clip(f / (np.nanstd(f, (0, 2), keepdims=True) + 1e-6), -6, 6)], 1)
    return torch.tensor(out, dtype=torch.float32)


def shown(n, channels):
    """1 for each series that a sample keeps and 0 for those hidden whole [n, 1, series]; every series is hidden alike, so none is always there to lean on."""
    keep = (torch.rand(n, 1, channels) > HIDE).float()
    if SPARED:
        keep[..., 0] = 1
    return keep


def train(d, kind, mode, seed, tr, va, epochs):
    torch.manual_seed(seed)
    (idx, y), extra, multi = tr, mode != "u", mode == "m"
    s = cm.scales(d, idx, y)
    x, stats = tensors(d, idx, None, extra)
    t = targets(d, idx, y, s, multi)
    net = Net(kind, x[0].shape[2], len(d["names"]), len(d["regions"]), t.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.03)
    ok, best, chosen, n = ~torch.isnan(t), np.inf, epochs, len(idx)
    if va is not None:
        xv, tv = tensors(d, va[0], stats, extra)[0], targets(d, va[0], va[1], s, False)[:, 0]
        okv = ~torch.isnan(tv)
    for ep in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(n).split(256):
            xb = [a[b] for a in x]
            if extra:
                keep = shown(len(b), xb[0].shape[2])
                xb[0], xb[1], xb[2] = xb[0] * keep, xb[1] * keep, xb[2] * keep[:, 0]
            e = nn.functional.smooth_l1_loss(net(*xb), torch.nan_to_num(t[b]), reduction="none", beta=.5) * ok[b]
            loss = e[:, 0].sum() / ok[b][:, 0].sum().clamp(min=1)
            if multi:
                loss = loss + .3 * e[:, 1:].sum() / ok[b][:, 1:].sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        if va is not None and ep % 3 == 0:
            net.eval()
            with torch.no_grad():
                v = (net(*xv)[:, 0] - tv)[okv].abs().mean().item()
            if v < best:
                best, chosen = v, ep
    return net, chosen, stats, s


def run(name, year, seed, at=None):
    """Forecasts of the year's origins, or of the samples `at`, by a net fitted before that year."""
    torch.set_num_threads(1)
    d, (kind, mode) = cm.load(), name.split("/")
    p = cm.fold(d, year)
    chosen = train(d, kind, mode, seed, p["inner"], p["valid"], EPOCHS)[1]
    net, _, stats, s = train(d, kind, mode, seed, p["train"], None, chosen)
    at, idx = (d, p["test"][0]) if at is None else (at, np.arange(len(at["end"])))
    net.eval()
    with torch.no_grad():
        out = net(*tensors(at, idx, stats, mode != "u")[0])[:, 0].numpy()
    return name, seed, idx, out * s[at["country"][idx]][:, None]


if __name__ == "__main__":
    out, names = sys.argv[1], sys.argv[2:]
    d = cm.load()
    jobs = [(n, y, s) for n in names for y in [*cm.DEV, *cm.TEST] for s in SEEDS]
    pred = {n: np.full((len(SEEDS), *d["y"].shape), np.nan) for n in names}
    for n, s, idx, p in Parallel(20)(delayed(run)(*j) for j in jobs):
        pred[n][s, idx] = p
    np.savez(out, **{n.replace("/", "__"): p for n, p in pred.items()})

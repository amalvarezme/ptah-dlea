"""Forecasts of one case under many masks by a fitted network, with the windows built where the network is evaluated.

`wide.blocks` builds the windows with numpy and sends them to the network in blocks; on a GPU nearly all the time goes in the building.  The steps here are
those of `quarters.build`, `common.windows` and `nets.tensors`, in double precision until the network."""
import numpy as np


def over_windows(forecast, device, size=None):
    """Function (data, case, origins [masks, r], masks [masks, quarters, series]) -> forecasts [masks, r, horizons], from
    `forecast(data, case, windows, presence)`, which takes a block of windows on `device`."""
    import torch

    size, kept = size or (32768 if str(device).startswith("cuda") else 2048), {}
    put = lambda a: torch.as_tensor(np.asarray(a), device=device)  # noqa: E731

    def atoms(d):
        if kept.get("of") is not d["atoms"]:
            kept.update({"of": d["atoms"], "atoms": [put(a) for a in d["atoms"]]})
        return kept["atoms"]

    def values(d, i, back, on):
        last, move, seen = atoms(d)
        (n, r), every, keep, out = back.shape, put(back.astype(np.int64)).reshape(-1), put(on), []
        with torch.no_grad(), torch.device(device):
            for s in range(0, n * r, size):
                b = every[s:s + size]
                m = keep[torch.arange(s, s + len(b), device=device) // r]
                top = torch.where(m[:, 0], last[i], last[b])
                step = torch.where(m[:, 1:], move[i], move[b])
                there = torch.where(torch.cat([m[:, 1:], m[:, :1]], 1), seen[i], seen[b])
                fall = torch.cat([step.flip(1).cumsum(1).flip(1), torch.zeros_like(step[:, :1])], 1)
                x = torch.where(there, top[:, None] - fall, torch.nan)
                out.append(forecast(d, i, x, ~torch.isnan(x)).cpu().numpy())
        return np.concatenate(out).reshape(n, r, -1)
    return values


def quick(net, stats, scale, device, size=None):
    """`over_windows` for a network of nets.py."""
    import torch

    dev, mean, sd = (torch.as_tensor(np.asarray(a, float), device=device) for a in stats)

    def forecast(d, i, x, seen):
        end = torch.full_like(x[:, 0], torch.nan)
        for t in range(x.shape[1]):
            end = torch.where(seen[:, t], x[:, t], end)
        z = torch.nan_to_num(((x - end[:, None]) / dev).clamp(-6, 6)).float()
        level = torch.nan_to_num(((end - mean) / sd).clamp(-4, 4)).float()
        one = lambda a, kind: torch.as_tensor(np.asarray(a[[i]]), dtype=kind, device=device).expand(len(x), *a.shape[1:])  # noqa: E731
        whole = (one(a, torch.int64) for a in (d["end"] % 4, d["country"], d["region"]))
        return net(z, seen.float(), level, one(d["brk"], torch.float32), *whole)[:, 0].double() * scale[d["country"][i]]
    return over_windows(forecast, device, size)

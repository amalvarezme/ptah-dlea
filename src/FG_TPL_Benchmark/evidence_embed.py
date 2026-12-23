"""Sentence embeddings on the GPU.  Runs alone, with an interpreter that has torch and transformers: python evidence_embed.py texts.json out.npy"""
import json
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "intfloat/multilingual-e5-small"


def main(src: str, out: str) -> None:
    texts, dev = json.load(open(src)), "cuda" if torch.cuda.is_available() else "cpu"
    tok, net = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).to(dev).eval()
    order, emb, t0 = sorted(range(len(texts)), key=lambda i: len(texts[i])), np.zeros((len(texts), net.config.hidden_size), "f4"), time.time()
    with torch.no_grad():
        for a in range(0, len(order), 64):
            i = order[a:a + 64]
            b = tok([texts[j] for j in i], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
            h, m = net(**b).last_hidden_state, b["attention_mask"][..., None]
            emb[i] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu().numpy()
    np.save(out, emb)
    print(len(texts), "texts,", round(time.time() - t0, 1), "s,", torch.cuda.get_device_name(0) if dev == "cuda" else "CPU")


if __name__ == "__main__":
    main(*sys.argv[1:3])

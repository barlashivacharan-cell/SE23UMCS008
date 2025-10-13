import os, math, random, argparse
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def iter_lines_from_file(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def iter_lines_from_bookcorpus(split="train", limit=-1):
    try:
        from datasets import load_dataset
    except Exception as e:
        raise RuntimeError("Install 'datasets': pip install datasets") from e

    ds = load_dataset("bookcorpus", split=split, streaming=True)
    print(f"[info] Streaming BookCorpus {split}")

    n = 0
    for row in ds:
        txt = row.get("text", None)
        if not txt: continue
        txt = txt.replace("\r"," ").replace("\t"," ").strip()
        if not txt: continue
        yield txt
        n += 1
        if limit > 0 and n >= limit:
            return

def tok(s):
    s = s.replace("\u2019","'").replace("\u201c",'"').replace("\u201d",'"')
    return [t for t in s.lower().split() if t]

def build_vocab(lines, min_count=5, vocab_size=None, subsample=1e-3):
    cnt = Counter(); total=0
    for line in lines:
        xs = tok(line); cnt.update(xs); total += len(xs)
    vocab = [w for w,c in cnt.items() if c >= min_count]
    vocab.sort(key=lambda w:(-cnt[w], w))
    if vocab_size: vocab = vocab[:vocab_size]
    word2idx = {w:i for i,w in enumerate(vocab)}
    freqs = np.array([cnt[w] for w in vocab], dtype=np.float64)
    unigr = freqs**0.75; unigr /= unigr.sum()
    if subsample > 0:
        total_cnt = sum(cnt[w] for w in vocab)
        f = np.array([cnt[w]/total_cnt for w in vocab])
        discard = 1.0 - np.sqrt(subsample/(f+1e-12))
        discard = np.clip(discard,0.0,1.0)
    else:
        discard = np.zeros(len(vocab))
    print(f"[info] vocab={len(vocab)} total_tokens≈{total}")
    return vocab, word2idx, unigr, discard

def gen_pairs(lines, word2idx, window_size=5, discard=None):
    rng = random.Random(42)
    for line in lines:
        xs = [t for t in tok(line) if t in word2idx]
        if discard is not None and len(discard) > 0:
            xs = [t for t in xs if rng.random() > discard[word2idx[t]]]
        for i,w in enumerate(xs):
            c = word2idx[w]
            win = rng.randint(1,window_size)
            L = max(0, i-win); R = min(len(xs), i+win+1)
            for j in range(L,R):
                if j == i: continue
                yield c, word2idx[xs[j]]

class SkipGramNS(nn.Module):
    def __init__(self, V, D):
        super().__init__()
        self.in_emb = nn.Embedding(V,D)
        self.out_emb = nn.Embedding(V,D)
        nn.init.uniform_(self.in_emb.weight, -0.5/D, 0.5/D)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, center, pos, neg):
        v = self.in_emb(center)
        u_pos = self.out_emb(pos)
        pos_s = (v*u_pos).sum(1)
        pos_loss = torch.log(torch.sigmoid(pos_s)+1e-9)
        u_neg = self.out_emb(neg)
        neg_s = torch.bmm(u_neg, v.unsqueeze(2)).squeeze(2)
        neg_loss = torch.log(torch.sigmoid(-neg_s)+1e-9).sum(1)
        return -(pos_loss+neg_loss).mean()

def batchify(iterable, B):
    buf=[]
    for x in iterable:
        buf.append(x)
        if len(buf)>=B:
            yield buf; buf=[]
    if buf: yield buf

def train(args):
    if args.corpus_path and Path(args.corpus_path).exists():
        print(f"[info] reading: {args.corpus_path}")
        vocab, word2idx, unigr, discard = build_vocab(
            iter_lines_from_file(args.corpus_path),
            args.min_count, args.vocab_size, args.subsample
        )
        lines_for_pairs = iter_lines_from_file(args.corpus_path)
    else:
        print("[info] streaming BookCorpus")
        vocab, word2idx, unigr, discard = build_vocab(
            iter_lines_from_bookcorpus(limit=args.stream_limit),
            args.min_count, args.vocab_size, args.subsample
        )
        lines_for_pairs = iter_lines_from_bookcorpus(limit=args.stream_limit)

    with open("vocab.txt","w",encoding="utf-8") as f:
        f.writelines([w+"\n" for w in vocab])

    V=len(vocab); D=args.embedding_dim
    device=torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model=SkipGramNS(V,D).to(device)
    opt=torch.optim.Adam(model.parameters(), lr=args.lr)
    rng=np.random.default_rng(123)

    step=0
    for ep in range(1, args.epochs+1):
        pairs=gen_pairs(lines_for_pairs, word2idx, args.window_size, discard)
        for batch in batchify(pairs, args.batch_size):
            c=torch.tensor([a for a,_ in batch],dtype=torch.long,device=device)
            p=torch.tensor([b for _,b in batch],dtype=torch.long,device=device)
            neg_idx=rng.choice(np.arange(V), size=(len(batch), args.negatives), p=unigr)
            n=torch.tensor(neg_idx, dtype=torch.long, device=device)
            loss=model(c,p,n)
            opt.zero_grad(); loss.backward(); opt.step()
            step+=1
            if step%args.log_every==0: print(f"[{ep}] step {step} loss {loss.item():.4f}")
        if args.corpus_path and Path(args.corpus_path).exists():
            lines_for_pairs = iter_lines_from_file(args.corpus_path)
        else:
            lines_for_pairs = iter_lines_from_bookcorpus(limit=args.stream_limit)

    E=model.in_emb.weight.detach().cpu().numpy()
    np.save(f"embeddings_{args.model}.npy", E)
    np.savetxt(f"embeddings_{args.model}.txt", E)

    os.makedirs("results", exist_ok=True)
    n=min(500, E.shape[0]); emb2=PCA(n_components=2).fit_transform(E[:n])
    plt.figure(figsize=(10,9))
    plt.scatter(emb2[:,0], emb2[:,1], s=8)
    for i in range(min(n,150)):
        plt.annotate(str(i),(emb2[i,0],emb2[i,1]),fontsize=6,alpha=0.7)
    plt.title("PCA of Word Embeddings"); plt.tight_layout()
    plt.savefig("results/pca_%s.png"%args.model, dpi=160)

def parse_args():
    a=argparse.ArgumentParser()
    a.add_argument("--corpus_path", default=None)  # Use local corpus path if available
    a.add_argument("--stream_limit", type=int, default=-1)
    a.add_argument("--model", default="skipgram", choices=["skipgram","cbow"])
    a.add_argument("--embedding_dim", type=int, default=300)
    a.add_argument("--window_size", type=int, default=5)
    a.add_argument("--negatives", type=int, default=10)
    a.add_argument("--min_count", type=int, default=5)
    a.add_argument("--vocab_size", type=int, default=None)
    a.add_argument("--subsample", type=float, default=1e-3)
    a.add_argument("--epochs", type=int, default=1)
    a.add_argument("--batch_size", type=int, default=1024)
    a.add_argument("--lr", type=float, default=0.002)
    a.add_argument("--log_every", type=int, default=200)
    a.add_argument("--cpu", action="store_true")
    return a.parse_args()

if __name__=="__main__":
    args=parse_args()
    if args.model!="skipgram":
        print("[warn] CBOW branch omitted in this minimal script; forcing skipgram.")
        args.model="skipgram"
    train(args)


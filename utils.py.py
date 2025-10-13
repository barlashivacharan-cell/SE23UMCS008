import string
from collections import Counter
import numpy as np
import random

def preprocess(text):
   
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = [w for w in text.split() if w]
    return words

def build_vocab(lines, min_count=5, vocab_size=None, subsample=1e-3):
   
    cnt = Counter()
    total_tokens = 0
    for line in lines:
        xs = preprocess(line)
        cnt.update(xs)
        total_tokens += len(xs)

    vocab = [w for w, c in cnt.items() if c >= min_count]
    vocab.sort(key=lambda w: (-cnt[w], w))
    if vocab_size:
        vocab = vocab[:vocab_size]

    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for w, i in word2idx.items()}

    freqs = np.array([cnt[w] for w in vocab], dtype=np.float64)
    unigr = freqs ** 0.75
    unigr /= unigr.sum()

    # Subsampling probabilities
    if subsample > 0:
        total_cnt = sum(cnt[w] for w in vocab)
        f = np.array([cnt[w]/total_cnt for w in vocab])
        discard = 1.0 - np.sqrt(subsample / (f + 1e-12))
        discard = np.clip(discard, 0.0, 1.0)
    else:
        discard = np.zeros(len(vocab))

    print(f"[info] vocab={len(vocab)} total_tokens≈{total_tokens}")
    return vocab, word2idx, idx2word, unigr, discard

def generate_training_pairs_skipgram(words_idx, window_size=5, discard=None):
   
    pairs = []
    rng = random.Random(42)
    for i in range(len(words_idx)):
        if discard is not None and rng.random() < discard[words_idx[i]]:
            continue  # Skip subsampled word
        center = words_idx[i]
        win = rng.randint(1, window_size)
        L = max(0, i - win)
        R = min(len(words_idx), i + win + 1)
        for j in range(L, R):
            if j == i: continue
            pairs.append((center, words_idx[j]))
    return pairs

def generate_training_pairs_cbow(words_idx, window_size=5, discard=None):
   
    pairs = []
    rng = random.Random(42)
    for i in range(len(words_idx)):
        if discard is not None and rng.random() < discard[words_idx[i]]:
            continue  # Skip subsampled word
        win = rng.randint(1, window_size)
        L = max(0, i - win)
        R = min(len(words_idx), i + win + 1)
        context = [words_idx[j] for j in range(L, R) if j != i]
        if context:
            pairs.append((context, words_idx[i]))
    return pairs


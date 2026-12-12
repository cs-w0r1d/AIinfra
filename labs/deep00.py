"""Train a tiny causal Transformer from UTF-8 with only Python scalars.

Two examples share a final input token but demand different answers.
Run with --local to make both final hidden states identical by construction.
"""
import argparse
from collections import Counter
from itertools import chain
import math
import random

EXAMPLES = ("A→A", "B→B")
D, FF = 4, 8


def replace(seq, pair, new_id):
    result = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i+1]) == pair:
            result.append(new_id)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return result


def learn(texts, rounds):
    """Count adjacent pairs within each document, breaking ties by smaller ID pair."""
    docs = [list(text.encode('utf-8')) for text in texts]
    rules = []
    for i in range(rounds):
        counts = Counter(pair for doc in docs for pair in zip(doc, doc[1:]))
        if not counts:
            break
        pair = min(counts, key=lambda p: (-counts[p], p))
        rules.append(pair)
        docs = [replace(doc, pair, 256+i) for doc in docs]
    return rules


def encode(text, rules):
    ids = list(text.encode("utf-8"))
    for i, pair in enumerate(rules):
        ids = replace(ids, pair, 256+i)
    return ids


def decode(ids, rules):
    vocab = [bytes([x]) for x in range(256)]
    for a, b in rules:
        vocab.append(vocab[a] + vocab[b])
    return b"".join(vocab[x] for x in ids).decode("utf-8")


class Scalar:
    """Each edge remembers a partial derivative at the current forward pass."""
    __slots__ = ("x", "grad", "edges")

    def __init__(self, x, *edges):
        self.x, self.grad, self.edges = float(x), 0., edges

    def __add__(self, other):
        if isinstance(other, Scalar):
            return Scalar(self.x + other.x, (self, 1.), (other, 1.))
        return Scalar(self.x + other, (self, 1.))

    def __mul__(self, other):
        if isinstance(other, Scalar):
            return Scalar(self.x * other.x, (self, other.x), (other, self.x))
        return Scalar(self.x * other, (self, other))

    __radd__ = __add__
    __rmul__ = __mul__

    def power(self, exponent):
        return Scalar(self.x**exponent, (self, exponent * self.x**(exponent-1)))

    def exp(self):
        z = math.exp(self.x)
        return Scalar(z, (self, z))

    def log(self):
        return Scalar(math.log(self.x), (self, 1/self.x))

    def backward(self):
        order, seen = [], set()

        def visit(node):
            if node in seen:
                return
            seen.add(node)
            node.grad = 0.
            for parent, _ in node.edges:
                visit(parent)
            order.append(node)

        visit(self)
        self.grad = 1.
        for node in reversed(order):
            for parent, derivative in node.edges:
                parent.grad += node.grad * derivative


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def linear(w, x):
    return [dot(row, x) for row in w]


def residual(a, b):
    return [x+y for x, y in zip(a, b, strict=True)]


def rms(x, gain):
    inverse = (dot(x, x)*(1/len(x)) + 1e-5).power(-.5)
    return [v*inverse*g for v, g in zip(x, gain, strict=True)]


def normalize(scores):
    shift = max(s.x for s in scores)
    z = [(s + (-shift)).exp() for s in scores]
    total = sum(z)
    return [v*total.power(-1) for v in z], total.log() + shift


def rotate(x, pos):
    out = []
    for j in range(0, len(x), 2):
        theta = pos * 10000**(-j / len(x))
        c, s = math.cos(theta), math.sin(theta)
        out += [c*x[j] + (-s)*x[j+1], s*x[j] + c*x[j+1]]
    return out


class Decoder:
    """One head, pre-RMSNorm, RoPE, SwiGLU, separate input and output weights."""
    def __init__(self, seed=7):
        rng = random.Random(seed)

        def matrix(n, m):
            return [[Scalar(rng.uniform(-1, 1)/math.sqrt(m)) for _ in range(m)] for _ in range(n)]

        self.embed = matrix(3, D)
        self.q, self.k, self.v, self.out = [matrix(D, D) for _ in range(4)]
        self.gate, self.up, self.down = matrix(FF, D), matrix(FF, D), matrix(D, FF)
        self.head = matrix(3, D)
        self.gains = [[Scalar(1) for _ in range(D)] for _ in range(3)]
        self.params = list(chain.from_iterable(chain.from_iterable(
            [self.embed, self.q, self.k, self.v, self.out, self.gate, self.up,
             self.down, self.head, self.gains])))

    def forward(self, ids, local=False):
        keys, values, logits, weights = [], [], [], []
        for i, token in enumerate(ids):
            x = self.embed[token]
            h = rms(x, self.gains[0])
            query = rotate(linear(self.q, h), i)
            keys.append(rotate(linear(self.k, h), i))
            values.append(linear(self.v, h))
            start = i if local else 0
            scores = [dot(query, k)*(1/math.sqrt(D)) for k in keys[start:]]
            attn, _ = normalize(scores)
            weights.append([a.x for a in attn])
            context = [dot(attn, col) for col in zip(*values[start:])]
            x = residual(x, linear(self.out, context))
            h = rms(x, self.gains[1])
            g, u = linear(self.gate, h), linear(self.up, h)
            hidden = [a*(1 + (-1*a).exp()).power(-1)*b for a, b in zip(g, u)]
            x = residual(x, linear(self.down, hidden))
            logits.append(linear(self.head, rms(x, self.gains[2])))
        return logits, weights


def objective(model, docs, local=False):
    losses, trace = [], []
    for ids in docs:
        logits, weights = model.forward(ids[:-1], local)
        for row, target in zip(logits, ids[1:], strict=True):
            prob, lse = normalize(row)
            losses.append(lse + (-1)*row[target])
        trace.append((weights[-1], [x.x for x in prob]))
    return sum(losses)*(1/len(losses)), trace


def adamw(params, moments, t, lr, clip=1., decay=.01):
    norm = math.sqrt(sum(p.grad**2 for p in params))
    scale = min(1., clip / max(norm, 1e-16))
    for i, p in enumerate(params):
        g = scale * p.grad
        m, v = moments[i]
        m = .9*m + .1*g
        v = .99*v + .01*g*g
        moments[i] = m, v
        update = (m/(1-.9**t))/(math.sqrt(v/(1-.99**t)) + 1e-8)
        p.x -= lr * (update + decay*p.x)
    return norm


def corpus():
    rules = learn(EXAMPLES, 2)
    vocab = {65: 0, 66: 1, 257: 2}
    return rules, [[vocab[z] for z in encode(text, rules)] for text in EXAMPLES]


def train(steps=50, local=False, lr=.03, verbose=False):
    rules, docs = corpus()
    model = Decoder()
    params = model.params
    moments = [(0., 0.) for _ in params]
    if verbose:
        print("rules", rules, "compact", docs, "parameters", len(params))
    for t in range(steps+1):
        loss, trace = objective(model, docs, local)
        if verbose and t in {0, 1, 10, steps}:
            print(f"step={t:3} loss={loss.x:.6f} ppl={math.exp(loss.x):.4f}")
        if t == steps:
            break
        for p in params:
            p.grad = 0.
        loss.backward()
        norm = adamw(params, moments, t+1, lr)
        if verbose and t == 0:
            print(f"first grad norm={norm:.6f}")
    if verbose:
        for text, (attention, probabilities) in zip(EXAMPLES, trace):
            print(text[:-1], 'attention', [round(x, 4) for x in attention],
                  'p(A,B,→)', [round(x, 4) for x in probabilities])
    return loss.x, trace


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--local', action='store_true', help='allow only the current key')
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("steps must be nonnegative")
    train(args.steps, args.local, verbose=True)

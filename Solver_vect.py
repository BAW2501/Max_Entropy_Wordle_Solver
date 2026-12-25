import time
import numpy as np

POW3 = np.array([81, 27, 9, 3, 1], dtype=np.uint8)


def encode(words):
    """(N,) array of 5-letter strings -> (N, 5) uint8 array."""
    return np.frombuffer("".join(words).encode("ascii"), np.uint8).reshape(-1, 5)


def patterns(guesses, answers, chunk=256):
    """Pattern code (0..242) for every guess/answer pair."""
    out = np.empty((len(guesses), len(answers)), np.uint8)
    a = [answers[:, j] for j in range(5)]
    for s in range(0, len(guesses), chunk):
        g = guesses[s : s + chunk]
        green = [g[:, i, None] == a[i] for i in range(5)]
        free = [~x for x in green]  # answer letters not yet used
        code = sum(x * (2 * p) for x, p in zip(green, POW3))
        for i in range(5):
            taken = green[i].copy()  # greens can't also be yellow
            for j in range(5):
                m = (g[:, i, None] == a[j]) & free[j] & ~taken
                free[j] ^= m
                taken |= m
            code += (taken & ~green[i]) * POW3[i]
        out[s : s + chunk] = code
    return out


class WordleSolver:
    def __init__(self):
        self.words = np.loadtxt("data/english-all.txt", dtype=str)
        self.hidden = np.loadtxt("data/english-hidden.txt", dtype=str)
        self.word_codes = encode(self.words)
        hidden_codes = encode(self.hidden)
        self.P = patterns(self.word_codes, hidden_codes)  # can be cached to go faster
        self.rows = np.arange(len(self.words))  # allowed guesses
        self.cols = np.arange(len(self.hidden))  # possible answers

    def entropies(self, chunk=512):
        n = len(self.cols)
        c = np.arange(n + 1, dtype=np.float64)
        clogc = c * np.log2(np.maximum(c, 1))  # lookup table
        out = np.empty(len(self.rows))
        for s in range(0, len(self.rows), chunk):
            r = self.rows[s : s + chunk]
            block = self.P[np.ix_(r, self.cols)].astype(np.int32)
            block += 243 * np.arange(len(r), dtype=np.int32)[:, None]
            counts = np.bincount(block.ravel(), minlength=243 * len(r))
            out[s : s + len(r)] = np.log2(n) - clogc[counts].reshape(-1, 243).sum(1) / n
        return out

    def guess(self):
        return self.words[self.rows[np.argmax(self.entropies())]]

    def evaluate(self, hyp, ans):
        code = patterns(encode([hyp]), encode([ans]))[0, 0]
        return np.base_repr(code, 3).rjust(5, "0")

    def update(self, hyp, tiles):
        code, h = int(tiles, 3), encode([hyp])
        self.cols = self.cols[patterns(h, encode(self.hidden[self.cols]))[0] == code]
        self.rows = self.rows[patterns(h, self.word_codes[self.rows])[0] == code]


if __name__ == "__main__":
    start = time.time()
    solver = WordleSolver()
    answer = np.random.choice(solver.hidden)  #'vomit' #

    for cnt in range(6):
        print(f"Round {cnt + 1}:")
        guess = solver.guess()
        tiles = solver.evaluate(guess, answer)
        print(f"Guess: {guess} evaluated as {tiles}")
        if str(answer) == str(guess):
            print("Correct!")
            break
        if cnt == 5:
            print(f"The answer was {answer}.", "Failure", sep="\n")
            break
        solver.update(guess, tiles)

    print(f"Execution time: {time.time() - start:.2f}s")

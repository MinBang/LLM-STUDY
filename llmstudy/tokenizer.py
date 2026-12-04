"""1.2 BPE 토크나이저와 1.4 형태소 토큰화.

1.2 노트북(01_build_bpe_and_tfidf.ipynb)에서 한 단계씩 만든 코드를 정리한 모듈입니다.
1.3 감성 분류, 1.6 LSTM, 1.7 이후의 번역에서 이 모듈을 불러다 씁니다.
1.4 단어 임베딩에서 쓰는 형태소 토큰화(morphs, nsmc_morphs)도 여기에 있습니다.

약속
- 문장은 먼저 clean_text()로 소문자로 바꾸고 한글·영문·숫자만 남긴 뒤 띄어쓰기로 자릅니다(1.1과 같은 방식).
- 단어마다 맨 앞에 단어 시작 표시 '▁'를 붙이고 글자 단위에서 출발해 BPE 병합을 적용합니다.
- 병합은 '횟수가 가장 많은 쌍, 횟수가 같으면 쌍을 문자 코드 순으로 비교해 앞선 쌍'을 고릅니다.
- 특수 토큰 번호: [PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3
"""
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

__all__ = ["clean_text", "train_bpe", "BPETokenizer", "nsmc_bpe", "morphs", "nsmc_morphs",
           "SPECIAL_TOKENS", "WORD_START"]

WORD_START = "▁"
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def clean_text(text):
    """소문자로 바꾸고 한글·영문·숫자만 남긴 뒤 띄어쓰기로 자른 단어 목록을 돌려줍니다."""
    text = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9 ]", " ", text.lower())
    return text.split()


def train_bpe(word_freqs, num_merges, log_every=0):
    """단어 빈도 사전 {단어: 횟수}로 BPE 병합 규칙을 배웁니다.

    쌍의 횟수를 매번 처음부터 세지 않고, 병합으로 바뀐 단어의 쌍만 고쳐 셉니다.
    가장 많은 쌍은 힙(heap)으로 찾습니다. 결과는 매번 전부 다시 세는 단순한 방법과 같습니다.
    반환: 병합 규칙 목록 [(왼쪽 조각, 오른쪽 조각), ...] (먼저 배운 규칙이 앞)
    """
    words = [[WORD_START] + list(w) for w in word_freqs]
    freqs = list(word_freqs.values())
    pair_counts = Counter()
    where = defaultdict(set)  # 쌍 → 그 쌍이 들어 있는 단어 번호들
    for i, w in enumerate(words):
        for p in zip(w, w[1:]):
            pair_counts[p] += freqs[i]
            where[p].add(i)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges = []
    while len(merges) < num_merges and heap:
        neg_count, pair = heapq.heappop(heap)
        if neg_count == 0 or pair_counts.get(pair, 0) != -neg_count:
            continue  # 이미 바뀐 옛 기록이면 버린다
        merges.append(pair)
        a, b = pair
        changed = set()
        for i in where.pop(pair):
            w, f = words[i], freqs[i]
            for p in zip(w, w[1:]):
                pair_counts[p] -= f
            merged, j = [], 0
            while j < len(w):
                if j < len(w) - 1 and w[j] == a and w[j + 1] == b:
                    merged.append(a + b)
                    j += 2
                else:
                    merged.append(w[j])
                    j += 1
            words[i] = merged
            for p in zip(merged, merged[1:]):
                pair_counts[p] += f
                where[p].add(i)
            changed.update(zip(w, w[1:]))
            changed.update(zip(merged, merged[1:]))
        for p in changed:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
        if log_every and len(merges) % log_every == 0:
            print(f"  병합 {len(merges):,}개: {a} + {b} → {a + b}")
    return merges


class BPETokenizer:
    """글자에서 출발해 배운 병합 규칙을 차례로 적용하는 BPE 토크나이저."""

    def __init__(self, base_chars, merges):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: r for r, m in enumerate(self.merges)}
        tokens = list(SPECIAL_TOKENS) + [WORD_START] + sorted(set(base_chars) - {WORD_START})
        tokens += [a + b for a, b in self.merges]
        self.id_to_token = list(dict.fromkeys(tokens))  # 같은 조각이 두 번 생기면 하나만 남긴다
        self.token_to_id = {t: i for i, t in enumerate(self.id_to_token)}
        self.unk_id = self.token_to_id["[UNK]"]
        self._cache = {}

    @classmethod
    def train(cls, sentences, num_merges, log_every=0):
        """문장 목록(이미 단어 목록으로 자른 것)으로 토크나이저를 학습합니다."""
        word_freqs = Counter(w for s in sentences for w in s)
        base_chars = {c for w in word_freqs for c in w}
        return cls(base_chars, train_bpe(word_freqs, num_merges, log_every))

    def __len__(self):
        return len(self.id_to_token)

    def tokenize_word(self, word):
        """단어 하나를 토큰 목록으로 자릅니다. 순위가 가장 앞선 병합부터 차례로 적용합니다."""
        if word in self._cache:
            return self._cache[word]
        pieces = [WORD_START] + list(word)
        while len(pieces) > 1:
            ranked = [(self.ranks.get(p, len(self.ranks)), i) for i, p in enumerate(zip(pieces, pieces[1:]))]
            rank, i = min(ranked)
            if rank == len(self.ranks):
                break  # 더 적용할 병합이 없다
            pieces = pieces[:i] + [pieces[i] + pieces[i + 1]] + pieces[i + 2:]
        self._cache[word] = pieces
        return pieces

    def tokenize(self, text):
        """문장(문자열)을 토큰 목록으로 자릅니다."""
        return [t for w in clean_text(text) for t in self.tokenize_word(w)]

    def encode(self, text, add_special=False):
        """문장을 정수 번호 목록으로 바꿉니다. 어휘집에 없는 글자는 [UNK]가 됩니다."""
        ids = [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_special:
            ids = [self.token_to_id["[BOS]"]] + ids + [self.token_to_id["[EOS]"]]
        return ids

    def decode(self, ids):
        """정수 번호 목록을 다시 문장으로 바꿉니다(특수 토큰은 빼고)."""
        skip = {"[PAD]", "[BOS]", "[EOS]"}
        tokens = [self.id_to_token[i] for i in ids if self.id_to_token[i] not in skip]
        return "".join(tokens).replace(WORD_START, " ").strip()

    def save(self, path):
        base = [t for t in self.id_to_token if len(t) == 1 and t != WORD_START]
        Path(path).write_text(json.dumps({"base_chars": base, "merges": self.merges}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["base_chars"], data["merges"])


def nsmc_bpe(num_merges=8000):
    """NSMC 학습용 리뷰로 배운 BPE 토크나이저. 처음 한 번 학습(1분 남짓)해 캐시에 저장합니다."""
    from .data import cache_dir, load_nsmc

    path = cache_dir() / f"nsmc_bpe_{num_merges}.json"
    if path.exists():
        return BPETokenizer.load(path)
    print(f"NSMC로 BPE 병합 {num_merges:,}개를 학습합니다(처음 한 번만).")
    tok = BPETokenizer.train([clean_text(t) for t, _ in load_nsmc("train")], num_merges)
    tok.save(path)
    return tok


# ---------------------------------------------------------------------------
# 1.4 형태소 토큰화: 단어 임베딩을 배울 때 쓰는 단위
# ---------------------------------------------------------------------------

# 문장 부호와 기호(마침표, 따옴표, 괄호 등)는 버립니다.
_DROP_TAGS = {"SF", "SP", "SS", "SSO", "SSC", "SE", "SO", "SW"}
_kiwi = None


def morphs(texts):
    """문장 목록을 형태소 목록의 목록으로 바꿉니다(1.4 단어 임베딩의 단위).

    약속
    - 형태소 분석기는 kiwipiepy(1.2 실습 02)를 씁니다.
    - 동사(VV)와 형용사(VA)는 '-다'를 붙여 사전에 실리는 모양으로 적습니다.
      '재밌었다', '재밌는', '재밌고'가 모두 '재밌다' 하나로 모입니다.
    - 문장 부호와 기호는 버립니다.
    """
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi = Kiwi()
    out = []
    for tokens in _kiwi.tokenize(list(texts), compatible_jamo=True):
        row = []
        for t in tokens:
            tag = t.tag.split("-")[0]
            if tag in _DROP_TAGS:
                continue
            row.append(t.form + "다" if tag in ("VV", "VA") else t.form)
        out.append(row)
    return out


def nsmc_morphs(split="train"):
    """NSMC 리뷰를 형태소로 자른 목록. 처음 한 번 분석(학습용 20초 남짓)해 캐시에 저장합니다."""
    from .data import cache_dir, load_nsmc

    path = cache_dir() / f"nsmc_morphs_{split}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"NSMC {split} 리뷰를 형태소로 자릅니다(처음 한 번만).")
    rows = morphs(t for t, _ in load_nsmc(split))
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows

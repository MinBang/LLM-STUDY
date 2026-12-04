"""강의에서 여러 장이 함께 쓰는 데이터셋 불러오기.

NSMC(네이버 영화 리뷰 감성 말뭉치)
    https://github.com/e9t/nsmc  (CC0 1.0: 누구나 자유롭게 쓸 수 있음)
    영화 리뷰 20만 개와 긍정(1)·부정(0) 레이블. 학습용 15만 개, 시험용 5만 개.
    1.1 n-gram, 1.2 토큰화, 1.3·1.6·1.11 감성 분류, 1.4 단어 임베딩에서 씁니다.
    감성 분류 장들은 nsmc_splits()로 똑같이 나눈 학습·검증·시험 데이터를 씁니다.

한영 뉴스 병렬 말뭉치(Korean-English News v1)
    https://github.com/jungyeul/korean-parallel-corpora  (CC BY-SA 3.0)
    Park, Hong & Cha (2016). Korean Language Resources for Everyone. PACLIC 30.
    뉴스 기사의 한국어 문장과 영어 문장 쌍. 학습용 94,123쌍, 검증용 1,000쌍, 시험용 2,000쌍.
    1.7에서 '진짜 병렬 말뭉치는 어떻게 생겼나'를 살펴보고, 1.10에서 사전학습 번역 모델에 넣어 봅니다.

처음 부르면 인터넷에서 내려받아 ~/.cache/llmstudy에 저장하고, 다음부터는 저장한 파일을 씁니다.
"""
import csv
import os
import random
import re
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

__all__ = ["load_nsmc", "nsmc_splits", "cache_dir", "load_koen_news", "clean_koen_news"]

NSMC_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_{split}.txt"


def cache_dir():
    """내려받은 데이터를 저장할 폴더. 환경 변수 LLMSTUDY_CACHE로 바꿀 수 있습니다."""
    path = Path(os.environ.get("LLMSTUDY_CACHE", Path.home() / ".cache" / "llmstudy"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url, path):
    if not path.exists():
        print(f"내려받는 중: {url}")
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def load_nsmc(split="train"):
    """NSMC를 (리뷰 문장, 레이블) 목록으로 돌려줍니다.

    split: "train"(15만 개) 또는 "test"(5만 개)
    레이블: 1 = 긍정, 0 = 부정. 내용이 비어 있는 리뷰는 뺍니다.
    """
    if split not in ("train", "test"):
        raise ValueError("split은 'train' 또는 'test'여야 합니다.")
    path = _download(NSMC_URL.format(split=split), cache_dir() / f"nsmc_{split}.txt")
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(reader)  # 머리글(id, document, label)
        for row in reader:
            if len(row) != 3:
                continue
            text = row[1].strip()
            if text:
                rows.append((text, int(row[2])))
    return rows


def nsmc_splits(seed=0, valid_size=10_000):
    """1.3의 관통 과제와 똑같이 나눈 (학습, 검증, 시험) 데이터를 돌려줍니다.

    - 한글·영문·숫자가 하나도 없는 리뷰(clean_text 결과가 빈 리뷰)는 뺍니다.
    - 학습용 15만 개를 seed로 섞은 뒤 앞의 valid_size개를 검증 데이터로 씁니다.
    - 시험 데이터는 NSMC의 시험용 리뷰 그대로입니다.
    기본값이면 학습 139,718개, 검증 10,000개, 시험 49,920개입니다.
    """
    from .tokenizer import clean_text  # tokenizer가 이 모듈을 불러오므로 함수 안에서 불러옵니다

    def keep(rows):
        return [(text, label) for text, label in rows if clean_text(text)]

    train_all = keep(load_nsmc("train"))
    test_rows = keep(load_nsmc("test"))
    random.Random(seed).shuffle(train_all)
    return train_all[valid_size:], train_all[:valid_size], test_rows


KOEN_URL = ("https://raw.githubusercontent.com/jungyeul/korean-parallel-corpora/master/"
            "korean-english-news-v1/korean-english-park.{split}.tar.gz")


def load_koen_news(split="train"):
    """한영 뉴스 병렬 말뭉치를 (한국어, 영어) 목록으로 돌려줍니다. 손대지 않은 원래 줄 그대로입니다.

    split: "train"(94,123쌍), "dev"(1,000쌍), "test"(2,000쌍)
    """
    if split not in ("train", "dev", "test"):
        raise ValueError("split은 'train', 'dev', 'test' 가운데 하나여야 합니다.")
    archive = _download(KOEN_URL.format(split=split), cache_dir() / f"koen_news_{split}.tar.gz")
    lines = {}
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            lang = member.name.rsplit(".", 1)[-1]          # ...train.ko / ...train.en
            if lang in ("ko", "en"):
                lines[lang] = tar.extractfile(member).read().decode("utf-8").split("\n")
    n = min(len(lines["ko"]), len(lines["en"]))
    pairs = list(zip(lines["ko"][:n], lines["en"][:n]))
    while pairs and not pairs[-1][0].strip() and not pairs[-1][1].strip():
        pairs.pop()                                          # 파일 끝의 빈 줄
    return pairs


_NUM = re.compile(r"\d+")


def _koen_problem(ko, en):
    """문장 쌍 하나를 버려야 하는 이유. 쓸 만하면 None."""
    if not ko or not en:
        return "빈 줄"
    if re.search(r"[\[\]【】]|\.\.\.|…|¡|¯", ko + en):
        return "기사 제목이거나 잘린 문장"
    if not re.search(r"(다|요|까|죠|라|자)[.?!\"”’']*$", ko):
        return "한국어가 완결된 문장이 아님"
    if not re.match(r"^[\"“‘'(]?[A-Z0-9]", en) or not re.search(r"[.?!][\"”’')]*$", en):
        return "영어가 완결된 문장이 아님"
    if re.search(r"[一-鿿]", ko):
        return "한자가 섞임"
    if sorted(_NUM.findall(ko.replace(",", ""))) != sorted(_NUM.findall(en.replace(",", ""))):
        return "두 문장의 숫자가 다름"
    if not 0.9 <= len(en.split()) / len(ko.split()) <= 2.6:
        return "길이가 맞지 않음"
    return None


def clean_koen_news(pairs):
    """간단한 규칙으로 짝이 맞지 않거나 문장이 아닌 쌍을 걸러 냅니다.

    규칙: 기사 제목·잘린 문장 빼기, 양쪽 모두 완결된 문장만, 한자 섞인 문장 빼기,
    두 문장에 나온 숫자가 같을 것, 영어 단어 수가 한국어 어절 수의 0.9~2.6배일 것, 같은 한국어 문장은 한 번만.
    반환: (남은 쌍 목록, 이유별로 버린 개수 Counter)
    """
    seen, kept, reasons = set(), [], Counter()
    for ko, en in pairs:
        ko, en = ko.strip(), en.strip()
        why = _koen_problem(ko, en)
        if why is None and ko in seen:
            why = "같은 문장이 또 나옴"
        if why is None:
            seen.add(ko)
            kept.append((ko, en))
        else:
            reasons[why] += 1
    return kept, reasons

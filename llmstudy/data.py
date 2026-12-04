"""강의에서 여러 장이 함께 쓰는 데이터셋 불러오기.

NSMC(네이버 영화 리뷰 감성 말뭉치)
    https://github.com/e9t/nsmc  (CC0 1.0: 누구나 자유롭게 쓸 수 있음)
    영화 리뷰 20만 개와 긍정(1)·부정(0) 레이블. 학습용 15만 개, 시험용 5만 개.
    1.1 n-gram, 1.2 토큰화, 1.3·1.6·1.11 감성 분류, 1.4 단어 임베딩에서 씁니다.
    감성 분류 장들은 nsmc_splits()로 똑같이 나눈 학습·검증·시험 데이터를 씁니다.

처음 부르면 인터넷에서 내려받아 ~/.cache/llmstudy에 저장하고, 다음부터는 저장한 파일을 씁니다.
"""
import csv
import os
import random
import urllib.request
from pathlib import Path

__all__ = ["load_nsmc", "nsmc_splits", "cache_dir"]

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

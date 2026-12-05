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

MNIST(손글씨 숫자)
    Y. LeCun, C. Cortes, C. J. C. Burges. http://yann.lecun.com/exdb/mnist/  (CC BY-SA 3.0)
    28×28 흑백 손글씨 숫자 그림. 학습용 6만 장, 시험용 1만 장. 내려받기는 torchvision과 같은 사본을 씁니다.
    2막 1부(이미지)와 2.12(이미지 생성), 2.13(멀티모달)에서 씁니다.

Speech Commands v0.02(짧은 영어 낱말 음성)
    Warden (2018). Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition. arXiv:1804.03209.
    https://www.tensorflow.org/datasets/catalog/speech_commands  (CC BY 4.0)
    2,600여 명이 말한 1초짜리 낱말 35종, 10만 5천여 개(16kHz). 'zero'~'nine'의 숫자 낱말 10종을 주로 씁니다.
    2막 2부(음성)와 2.13(멀티모달)에서 씁니다.

Zeroth-Korean(한국어 낭독 음성)
    https://www.openslr.org/40/  (CC BY 4.0). Hugging Face의 kresnik/zeroth_korean 사본을 씁니다.
    문장을 소리 내어 읽은 녹음(16kHz)과 받아 적은 글. 학습용 22,263문장(105명, 51.6시간), 시험용 457문장(10명, 1.2시간).
    이 강의에서는 시험용만 씁니다.
    2.6에서 Whisper의 한국어 받아쓰기를 평가합니다. huggingface_hub, pyarrow, soundfile이 필요하고,
    내려받은 파일은 Hugging Face의 캐시 폴더에 저장됩니다.

처음 부르면 인터넷에서 내려받아 ~/.cache/llmstudy에 저장하고, 다음부터는 저장한 파일을 씁니다.
"""
import csv
import gzip
import io
import os
import random
import re
import tarfile
import urllib.request
import wave
from collections import Counter
from pathlib import Path

import numpy as np

__all__ = ["load_nsmc", "nsmc_splits", "cache_dir", "load_koen_news", "clean_koen_news",
           "load_mnist", "mnist_splits", "DIGIT_WORDS", "load_speech_commands", "load_speech_noise",
           "load_zeroth_korean"]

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


MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/{name}.gz"


def _read_idx(path, offset):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load_mnist(split="train"):
    """MNIST를 (그림, 레이블)로 돌려줍니다.

    split: "train"(6만 장) 또는 "test"(1만 장)
    그림: (N, 28, 28) uint8 배열. 0 = 검은 바탕, 255 = 가장 밝은 획.
    레이블: (N,) int64 배열. 그림 속 숫자 0~9.
    """
    if split not in ("train", "test"):
        raise ValueError("split은 'train' 또는 'test'여야 합니다.")
    prefix = "train" if split == "train" else "t10k"
    paths = {}
    for kind in ("images-idx3-ubyte", "labels-idx1-ubyte"):
        name = f"{prefix}-{kind}"
        paths[kind] = _download(MNIST_URL.format(name=name), cache_dir() / f"mnist_{name}.gz")
    images = _read_idx(paths["images-idx3-ubyte"], 16).reshape(-1, 28, 28)
    labels = _read_idx(paths["labels-idx1-ubyte"], 8).astype(np.int64)
    return images, labels


def mnist_splits(seed=0, valid_size=5_000):
    """2막 1부가 함께 쓰는 (학습, 검증, 시험) 데이터. 각각 (그림, 레이블) 짝입니다.

    학습용 6만 장을 seed로 섞은 뒤 앞의 valid_size장을 검증 데이터로 씁니다.
    기본값이면 학습 55,000장, 검증 5,000장, 시험 10,000장입니다.
    """
    images, labels = load_mnist("train")
    order = np.random.default_rng(seed).permutation(len(images))
    valid, train = order[:valid_size], order[valid_size:]
    return (images[train], labels[train]), (images[valid], labels[valid]), load_mnist("test")


SPEECH_COMMANDS_URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
SAMPLE_RATE = 16_000
_SPLITS = {"train": 0, "valid": 1, "test": 2}


def _read_wav(data):
    with wave.open(io.BytesIO(data)) as w:
        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (SAMPLE_RATE, 2, 1):
            raise ValueError("16kHz, 16비트, 모노 WAV가 아닙니다.")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def _word_cache(word):
    return cache_dir() / f"speech_commands_{word}.npz"


def _extract_speech_commands(words):
    """압축 파일을 한 번 훑으며, 아직 저장하지 않은 낱말과 배경 소음을 낱말마다 .npz 파일로 저장합니다."""
    archive = _download(SPEECH_COMMANDS_URL, cache_dir() / "speech_commands_v0.02.tar.gz")
    print("압축을 푸는 중입니다(처음 한 번, 1~3분)...")
    clips, noise, lists = {w: [] for w in words}, {}, {}
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = member.name[2:] if member.name.startswith("./") else member.name
            if name in ("validation_list.txt", "testing_list.txt"):
                lists[name] = set(tar.extractfile(member).read().decode("utf-8").split())
            elif name.endswith(".wav") and "/" in name:
                folder = name.split("/")[0]
                if folder in clips:
                    clips[folder].append((name, _read_wav(tar.extractfile(member).read())))
                elif folder == "_background_noise_":
                    noise[name.split("/")[1][:-4]] = _read_wav(tar.extractfile(member).read())
    for word, items in clips.items():
        items.sort()
        waves = np.zeros((len(items), SAMPLE_RATE), dtype=np.int16)     # 1초보다 짧은 녹음은 뒤를 0(무음)으로 채움
        for i, (_, audio) in enumerate(items):
            waves[i, :min(len(audio), SAMPLE_RATE)] = audio[:SAMPLE_RATE]
        names = [n for n, _ in items]
        split = np.array([2 if n in lists["testing_list.txt"] else 1 if n in lists["validation_list.txt"] else 0
                          for n in names], dtype=np.int8)
        speaker = np.array([n.split("/")[1].split("_")[0] for n in names])
        np.savez(_word_cache(word), waves=waves, split=split, speaker=speaker)
    np.savez(_word_cache("_background_noise_"), **noise)


def load_speech_commands(words=DIGIT_WORDS, split="train"):
    """Speech Commands에서 고른 낱말들의 녹음을 돌려줍니다.

    words: 낱말 목록. 기본값은 'zero'~'nine'. 레이블은 이 목록 안의 순서(0부터)입니다.
    split: "train", "valid", "test". 데이터셋이 정한 나누기를 그대로 씁니다(한 사람의 목소리는 한쪽에만 들어감).
    반환: (소리, 레이블, 화자)
        소리: (N, 16000) int16 배열. 1초, 16kHz. 실수로 쓰려면 32768로 나눕니다.
        레이블: (N,) int64 배열
        화자: (N,) 문자열 배열. 말한 사람의 익명 ID
    처음 부를 때 2.4GB 압축 파일을 내려받고, 고른 낱말만 풀어 저장합니다.
    """
    if split not in _SPLITS:
        raise ValueError("split은 'train', 'valid', 'test' 가운데 하나여야 합니다.")
    missing = [w for w in words if not _word_cache(w).exists()]
    if missing or not _word_cache("_background_noise_").exists():
        _extract_speech_commands(missing)
    waves, labels, speakers = [], [], []
    for label, word in enumerate(words):
        data = np.load(_word_cache(word))
        keep = data["split"] == _SPLITS[split]
        waves.append(data["waves"][keep])
        labels.append(np.full(int(keep.sum()), label, dtype=np.int64))
        speakers.append(data["speaker"][keep])
    return np.concatenate(waves), np.concatenate(labels), np.concatenate(speakers)


def load_speech_noise():
    """Speech Commands에 들어 있는 배경 소음(빗소리, 설거지 소리, 백색 소음 등 6개, 각 1분 안팎)을 이름: int16 배열로 돌려줍니다."""
    if not _word_cache("_background_noise_").exists():
        _extract_speech_commands([])
    data = np.load(_word_cache("_background_noise_"))
    return {name: data[name] for name in data.files}


ZEROTH_REPO = "kresnik/zeroth_korean"


def load_zeroth_korean(split="test"):
    """Zeroth-Korean의 시험용 녹음 457개를 돌려줍니다(처음 한 번 60MB 남짓 내려받음).

    반환: (소리, 글, 화자)
        소리: 길이가 제각각인 float32 배열(-1~1, 16kHz)의 목록. 2~20초 안팎
        글: 받아 적은 문장의 목록. 숫자도 소리 나는 대로 한글로 적혀 있습니다(예: '오 쩜 구 사 시간')
        화자: (N,) 정수 배열. 말한 사람의 ID
    """
    if split != "test":
        raise ValueError("이 강의에서는 시험용(split='test')만 씁니다. 학습용은 2.8GB입니다.")
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(ZEROTH_REPO, "data/test-00000-of-00001.parquet", repo_type="dataset")
    table = pq.read_table(path, columns=["audio", "text", "speaker_id"]).to_pydict()
    waves = []
    for audio in table["audio"]:
        x, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        if sr != SAMPLE_RATE:
            raise ValueError("16kHz 녹음이 아닙니다.")
        waves.append(x)
    return waves, table["text"], np.array(table["speaker_id"])

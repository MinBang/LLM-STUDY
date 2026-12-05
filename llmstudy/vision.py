"""2막 1부(그림)에서 함께 쓰는 도구와 작은 합성곱 신경망 (2.1).

- MNIST를 (N, 1, 28, 28) 텐서로 바꾸기, 관통 과제의 '정답 1,000개' 고르기
- 그림을 옮기기(평행 이동)와 무작위로 옮기는 데이터 증강
- 분류기 학습 고리와 정확도
- 2.1에서 만든 작은 CNN (2.2에서 ViT와 견줄 때 다시 씁니다)

관통 과제 '손글씨 숫자 알아보기'는 2.1, 2.2, 2.3이 모두 같은 규칙으로 기록합니다.
학습 55,000장(정답 모두 쓰기) 또는 그중 숫자마다 100장씩 고른 1,000장(정답 1,000개만 쓰기)으로 학습하고,
시험 10,000장의 정확도를 잽니다. 데이터 증강 없이 잰 값을 기록으로 삼습니다.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import mnist_splits

__all__ = ["MNIST_MEAN", "MNIST_STD", "to_tensor", "mnist_tensors", "few_label_indices", "shift_images",
           "random_shift", "accuracy", "train_classifier", "conv_bn_relu", "SmallCNN"]

MNIST_MEAN, MNIST_STD = 0.1307, 0.3081       # MNIST 학습 데이터 밝기(0~1)의 평균과 표준편차


def to_tensor(images):
    """(N, 28, 28) uint8 그림을 (N, 1, 28, 28) 실수 텐서로. 밝기를 0~1로 바꾼 뒤 평균 0, 표준편차 1 근처로 맞춘다."""
    x = torch.from_numpy(np.array(images, dtype=np.float32)) / 255       # np.array로 복사해 쓰기 가능한 배열로
    return ((x - MNIST_MEAN) / MNIST_STD).unsqueeze(1)


def mnist_tensors(seed=0):
    """관통 과제의 (학습, 검증, 시험) 데이터를 텐서로. 각각 (X, Y) 짝입니다(55,000 / 5,000 / 10,000장)."""
    return tuple((to_tensor(x), torch.from_numpy(np.array(y, dtype=np.int64))) for x, y in mnist_splits(seed))


def few_label_indices(labels, per_class=100, seed=0):
    """숫자마다 per_class장씩 골라 정답을 쓸 학습 그림의 번호를 돌려준다. 기본값이면 1,000장."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False) for c in range(10)])


def shift_images(x, dx, dy):
    """(N, C, H, W) 그림을 오른쪽으로 dx칸, 아래로 dy칸 옮긴다(음수면 반대쪽). 빈 곳은 배경(밝기 0)으로 채운다."""
    background = (0 - MNIST_MEAN) / MNIST_STD
    out = torch.full_like(x, background)
    H, W = x.shape[-2:]
    src_x, dst_x = slice(max(0, -dx), W - max(0, dx)), slice(max(0, dx), W - max(0, -dx))
    src_y, dst_y = slice(max(0, -dy), H - max(0, dy)), slice(max(0, dy), H - max(0, -dy))
    out[..., dst_y, dst_x] = x[..., src_y, src_x]
    return out


def random_shift(x, max_shift, generator=None):
    """데이터 증강: 그림마다 가로세로로 -max_shift ~ +max_shift칸 사이에서 무작위로 옮긴다."""
    d = torch.randint(-max_shift, max_shift + 1, (len(x), 2), generator=generator)
    out = torch.empty_like(x)
    for dx, dy in d.unique(dim=0).tolist():
        m = (d[:, 0] == dx) & (d[:, 1] == dy)
        out[m] = shift_images(x[m], dx, dy)
    return out


@torch.no_grad()
def accuracy(model, X, Y, batch_size=1000):
    """정확도(%)."""
    model.eval()
    correct = sum((model(X[i:i + batch_size]).argmax(1) == Y[i:i + batch_size]).sum().item()
                  for i in range(0, len(X), batch_size))
    return 100 * correct / len(X)


def train_classifier(model, X, Y, steps, batch_size=128, lr=2e-3, weight_decay=0.01, max_shift=0, seed=0,
                     log_every=0):
    """그림 분류기 학습. 매 걸음 (X, Y)에서 batch_size장을 무작위로 뽑는다(같은 그림이 여러 번 뽑힐 수 있음).

    학습률은 처음 15% 동안 올렸다가 끝까지 내린다(OneCycle). max_shift > 0이면 뽑은 그림을 무작위로 옮겨 쓴다.
    log_every > 0이면 그 걸음마다의 평균 학습 손실을 (걸음, 손실) 목록으로 돌려준다.
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    history, running = [], []
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(X), (batch_size,), generator=gen)
        x = X[idx]
        if max_shift:
            x = random_shift(x, max_shift, gen)
        loss = F.cross_entropy(model(x), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    return history


def conv_bn_relu(c_in, c_out):
    """3×3 합성곱(패딩 1이라 크기 유지) → 배치 정규화 → ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class SmallCNN(nn.Module):
    """2.1의 작은 CNN. 3×3 합성곱 두 층씩 세 단계(28 → 14 → 7칸), 단계 사이에 2×2 최대 풀링,
    끝에서 칸 전체를 평균(전역 평균 풀링)해 선형 층으로 숫자 10개의 점수를 낸다."""

    def __init__(self, channels=(16, 32, 64), n_classes=10, in_channels=1):
        super().__init__()
        a, b, c = channels
        self.features = nn.Sequential(
            conv_bn_relu(in_channels, a), conv_bn_relu(a, a), nn.MaxPool2d(2),
            conv_bn_relu(a, b), conv_bn_relu(b, b), nn.MaxPool2d(2),
            conv_bn_relu(b, c), conv_bn_relu(c, c),
        )
        self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))

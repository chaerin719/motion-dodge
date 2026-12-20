"""수업 P3의 MLP 학습 및 P4의 영상별 확률 평균. 테스트 데이터는 읽지 않는다."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import ROOT, RESULTS, LABELS, LENGTH, manifest, write_csv
from dataset import make_clips

EPOCHS, BATCH, LR = 30, 16, 0.001


class ActionMLP(nn.Module):
    def __init__(self, width=99):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(LENGTH * width, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, len(LABELS))
        )

    def forward(self, x):
        return self.network(x)


def loader(clips, shuffle):
    x = np.concatenate([c["x"] for c in clips])
    y = np.concatenate([np.full(len(c["x"]), c["y"], dtype=np.int64) for c in clips])
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                      batch_size=BATCH, shuffle=shuffle)


def epoch(model, batches, optimizer=None):
    # 학습할 때만 기울기 계산과 가중치 갱신을 실행한다.
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct = 0., 0
    with torch.set_grad_enabled(train):
        for x, y in batches:
            if train:
                optimizer.zero_grad()
            scores = model(x)
            loss = loss_fn(scores, y)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += int((scores.argmax(1) == y).sum())
    return total_loss / len(batches.dataset), correct / len(batches.dataset)


@torch.no_grad()
def predict(model, clips):
    model.eval()
    videos, windows = [], []
    for clip in clips:
        prob = torch.softmax(model(torch.from_numpy(clip["x"])), dim=1).numpy()
        truth = LABELS[clip["y"]]
        # 수업 P4처럼 각 구간의 세 확률을 평균해 원본 한 편의 동작을 정한다.
        avg = prob.mean(axis=0)
        videos.append(dict(id=clip["id"], true=truth, pred=LABELS[avg.argmax()],
                           windows=len(prob), **dict(zip(LABELS, avg.tolist()))))
        for s, p in zip(clip["starts"], prob):
            windows.append(dict(id=clip["id"], start=s, end=s+LENGTH-1, true=truth,
                                pred=LABELS[p.argmax()], **dict(zip(LABELS, p.tolist()))))
    return videos, windows


def count_correct(rows):
    return sum(r["pred"] == r["true"] for r in rows)


def run(train, val, feature, seed, tag="main"):
    torch.manual_seed(seed)
    train_dl, val_dl = loader(train, True), loader(val, False)
    width = train[0]["x"].shape[-1]
    model = ActionMLP(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history, best = [], -1
    for i in range(1, EPOCHS+1):
        loss, acc = epoch(model, train_dl, optimizer)
        vloss, vacc = epoch(model, val_dl)
        history.append(dict(epoch=i, train_loss=loss, train_acc=acc, val_loss=vloss, val_acc=vacc))
        # P3와 동일하게 구간 검증 정확도가 처음으로 최대가 된 때를 보관한다.
        if vacc > best:
            best, chosen = vacc, i
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    videos, windows = predict(model, val)
    assert abs(count_correct(windows)/len(windows)-best) < 1e-6
    folder = RESULTS / tag / f"{feature}_{seed}"
    write_csv(folder / "history.csv", history)
    write_csv(folder / "videos.csv", videos)
    write_csv(folder / "windows.csv", windows)
    summary = dict(feature=feature, seed=seed, selected_epoch=chosen, input_values=width*LENGTH,
                   train_windows=len(train_dl.dataset), val_windows=len(windows),
                   correct_windows=count_correct(windows), val_videos=len(videos),
                   correct_videos=count_correct(videos))
    if tag == "main":
        ckpt = ROOT / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        torch.save({"model": state, "labels": LABELS, "width": width, **summary},
                   ckpt / f"{feature}_{seed}.pt")
    return summary


def development_rows():
    # B의 영상만 읽는다. 구간 분할과 모델 선택에는 A의 키포인트가 들어오지 않는다.
    rows = [r for r in manifest() if r["split"] in ("train", "val")]
    assert all(r["actor"] == "B" for r in rows)
    return sorted(rows, key=lambda r: (r["label"], r["id"]))


def train_settings(features, seeds):
    torch.set_num_threads(1)
    rows = development_rows()
    report = []
    for feature in features:
        training = make_clips([r for r in rows if r["split"] == "train"], feature)
        validation = make_clips([r for r in rows if r["split"] == "val"], feature)
        for seed in seeds:
            result = run(training, validation, feature, seed)
            report.append(result)
            print(result, flush=True)
    write_csv(RESULTS / "summary.csv", report)
    settings = dict(epochs=EPOCHS, batch_size=BATCH, lr=LR, optimizer="Adam", labels=LABELS,
                    loss="CrossEntropyLoss", seeds=seeds, features=features,
                    selection="first highest validation window accuracy")
    (RESULTS / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+", default=["base"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    train_settings(args.features, args.seeds)


"""B의 모든 개발 영상을 사용해 확정된 네 입력 방식을 학습한다. A는 읽지 않는다."""
import hashlib
import json
import torch
from common import ROOT, DATA, LABELS, LENGTH, STRIDE, write_csv
from dataset import make_clips
from train import ActionMLP, development_rows, loader, epoch, EPOCHS, LR, BATCH

FINAL = ROOT / "checkpoints" / "final"
METHODS = ("base", "ankle", "hip", "both")
SEED = 42


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit():
    torch.set_num_threads(1)
    rows = development_rows()
    assert len(rows) == 15 and all(r["actor"] == "B" for r in rows)
    FINAL.mkdir(parents=True, exist_ok=True)
    history = []
    lock = dict(final="both", seed=SEED, epochs=EPOCHS, lr=LR, batch=BATCH,
                length=LENGTH, stride=STRIDE, labels=LABELS,
                split_hash=digest(DATA / "split.csv"),
                training_ids=[r["id"] for r in rows], models={})
    for feature in METHODS:
        clips = make_clips(rows, feature)
        batches = loader(clips, True)
        assert len(batches.dataset) == 51
        torch.manual_seed(SEED)
        width = clips[0]["x"].shape[-1]
        model = ActionMLP(width)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        for i in range(EPOCHS):
            loss, acc = epoch(model, batches, optimizer)
            history.append(dict(method=feature, epoch=i+1, loss=loss, accuracy=acc))
        path = FINAL / (feature + ".pt")
        torch.save(dict(model=model.state_dict(), width=width, feature=feature, labels=LABELS), path)
        lock["models"][feature] = digest(path)
        print(feature, width * LENGTH, "inputs,", len(batches.dataset), "windows")
    write_csv(FINAL / "history.csv", history)
    (FINAL / "lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")


if __name__ == "__main__":
    fit()


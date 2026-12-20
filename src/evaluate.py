"""잠근 가중치를 읽고 독립 평가 결과와 구간별 근거를 저장한다."""
import json
import torch
from common import DATA, RESULTS, LABELS, manifest, write_csv
from dataset import make_clips
from train import ActionMLP, predict, count_correct
from final_model import FINAL, METHODS, digest

OUT = RESULTS / "independent"


def load_model(method):
    lock = json.loads((FINAL / "lock.json").read_text(encoding="utf-8"))
    path = FINAL / (method + ".pt")
    assert lock["split_hash"] == digest(DATA / "split.csv")
    assert digest(path) == lock["models"][method] and lock["final"] == "both"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["labels"] == LABELS and ckpt["feature"] == method
    model = ActionMLP(ckpt["width"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def test_rows():
    split = manifest()
    train_ids = set(json.loads((FINAL / "lock.json").read_text(encoding="utf-8"))["training_ids"])
    rows = [r for r in split if r["split"] == "test"]
    assert train_ids == {r["id"] for r in split if r["actor"] == "B"}
    assert len(rows) == 12 and all(r["actor"] == "A" and r["id"] not in train_ids for r in rows)
    return rows


def evaluate():
    torch.set_num_threads(1)
    rows = test_rows()
    summary, videos, windows = [], [], []
    for method in METHODS:
        model = load_model(method)
        # predict는 x만 신경망에 넣고 정답은 채점용으로 따로 기록한다.
        v, w = predict(model, make_clips(rows, method))
        assert len(v) == 12 and len(w) == 32
        videos.extend(dict(method=method, clothing=r["clothing"], **p) for p,r in zip(v, rows))
        windows.extend(dict(method=method, **p) for p in w)
        cm = []
        for truth in LABELS:
            group = [p for p in v if p["true"] == truth]
            cm.append(dict(actual=truth, **{label:sum(p["pred"] == label for p in group) for label in LABELS}))
        write_csv(OUT / (method + "_matrix.csv"), cm)
        fixed = {label:line[label] for line,label in zip(cm,LABELS)}
        for cloth in ("floral", "leggings"):
            subset = [p for p,r in zip(v,rows) if r["clothing"] == cloth]
            fixed[cloth] = count_correct(subset)
        summary.append(dict(method=method, correct=count_correct(v), total=len(v), **fixed,
                            window_correct=count_correct(w), window_count=len(w)))
        print(summary[-1])
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "videos.csv", videos)
    write_csv(OUT / "windows.csv", windows)
    (OUT / "evaluated-lock.json").write_bytes((FINAL / "lock.json").read_bytes())


if __name__ == "__main__":
    evaluate()


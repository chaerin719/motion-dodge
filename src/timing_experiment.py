"""평가 이후 실험. B의 검증 영상에서만 출발 대기 시간과 구간 판정 방식을 바꾼다."""
from collections import Counter

import numpy as np
import torch

from common import LABELS, LENGTH, RESULTS, STRIDE, read_csv, write_csv
from dataset import load_clip, make_clips
from train import ActionMLP, EPOCHS, LR, development_rows, epoch, loader

OUT = RESULTS / "timing"
SEEDS = (42, 43, 44)
# (조건 이름, 앞에 붙인 정지 프레임, 끝에서 제외한 프레임).
# 마지막 조건은 원본에서 마지막 구간만 봤을 때의 결과를 점검하는 후속 비교다.
CASES = [("original", 0, 0), ("wait15", 15, 0), ("wait30", 30, 0), ("end15", 0, 15)]


def timing_inputs(row, clip, wait, trim):
    """원본 앞에 정지 자세를 붙인다. 새 구간만 만들고 원래 구간은 그대로 쓴다."""
    xyz, screen, _, fps = load_clip(row)
    assert abs(fps - 30) < 0.1 and LENGTH == 30 and STRIDE == 15
    assert clip["starts"] == list(range(0, len(xyz) - LENGTH + 1, STRIDE))
    # 골반의 화면 가로·세로 위치. 각 축에서 화면 전체 길이는 1이다.
    pelvis = screen[:, [23, 24]].mean(axis=1)
    origin = pelvis[:5].mean(axis=0)
    inputs = clip["x"]
    if trim:
        # 끝 15장을 잘라내면 간격도 15이므로 원래 마지막 구간 하나가 사라진다.
        assert trim == STRIDE and len(inputs) > 1 and wait == 0
        inputs = inputs[:-1]
        pelvis = pelvis[:-trim]
    if wait:
        # 처음 5프레임 평균 자세를 반복한다. 골반 이동의 기준점은 그대로다.
        fixed = np.repeat(xyz[:5].mean(axis=0, keepdims=True), wait, axis=0)
        xyz = np.concatenate([fixed, xyz])
        pelvis = np.concatenate([np.tile(origin, (wait, 1)), pelvis])
        extra = []
        for start in range(0, wait, STRIDE):
            # 기존 dataset.py와 같은 99개 좌표 + 골반 1개 + 발목 2개.
            pose = xyz[start:start + LENGTH]
            shift = pelvis[start:start + LENGTH, 0] - origin[0]
            ankles = pose[:, [27, 28], 0] - pose[:, [23, 24], 0].mean(axis=1, keepdims=True)
            delta = np.diff(ankles, axis=0, prepend=ankles[:1])
            extra.append(np.column_stack([pose.reshape(LENGTH, 99), shift, delta]))
        inputs = np.concatenate([np.stack(extra), inputs])
    # 가로 이동과 몸 낮추기를 모두 고려한다. 움직임의 방향이나 정답은 쓰지 않는다.
    starts = range(0, len(pelvis) - LENGTH + 1, STRIDE)
    ranges = np.array([np.ptp(pelvis[i:i + LENGTH], axis=0) for i in starts])
    motion = ranges.sum(axis=1)  # (최대 x - 최소 x) + (최대 y - 최소 y)
    assert len(inputs) == len(motion) and np.isfinite(inputs).all()
    shifts = inputs[:, :, 99].mean(axis=1)  # 원래 출발점 대비 평균 가로 변위 (화면 폭 단위)
    return inputs, motion, ranges, shifts


def decisions(prob, motion):
    # 모든 구간이 정지해 있다면 분모가 0이므로 단순 평균으로 돌아간다.
    average = prob.mean(axis=0)
    weighted = np.average(prob, axis=0, weights=motion) if motion.sum() > 0 else average
    return {"mean": average, "motion": weighted, "first": prob[0], "last": prob[-1]}


def train_fold(clips, seed):
    # validate.py와 같은 조건으로 매번 새로 학습한다. 디스크에 가중치를 쓰지 않는다.
    torch.manual_seed(seed)
    model = ActionMLP(102)
    batches = loader(clips, True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        epoch(model, batches, optimizer)
    model.eval()
    return model


def result(info, scores):
    return dict(**info, pred=LABELS[int(scores.argmax())], **dict(zip(LABELS, scores.tolist())))


def summarize(videos):
    rows = []
    for case, wait, trim in CASES:
        for rule in ("mean", "motion", "first", "last"):
            part = [v for v in videos if v["case"] == case and v["rule"] == rule]
            assert len(part) == len({(v["seed"], v["id"]) for v in part}) == 45
            hits = [v for v in part if v["pred"] == v["true"]]
            counts = Counter(v["true"] for v in hits)
            by_seed = {f"n{s}": sum(v["seed"] == s for v in hits) for s in SEEDS}
            rows.append(dict(case=case, wait=wait, trim=trim, rule=rule, **by_seed,
                             correct=len(hits), trials=len(part),
                             accuracy_pct=round(100 * len(hits) / len(part), 2),
                             **{label: counts[label] for label in LABELS}))
    return rows


def run():
    torch.set_num_threads(1)
    rows = development_rows()
    assert len(rows) == 15 and all(r["actor"] == "B" for r in rows)
    clips = make_clips(rows, "both")
    groups = [r["clothing"] + "_" + r["take"] for r in rows]
    # 15편 3회 반복. 대기 조건끼리 학습 결과가 달라지지 않도록 같은 가중치로 비교한다.
    variants = {c["id"]: {case: timing_inputs(r, c, wait, trim) for case, wait, trim in CASES}
                for r, c in zip(rows, clips)}
    videos, windows = [], []
    for seed in SEEDS:
        for fold in sorted(set(groups)):
            train = [c for g, c in zip(groups, clips) if g != fold]
            held = [c for g, c in zip(groups, clips) if g == fold]
            assert len(train) == 12 and sorted(c["y"] for c in held) == [0, 1, 2]
            model = train_fold(train, seed)
            for c in held:
                for case, (x, motion, ranges, shifts) in variants[c["id"]].items():
                    with torch.no_grad():
                        prob = model(torch.from_numpy(x)).softmax(dim=1).numpy()
                    info = dict(seed=seed, fold=fold, id=c["id"], true=LABELS[c["y"]], case=case)
                    for j, p in enumerate(prob):
                        start = STRIDE * j
                        windows.append(result(dict(**info, start=start, end=start + LENGTH - 1,
                                                   x_range=float(ranges[j, 0]), y_range=float(ranges[j, 1]),
                                                   mean_x_shift=float(shifts[j]),
                                                   motion=float(motion[j])), p))
                    for rule, scores in decisions(prob, motion).items():
                        videos.append(result(dict(**info, rule=rule), scores))

    # 원래 실험의 153개 구간 확률을 재현하지 못하면 새 결과를 저장하지 않는다.
    old = {(int(r["seed"]), r["id"], int(r["start"])): [float(r[k]) for k in LABELS]
           for r in read_csv(RESULTS / "cv_windows.csv") if r["feature"] == "both"}
    original = [r for r in windows if r["case"] == "original"]
    assert len(old) == len(original) == 153
    for r in original:
        key = (r["seed"], r["id"], r["start"])
        np.testing.assert_allclose([r[k] for k in LABELS], old[key], atol=1e-5, rtol=0)
    summary = summarize(videos)
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "videos.csv", videos)
    write_csv(OUT / "windows.csv", windows)
    for row in summary:
        print(row["case"], row["rule"], row["correct"], row["accuracy_pct"])


if __name__ == "__main__":
    run()

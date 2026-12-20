"""B의 영상 15편 안에서 복장과 촬영 번호가 같은 세 편씩 돌아가며 검증한다."""
import argparse
import numpy as np
import torch
from common import RESULTS, LABELS, write_csv
from dataset import make_clips
from train import ActionMLP, EPOCHS, LR, development_rows, loader, epoch, predict, count_correct


def validate(feature, seed, rows, clips):
    # 한 번에 세 동작을 한 편씩 제외한다. 테스트 참가자 A는 사용하지 않는다.
    groups = [r["clothing"] + "_" + r["take"] for r in rows]
    predictions, segments = [], []
    for group in sorted(set(groups)):
        train = [c for g, c in zip(groups, clips) if g != group]
        held = [c for g, c in zip(groups, clips) if g == group]
        assert len(train) == 12 and sorted(c["y"] for c in held) == [0, 1, 2]
        torch.manual_seed(seed)
        model = ActionMLP(train[0]["x"].shape[-1])
        dl = loader(train, True)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        # 확인용 세 편을 보고 에포크를 고르면 유리한 결과만 남으므로 30회로 고정한다.
        for _ in range(EPOCHS):
            epoch(model, dl, optimizer)
        videos, windows = predict(model, held)
        for v in videos:
            predictions.append(dict(feature=feature, seed=seed, fold=group, **v))
        for w in windows:
            segments.append(dict(feature=feature, seed=seed, fold=group, **w))
    assert len({v["id"] for v in predictions}) == len(predictions) == 15
    return predictions, segments


def summarize(videos, windows):
    counts = np.zeros((3, 3), dtype=int)
    for v in videos:
        counts[LABELS.index(v["true"]), LABELS.index(v["pred"])] += 1
    return dict(feature=videos[0]["feature"], seed=videos[0]["seed"],
                correct=count_correct(videos), total=len(videos),
                left_to_right=int(counts[1, 2]), right_to_left=int(counts[2, 1]),
                duck_correct=int(counts[0, 0]), window_correct=count_correct(windows),
                window_total=len(windows))


def cross_validate(features, seeds):
    torch.set_num_threads(1)
    rows = development_rows()
    scores, predictions, segments = [], [], []
    for feature in features:
        clips = make_clips(rows, feature)
        for seed in seeds:
            videos, windows = validate(feature, seed, rows, clips)
            predictions.extend(videos)
            segments.extend(windows)
            score = summarize(videos, windows)
            print(score, flush=True)
            scores.append(score)
    write_csv(RESULTS / "cv_summary.csv", scores)
    write_csv(RESULTS / "cv_videos.csv", predictions)
    write_csv(RESULTS / "cv_windows.csv", segments)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+", default=["base"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    cross_validate(args.features, args.seeds)


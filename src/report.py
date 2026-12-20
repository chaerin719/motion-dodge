"""실제로 저장한 영상 예측과 원본 키포인트에서 검증용 HTML을 만든다."""
from common import RESULTS, LABELS, read_csv, write_csv, manifest
from dataset import load_clip
import numpy as np

names = {"base":"기본 MLP", "ankle":"기본 + 발목", "hip":"기본 + 골반", "both":"기본 + 골반 + 발목"}
ko = {"duck":"몸 낮추기","left":"왼쪽","right":"오른쪽"}
cv = read_csv(RESULTS / "cv_videos.csv")
q = read_csv(RESULTS / "quality.csv")
fixed = read_csv(RESULTS / "summary.csv")
seeds = [42, 43, 44]
rows = [r for r in manifest() if r["actor"] == "B"]
ids = {r["id"] for r in rows}
assert len(ids) == 15 and {v["id"] for v in cv} == ids
assert len(cv) == 15 * len(names) * len(seeds)
summary = []
table, grids = "", ""
for method, title in names.items():
    counts = np.zeros((3, 3), dtype=int)
    hits, checks = [], []
    for seed in seeds:
        part = [v for v in cv if v["feature"] == method and int(v["seed"]) == seed]
        assert len(part) == 15 and {v["id"] for v in part} == ids
        hits.append(sum(v["true"] == v["pred"] for v in part))
        for v in part:
            counts[LABELS.index(v["true"]), LABELS.index(v["pred"])] += 1
        one = next(r for r in fixed if r["feature"] == method and int(r["seed"]) == seed)
        checks.append(int(one["correct_videos"]))
    rate = np.mean(hits)/15*100
    summary.append(dict(feature=method, inputs=one["input_values"], n42=hits[0], n43=hits[1],
                        n44=hits[2], mean_pct=round(rate, 2), std_pct=round(float(np.std(hits)/15*100),2),
                        lr_errors=int(counts[1,2]+counts[2,1]), other_errors=int(45-sum(hits)-counts[1,2]-counts[2,1])))
    table += f"<tr><th>{title}</th><td>{one['input_values']}</td>" + "".join(f"<td>{x}/15</td>" for x in hits)
    table += f'<td><b>{rate:.1f}%</b><div class="track"><i style="width:{rate:.2f}%"></i></div></td></tr>'
    matrix = "<tr><th>실제 ↓</th><th>숙임</th><th>왼쪽</th><th>오른쪽</th></tr>"
    for i, key in enumerate(LABELS):
        matrix += f"<tr><th>{ko[key]}</th>"
        for j, value in enumerate(counts[i]):
            color = "hit" if i == j else ("miss" if value else "")
            matrix += f'<td class="{color}">{value}</td>'
        matrix += "</tr>"
    grids += f'<div><h3>{title}</h3><table>{matrix}</table></div>'
write_csv(RESULTS/"comparison.csv", summary)

# 영상의 처음과 마지막 다섯 프레임을 평균해 실제로 관찰한 화면 이동을 기록한다.
records = []
errors = ""
for r in rows:
    world, screen, _, _ = load_clip(r)
    x = screen[:, [23, 24], 0].mean(1)
    displacement = 100 * float(x[-5:].mean() - x[:5].mean())
    record = dict(id=r["id"], true=r["label"], screen_dx_pct=round(displacement, 2),
                  hip_world_max_mm=round(float(abs(world[:, [23,24],0].mean(1)).max()*1000), 2))
    for method in names:
        part = [s for s in cv if s["id"] == r["id"] and s["feature"] == method]
        record[method] = sum(s["true"]==s["pred"] for s in part)
    records.append(record)
    if any(record[m]<3 for m in names):
        errors += f'<tr><th>{r["id"]}</th><td>{displacement:+.1f}%</td>'
        for m in names:
            count = record[m]
            errors += f'<td class="{"miss" if count<3 else "hit"}">{count}/3</td>'
        errors += "</tr>"
write_csv(RESULTS / "diagnosis.csv", records)
total = sum(int(r["frames"]) for r in q)
valid = sum(int(r["detected"]) for r in q)
# 아래 해설은 12월 16일 실행의 관찰 기록이다. 재실행 수치가 달라지면 과거 해설을 덮어쓰지 않는다.
by_id = {r["id"]: r for r in records}
sample = next(r for r in read_csv(RESULTS/"main/base_42/videos.csv") if r["true"] == "left")
if not (
    [(s["n42"], s["n43"], s["n44"]) for s in summary] == [(12,12,11),(11,11,12),(13,14,15),(15,14,15)]
    and [s["lr_errors"] for s in summary] == [10,10,2,1]
    and [sum(int(r["windows"]) for r in q if r["split"] == split) for split in ("train", "val", "test")] == [45,6,32]
    and [round(100*float(sample[k]), 2) for k in ("left","right")] == [49.25,47.16]
    and by_id["B_right_long_01"]["base"] == 0 and by_id["B_right_long_01"]["hip"] == 3
    and round(by_id["B_right_long_01"]["screen_dx_pct"], 1) == -28.1
    and round(by_id["B_right_long_01"]["hip_world_max_mm"], 1) == 1.8
    and any(v["id"] == "B_left_shorts_02" and v["feature"] == "both" and v["seed"] == "43"
            and v["pred"] == "right" for v in cv)
):
    raise ValueError("기존 해설과 다른 결과입니다. comparison.csv와 diagnosis.csv로 해석을 갱신하세요.")
html = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>장애물 피하기 · 교차검증 결과</title><style>
*{box-sizing:border-box}body{background:#f1f5f5;color:#183448;font:16px/1.7 'Malgun Gothic',sans-serif;word-break:keep-all;margin:0}main{max-width:984px;margin:auto;padding:22px}header,section{padding:24px 30px;border-radius:18px;background:white;margin-bottom:16px}header{background:#113347;color:white}header b{color:#8ee6d0}h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(24px,4vw,34px);line-height:1.35;margin:12px 0}h2{font-size:22px}h3{font-size:17px;margin-top:12px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:10px;text-align:center;border-bottom:1px solid #e0e8ec}th:first-child{text-align:left}tr:first-child{background:#eff5f6}td:last-child{min-width:75px}.track{height:6px;width:100%;min-width:92px;background:#e8efef;border-radius:6px}i{display:block;background:#188873;height:100%;border-radius:6px}.grid{display:grid;gap:12px;grid-template-columns:1fr 1fr}.hit{background:#def5ec;color:#086048}.miss{background:#ffede2;color:#9d3a0c;font-weight:bold}.scroll{overflow-x:auto}small,footer{color:#456272;font-size:14px}a{color:#106552}footer a{margin-right:16px}p:last-child{margin:0}summary{cursor:pointer;font-weight:bold}details{padding:8px 0}details p{margin-top:6px}code{overflow-wrap:anywhere} @media(max-width:760px){main{padding:10px}header,section{padding:17px}.grid{grid-template-columns:1fr}td,th{padding:6px}}@media print{body{background:white}header,header b{color:#183448;background:white}section{break-inside:avoid}footer{display:none}}
</style></head><body><main>"""
html += f"""<header><b>MOTION DODGE　 /　 12월 16일　·　개발 검증</b>
<h1>화면 속 골반 이동을 더하자<br>왼쪽과 오른쪽을 덜 혼동했다</h1>
<p>B의 15편으로 방법을 비교했다. A의 12편은 이 단계에서 제외했다. <a href="independent/index.html" style="color:#8ee6d0">A 독립 테스트 결과 →</a></p></header>
<section><h2>01　원본 27편을 먼저 나눴다</h2>
<p>학습 B 12편 · 검증 B 3편 · 독립 테스트 A 12편. 총 {total:,}프레임 중 {valid:,}프레임에서 관절이 검출됐다. 검출 여부와 위치 정확도는 다르다.</p>
<p>30프레임을 15프레임 간격으로 잘라 각각 45개, 6개, 32개 구간을 얻었다. 한 영상의 모든 구간은 같은 그룹에 뒀다. 확률을 구간별로 구한 뒤 평균해 영상 한 편의 답을 정했다.</p></section>
<section><h2>02　세 편만 맞혀도 100%가 되는 문제</h2>
<p>수업 방식대로 고정 검증 구간 정확도가 가장 높은 첫 시점을 고르면 기본 MLP는 세 시드 모두 3편을 맞혔다. 하지만 시드 42의 왼쪽 영상은 왼쪽 49.25%, 오른쪽 47.16%로 차이가 작았다.</p>
<p>그래서 B의 촬영 순서와 복장이 같은 세 동작을 한 묶음으로 만들어, 다섯 묶음을 돌아가며 검증했다. 매회 새 모델을 12편으로 훈련하고 남겨 둔 3편을 예측했다. 각 묶음의 정답으로 학습 시점을 고르지 않도록 모든 방법을 30에포크로 고정했다.</p>
<div class="scroll"><table><tr><th>입력 방법</th><th>입력 수</th><th>시드 42</th><th>43</th><th>44</th><th>평균</th></tr>{table}</table></div>
<small>각 시드에서 같은 원본 15편을 한 번씩 평가했다. 45편의 독립 영상으로 해석할 수 없다. 같은 사람의 새 동작에 대한 비교다.</small></section>
<section><h2>03　어떤 오류가 달라졌나</h2>
<p>행은 실제 동작, 열은 예측이다. 세 시드의 판정 횟수를 합했다. 주황색은 틀린 경우다.</p><div class="grid">{grids}</div>
<p>기본 모델의 오류 10건 모두 좌우 혼동이었다. 발목 변화만 추가한 경우에는 전체 오답이 11건으로 늘었다. 화면상 골반 이동을 추가하면 3건, 두 정보를 모두 쓰면 1건이었다.</p></section>
<section><h2>04　오답이 한 번이라도 나온 영상</h2>
<div class="scroll"><table><tr><th>영상 ID</th><th>화면 이동</th><th>기본</th><th>발목</th><th>골반</th><th>결합</th></tr>{errors}</table></div>
<small>분수는 시드 3개 중 맞힌 횟수다. 화면 이동은 마지막 5프레임과 첫 5프레임의 평균 골반 X 차이를 화면 너비에 대한 백분율로 표시했다. 수행자 왼쪽은 화면 오른쪽(+)이다.</small>
<h3>오류를 고친 영상 · B_right_long_01</h3>
<p>화면상 골반은 왼쪽으로 너비의 28.1%만큼 이동했지만 3D 골반 중심 X는 원점에서 약 1.8mm 이내에 머물렀다. 기준 모델은 세 번 모두 반대 방향을 예측했다. 화면상 이동을 보태자 세 번 모두 맞혔다.</p>
<h3>남은 오류 · B_left_shorts_02</h3>
<p>50프레임으로 두 구간만 나왔다. 결합 모델도 시드 43에서 오른쪽으로 잘못 예측했다. 짧은 길이가 원인인지는 같은 보폭과 속도에서 녹화 길이를 바꿔 봐야 한다. 이 장면은 B 검증 사례다. 제출용 데모에는 따로 확보한 미사용 영상이 필요하다.</p></section>
<section><h2>05　서술형에서 구분할 것</h2>
<details open><summary>골반 기준 3D 좌표와 영상 속 위치는 왜 다른가?</summary><p>3D 관절은 골반 중심에 대한 상대 위치다. 어느 발을 내디뎠는지는 남지만 사람이 통째로 움직인 거리는 잘 드러나지 않는다. 고정 카메라 화면에서 골반 X가 처음보다 얼마나 달라졌는지 한 값을 프레임마다 추가했다.</p></details>
<details><summary>두 정보를 결합한 모델을 선택할 근거와 한계는?</summary><p>발목 단독 효과는 약했지만 결합하면 골반만 쓸 때보다 두 건을 더 맞혔다. 두 건 모두 시드 42에서 차이가 났고 나머지 두 시드에서는 동률이다. 입력 차원이 달라지면 초기 가중치도 달라진다. 이 결과만으로 모든 사람에게 효과가 있다고 단정할 수 없다.</p></details>
<details><summary>왜 개발 검증과 독립 테스트를 구별했나?</summary><p>실험을 고를 때 B의 결과를 사용했다. 처음 보는 사람에게 얼마나 잘 적용되는지는 설정을 확정한 뒤 A의 영상으로 따로 평가했다. 복장별 촬영 수와 시작 위치도 동일하지 않다.</p></details>
</section><footer><a href="quality.csv">추출 점검</a><a href="comparison.csv">결과표</a><a href="cv_videos.csv">영상별 예측</a><a href="diagnosis.csv">이동 분석</a></footer></main></body></html>"""
(RESULTS/"validation.html").write_text(html, encoding="utf-8")


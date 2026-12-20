"""저장된 결과와 실제 관절 좌표로 독립 테스트 요약 페이지를 생성한다."""
from pathlib import Path
from common import read_csv, write_csv, RESULTS
from dataset import load_clip
from evaluate import test_rows, OUT

NAMES = {"base":"기본 3D", "ankle":"기본 + 발목", "hip":"기본 + 골반", "both":"기본 + 골반 + 발목"}
WORDS = {"left":"왼쪽", "right":"오른쪽", "duck":"몸 낮추기"}


def report():
    rows = test_rows()
    runs = read_csv(OUT / "summary.csv")
    records = {(r["id"], r["method"]):r for r in read_csv(OUT / "videos.csv")}
    cv = {r["feature"]: float(r["mean_pct"]) for r in read_csv(RESULTS / "comparison.csv")}
    # 아래 해석은 이 촬영분의 결과에 관한 것이다. 데이터가 바뀌면 해석부터 다시 작성한다.
    assert {r["method"]:int(r["correct"]) for r in runs} == dict(base=8, ankle=10, hip=12, both=12)
    assert all(records[r["id"],"base"]["pred"] == ("right" if r["label"]=="left" else r["label"]) for r in rows)
    table = ""
    for r in runs:
        method = r["method"]
        acc = int(r["correct"])/int(r["total"])
        name = NAMES[method] + (" <small>최종</small>" if method=="both" else "")
        table += f"""<tr><td>{name}</td><td>{cv[method]:.1f}%</td><td><b>{r['correct']}/12</b>　{acc:.1%}</td>
        <td>{r['left']}/4</td><td>{r['right']}/4</td><td>{r['duck']}/4</td><td>{r['window_correct']}/32</td></tr>"""
    matrices = ""
    for method in ("base","both"):
        data = {r["actual"]:r for r in read_csv(OUT / (method+"_matrix.csv"))}
        block = "<tr><th>실제 ↓　예측 →</th>" + "".join(f"<th>{w}</th>" for w in WORDS.values()) + "</tr>"
        for y in WORDS:
            block += f"<tr><td>{WORDS[y]}</td>"
            for x in WORDS:
                n = int(data[y][x])
                style = ("ok" if x==y else "err") if n else "empty"
                block += f'<td class="{style}">{n}</td>'
            block += "</tr>"
        matrices += f"<article><h3>{NAMES[method]}</h3><table>{block}</table></article>"
    samples, details = "", []
    for i, row in enumerate(rows,1):
        key = row["id"]
        _, xy, _, _ = load_clip(row)
        centers = xy[:, [23,24], 0].mean(axis=1)
        first, last = float(centers[:5].mean()*100), float(centers[-5:].mean()*100)
        shift = last-first
        details.append(dict(id=key, label=row["label"], start_pct=round(first,3),
                            end_pct=round(last,3), delta_pct=round(shift,3)))
        samples += f'<tr><td>{i:02}　{key}</td><td>{WORDS[row["label"]]}</td>'
        for m in ("base","both"):
            v = records[key,m]
            label = v["pred"]
            style = "ok" if label==v["true"] else "err"
            samples += f'<td><a class="{style}" href="../../game/index.html?clip={i}&amp;model={m}">{WORDS[label]} {float(v[label]):.1%} ↗</a></td>'
        length=abs(shift)*1.2
        left=50+min(shift*1.2,0)
        color="#0d958c" if shift>0 else "#7454c5"
        samples += f"""<td><div class="plot"><span style="left:{left}%;width:{length}%;background:{color}"></span></div>
        {shift:+.1f}%</td><td>{v['windows']}</td></tr>"""
    write_csv(OUT / "pelvis.csv", details)
    l = [d for d in details if d["label"]=="left"]
    r = [d for d in details if d["label"]=="right"]
    wrong = records[rows[0]["id"],"base"]
    right = records[rows[0]["id"],"both"]
    page = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Motion Dodge · 독립 테스트</title><link rel="stylesheet" href="report.css"></head>
<body><main><nav><strong>MOTION DODGE　/　독립 테스트</strong><a href="../../game/index.html">게임 실행 ↗</a></nav>
<header><small>참가자 B로 개발　•　참가자 A로 평가</small>
<h1>왼쪽을 오른쪽으로 잘못 읽은 4편을<br>최종 모델은 모두 맞혔다.</h1>
<p>수업 기본 모델은 8/12편, 최종 모델은 12/12편을 맞혔다. 골반 이동만 더해도 12편을 맞혀서, 이 테스트에서는 발목 정보를 더한 효과를 구분할 수 없었다.</p></header>
<h2>입력만 바꿔 비교한 네 가지 MLP</h2>
<p>B의 영상 15편으로 방법을 고른 뒤, B의 51구간 전체로 각 모델을 다시 학습했다. 학습 전에 시드 42와 30에포크를 정했다. 테스트한 A의 12편은 학습과 모델 선택에서 제외했다.</p>
<div class="scroll"><table><thead><tr><th>모델 입력</th><th>B 교차검증</th><th>A 독립 테스트</th><th>왼쪽</th><th>오른쪽</th><th>몸 낮추기</th><th>구간 정답</th></tr></thead><tbody>{table}</tbody></table></div>
<p class="note">B 교차검증은 5묶음을 돌려 검증한 시드 3개의 영상 정확도 평균이다. A의 32구간은 일부 프레임이 겹친다. 각 영상에서 30프레임 구간별 확률을 평균하고 가장 큰 동작을 한 번만 채점했다.</p>
<h2>두 모델이 어느 방향을 혼동했을까?</h2>
<div class="grid">{matrices}</div>
<p>01번은 수행자가 왼쪽으로 이동했다. 기본 모델은 오른쪽 {float(wrong['right']):.1%}, 최종 모델은 왼쪽 {float(right['left']):.1%}로 예측했다. 골반 중심의 3D 좌표는 몸 전체가 이동한 방향을 놓치기 쉽다. 이 영상에서는 화면 속 골반이 오른쪽으로 화면 너비의 {l[0]['delta_pct']:.1f}% 움직였다. 정면에서 찍었으므로 수행자에게는 왼쪽이다.</p>
<h2>영상별로 같은 장면 비교하기</h2>
<p>예측값을 누르면 해당 영상과 모델로 게임이 열린다. 확률은 선택한 동작에 모델이 준 값이다. 오른쪽 그래프는 마지막 5프레임과 첫 5프레임의 골반 X 평균 차이를 화면 너비 기준으로 표시한다.</p>
<div class="scroll"><table><thead><tr><th>영상 ID</th><th>수행자 동작</th><th>수업 기본</th><th>최종</th><th>화면 기준 골반 이동</th><th>구간</th></tr></thead><tbody>{samples}</tbody></table></div>
<h2>결과를 어디까지 믿을 수 있을까?</h2>
<p>테스트한 사람은 한 명이고, 장소와 카메라 각도는 비슷했다. 꽃무늬 9편과 레깅스 3편을 모두 맞혔지만 복장별 촬영 수가 다르다. 두 종류의 바지가 인식에 똑같은 영향을 준다고 단정하기 어렵다.</p>
<p>왼쪽 동작 4편은 화면 너비의 {min(t['start_pct'] for t in l):.1f}~{max(t['start_pct'] for t in l):.1f}%에서, 오른쪽 4편은 {min(t['start_pct'] for t in r):.1f}~{max(t['start_pct'] for t in r):.1f}%에서 출발했다. 첫 위치를 빼더라도 촬영 위치와 방향이 연관되어 있다. 다음에는 같은 중앙 표시선에서 양방향으로 작게 이동해 검증할 수 있다.</p>
<footer><a href="summary.csv">요약 CSV</a><a href="videos.csv">영상별 확률</a><a href="windows.csv">구간별 확률</a><a href="pelvis.csv">골반 변화</a><a href="../validation.html">B 개발 검증</a><a href="../../evaluation-plan.md">사전 평가 계획</a></footer></main></body></html>"""
    (OUT / "report.css").write_bytes(Path(__file__).with_name("independent.css").read_bytes())
    (OUT / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    report()


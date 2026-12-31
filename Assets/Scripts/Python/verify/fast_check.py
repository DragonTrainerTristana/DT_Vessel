"""fast_check.py — VESSEL_FAST=1 을 켜도 결과가 똑같은가 (2026-12-31). 부르는 쪽 = verify/fast_check.sh

run <건너뛸 걸음 수> <스크립트> <인자...>   결정론 커널로 실제 스크립트를 그대로 실행. 건너뛴 뒤부터의 초·최고 GPU 메모리를 끝에 찍음
report <폴더>                              끔(_0)·켬(_1) 짝을 비교해 표와 판정을 찍음. 전부 같으면 exit 0

같음의 기준(결과 보기 전에 고정): 학습 = 가중치·ValueNorm·steps·CSV·로그 줄이 전부 같음. Adam 기록도 전부 같아야 하되,
끔·켬 모두 기록이 0 인 칸(기울기가 늘 0 인 옛 무전기)은 걸음 수가 달라도 되고 켬에 없어도 됨. 평가 = 출력 글자가 전부 같음(시간 줄·[fast] 줄 제외).
둘 다 끝 상태(모든 배의 위치·뱃머리·레이더 값)를 비트까지 비교함 — 출력은 반올림돼서 작은 차이를 놓침.
"""
import hashlib
import os
import re
import sys
import time

NAMES = {'train_off': '통신 없는 배 학습', 'train_comm': '통신 배 학습(실제 크기)',
         'eval_off': '통신 없는 배 평가', 'eval_comm': '통신 배 평가'}
LIMIT = 300      # 실행 하나가 이보다 길면 그 실행만 끝냄(초)


def run(skip, script, args):
    import runpy
    import threading
    tm = threading.Timer(LIMIT, lambda: (print(f'[check] {LIMIT}초 넘음 - 이 실행만 끝냄', flush=True), os._exit(9)))
    tm.daemon = True
    tm.start()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')      # cuBLAS 가 뜨기 전에 있어야 함(_det_train.py 와 같음)
    sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), 'eval')]
    import vessel_gym as vg      # config 가 torch 보다 먼저 import 되는 운영 순서
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    gpu = torch.cuda.is_available()
    seen = {'n': 0, 't': None}
    step = vg.VesselBatchEnv.step

    def timed(self, *a, **k):
        if seen['n'] == skip:
            if gpu:
                torch.cuda.synchronize()
            seen['t'] = time.perf_counter()
        seen['n'] += 1
        seen['env'] = self
        return step(self, *a, **k)
    vg.VesselBatchEnv.step = timed
    sys.argv = [script] + args
    runpy.run_path(script, run_name='__main__')
    if gpu:
        torch.cuda.synchronize()
    sec, env = time.perf_counter() - seen['t'], seen['env']
    gb = torch.cuda.max_memory_reserved() / 2**30 if gpu else 0
    print('[state]', *(hashlib.sha256(repr(t.flatten().tolist()).encode()).hexdigest()[:16] for t in (env.pos, env.heading, env._radar())))
    print(f"[check] sec={sec:.2f} dec={(seen['n'] - skip) * env.pos.shape[0] * env.pos.shape[1]} gb={gb:.2f}", flush=True)


def lines(path):
    """로그에서 시간·속도와 스위치 안내를 뺀 줄."""
    return [re.sub(r'\(\d+s\)', '', ln.replace(os.path.basename(path)[:-4], '')) for ln in open(path, encoding='utf-8', errors='replace')
            if ln.strip() and not re.search(r'dec/s|ETA|min\)|roll=|^\[check\]|^\[fast\]|Warning|warn', ln)]


def compare(p0, p1):
    """(다른 것 목록, 본 것 설명)"""
    import torch
    a, b = lines(p0 + '.log'), lines(p1 + '.log')
    bad = [f'출력 {sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))}줄'] if a != b else []
    what = f'출력 {len(a)}줄'
    if not os.path.exists(p0 + '.pt'):
        return bad, what
    for s in ('.csv', '_aux.csv', '_ep.csv', '_comm.csv'):
        fa, fb = (open(p + s, 'rb').read() if os.path.exists(p + s) else None for p in (p0, p1))
        if fa != fb:
            bad.append('CSV ' + s)
    ca, cb = (torch.load(p + '.pt', map_location='cpu', weights_only=False) for p in (p0, p1))   # 이 확인이 방금 만든 파일

    def eq(x, y):
        return torch.equal(x, y) if torch.is_tensor(x) and torch.is_tensor(y) else x == y
    wa, wb = ca['model_state_dict'], cb['model_state_dict']
    n = sum(k not in wb or not eq(wa[k], wb[k]) for k in wa) + len(set(wb) - set(wa))
    if n:
        bad.append(f'가중치 {n}개')
    bad += [k for k in ('value_norm', 'steps') if ca[k] != cb[k]]
    sa, sb = ca['optimizer_state_dict']['state'], cb['optimizer_state_dict']['state']
    dead = [i for i in sa if not any(s[i][k].any() for s in (sa, sb) if i in s for k in ('exp_avg', 'exp_avg_sq'))]
    n = sum(i not in sb or any(not eq(sa[i][k], sb[i][k]) for k in sa[i]) for i in sa if i not in dead) + len(set(sb) - set(sa))
    if n:
        bad.append(f'Adam 기록 {n}칸')
    return bad, f'가중치 {len(wa)}개 · Adam 기록 {len(sa) - len(dead)}칸 · CSV · {what}'


def report(d):
    ok, out = True, []
    f = os.path.join(d, 'radar.log')
    good = os.path.exists(f) and 'ALL PASS' in open(f, encoding='utf-8', errors='replace').read()
    ok &= good
    out.append('- 레이더(배를 가까이 모은 장면): ' + ('같음' if good else '★실패 - radar.log'))
    for n, name in NAMES.items():
        p0, p1 = (os.path.join(d, f'{n}_{v}') for v in '01')
        m = [re.findall(r'\[check\] sec=([\d.]+) dec=(\d+) gb=([\d.]+)', open(p + '.log', encoding='utf-8', errors='replace').read())
             if os.path.exists(p + '.log') else [] for p in (p0, p1)]
        if not (m[0] and m[1]):
            ok = False
            out.append(f'- {name}: ★실행 실패 - {n}_0.log / {n}_1.log')
            continue
        bad, what = compare(p0, p1)
        ok &= not bad
        out.append(f'- {name}: ' + ('★다름 - ' + ', '.join(bad) if bad else f'같음 ({what})'))
        if bad and os.path.exists(p0 + 'b.log'):      # 끔끼리 다시 돌린 대조군
            ctl = compare(p0, p0 + 'b')[0]
            out.append('    끔끼리 다시 돌려도 ' + ('다름 → 이 GPU 가 원래 흔들림, 스위치 탓인지 판정 못 함' if ctl else '같음 → 스위치 탓'))
        if n == 'train_comm':
            (s0, dec, g0), (s1, _, g1) = m[0][0], m[1][0]
            out.append(f'    {int(dec):,} 결정에 {float(s0):.1f}초 → {float(s1):.1f}초 ({float(s0) / max(float(s1), 1e-9):.1f}배) · '
                       f'GPU 메모리 {g0} → {g1} GB')
    out.append('판정: ' + ('통과 - VESSEL_FAST=1 을 켜도 결과가 같음(시드 43, 짧은 구간)' if ok else '★불통과 - VESSEL_FAST 켜지 말 것'))
    print('\n'.join(out))
    return ok


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        sys.exit(0 if report(sys.argv[2]) else 1)

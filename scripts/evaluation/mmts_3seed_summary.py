"""1202 计划（1202-4task-mmmod-trainseed-50k-plan.md 第一部分 §3、第二部分五节）的三训练 × 三评估 seed 汇总。

三次训练（MotionMEM 512+160 modulation，ckpt 50000）：
  ts42   原 run v2-1600ep-m8x8-modul-motion-b128-80k（训练 seed 42，Table I 那一行）；
  ts2026 / ts100  1202 只换训练 seed 重训的两次（v2-1600ep-m8x8-modul-motion-b128-50k-ts{2026,100}）。
每次训练三个评估 seed（7 / 0 / 42），每次 692 局（9 局预标 error 计入分母，非布尔条目按失败计）。

数据来源：
  新评估  <eval-root>/mmts-ts{2026,100}-s{7,0,42}[-r<n>]/{EVAL692.txt, merged/progress.json}
          （同前缀多次时取 EVAL692=PASS 且校验通过、后缀号最大的那次；无后缀视为 r1）；
  原 run seed 0 / 42  仓库 docs/training-doc/t1s-mm-mod-s{0,42}/records/merged/progress.json（本机评估，387 / 375），
          若 <eval-root>/t1s-mm-mod-s0-r2、t1s-mm-mod-s42-r3 的 EVAL692.txt 在盘，其 success 须与留档一致；
  原 run seed 7（GreatLakes 评估，378）：v13-gl-episode-records 分支没有该 run 的逐局记录，改为拼接两份留档——
          非 BinFill 11 组取 docs/training-doc/primary700-motion50k-gl/records/merged/progress.json，
          BinFill 3 组取 docs/training-doc/binfilldemo-motion50k-gl/records/merged/progress.json（补 demo 前缀后的 142 局）；
          拼接后断言共 692 局、成功 378。注意：seed 7 的 BinFill demo 前缀库与本机库有 40 局差异（t1s-3seed-1120 已记录，不处理）。
逐难度键以 plans/shard*.json 的 groups 键为准（如 BinFill/easy），共 14 列。

输出（--out 目录）：mmts_3seed.json 与 mmts_3seed.md。
判定行（末行）：
  MMTS_3SEED=PASS rows=3 seeds=3                       9 格全部齐全且校验通过；
  MMTS_3SEED=PARTIAL rows=<完整训练数> cells=<n>/9 missing=<列表>   新评估有缺失（兜底只完成一次训练时），只汇总已有的；
  MMTS_3SEED=FAIL reason=…                              原 run 留档校验不过（退出码 1）。

用法：uv run --no-project python scripts/evaluation/mmts_3seed_summary.py --out <目录> [--eval-root <目录>] [--repo <仓库根>]
"""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys

EPISODES = 692
REPO_DEFAULT = Path(__file__).resolve().parents[2]
EVAL_ROOT_DEFAULT = Path('/scratch/hongze/robomme_policy_learning_MotionJEPA/v1-store/evaluation')
SEEDS = (7, 0, 42)
GROUPS = ('BinFill/easy', 'BinFill/medium', 'BinFill/hard',
          'RouteStick/easy', 'RouteStick/medium', 'RouteStick/hard', 'RouteStick/xhard',
          'VideoRepick/easy', 'VideoRepick/medium', 'VideoRepick/xhard',
          'VideoUnmaskSwap/easy', 'VideoUnmaskSwap/medium', 'VideoUnmaskSwap/hard', 'VideoUnmaskSwap/xhard')
TRAININGS = ('ts42', 'ts2026', 'ts100')
TRAIN_RUN = {
    'ts42': 'v2-1600ep-m8x8-modul-motion-b128-80k（原 run，训练 seed 42）',
    'ts2026': 'v2-1600ep-m8x8-modul-motion-b128-50k-ts2026',
    'ts100': 'v2-1600ep-m8x8-modul-motion-b128-50k-ts100',
}
ORIG_EXPECT = {7: 378, 0: 387, 42: 375}
ORIG_LOCAL_RUN = {0: 't1s-mm-mod-s0-r2', 42: 't1s-mm-mod-s42-r3'}
SEED7_NOTE = ('seed 7 为 GreatLakes 评估：非 BinFill 取 primary700-motion50k-gl，BinFill 取 binfilldemo-motion50k-gl；'
              'seed 7 的 BinFill demo 前缀库与本机库有 40 局差异')


class InputError(Exception):
    pass


def group_counts(prog: dict) -> dict:
    """progress.json -> {组: [成功数, 局数]}；非布尔 True 的条目（False、'error' 等）一律按失败计。"""
    out = {}
    for g in GROUPS:
        if g not in prog:
            raise InputError(f'progress 缺组 {g}')
        vals = list(prog[g].values())
        out[g] = [sum(1 for v in vals if v is True), len(vals)]
    extra = sorted(set(prog) - set(GROUPS))
    if extra:
        raise InputError(f'progress 多出组 {extra}')
    return out


def totals(groups: dict):
    return sum(v[0] for v in groups.values()), sum(v[1] for v in groups.values())


def read_eval692(f: Path):
    if not f.is_file():
        return None, None
    lines = f.read_text(encoding='utf-8').splitlines()
    first = lines[0].strip() if lines else ''
    m_s = re.search(r'\bsuccess=(\d+)\b', first)
    m_e = re.search(r'\bepisodes=(\d+)\b', first)
    ok = first.startswith('EVAL692=PASS') and m_e and int(m_e.group(1)) == EPISODES and m_s
    return first, (int(m_s.group(1)) if ok else None)


def read_new(eval_root: Path, ts: str, seed: int):
    """返回 (cell 或 None, 缺失 / 失败原因列表)。"""
    base = f'mmts-{ts}-s{seed}'
    cands = []
    for d in eval_root.glob(base + '*') if eval_root.is_dir() else []:
        m = re.fullmatch(re.escape(base) + r'(?:-r(\d+))?', d.name)
        if m and d.is_dir():
            cands.append((int(m.group(1) or 1), d))
    reasons = []
    for _, d in sorted(cands, reverse=True):
        first, success = read_eval692(d / 'EVAL692.txt')
        if success is None:
            reasons.append(f'{d.name}:eval692={first or "missing"}')
            continue
        p = d / 'merged' / 'progress.json'
        if not p.is_file():
            reasons.append(f'{d.name}:progress_missing')
            continue
        try:
            groups = group_counts(json.loads(p.read_text(encoding='utf-8')))
        except InputError as e:
            reasons.append(f'{d.name}:{e}')
            continue
        s, n = totals(groups)
        if n != EPISODES or s != success:
            reasons.append(f'{d.name}:progress success={s} episodes={n} != eval692 success={success}')
            continue
        return {'run': d.name, 'source': str(d), 'eval692': first, 'success': s, 'episodes': n,
                'pct': round(s / n * 100, 2), 'groups': groups}, reasons
    if not cands:
        reasons.append(f'{base}:missing')
    return None, reasons


def read_orig(repo: Path, eval_root: Path) -> dict:
    """原 run 三个 seed；任何不符抛 InputError。"""
    doc = repo / 'docs' / 'training-doc'
    cells = {}
    for seed in (0, 42):
        p = doc / f't1s-mm-mod-s{seed}' / 'records' / 'merged' / 'progress.json'
        groups = group_counts(json.loads(p.read_text(encoding='utf-8')))
        s, n = totals(groups)
        if n != EPISODES or s != ORIG_EXPECT[seed]:
            raise InputError(f'原 run seed {seed} 留档 success={s} episodes={n}，期望 {ORIG_EXPECT[seed]}/{EPISODES}')
        first, ev_s = read_eval692(eval_root / ORIG_LOCAL_RUN[seed] / 'EVAL692.txt')
        cross = 'not_on_disk'
        if first is not None:
            if ev_s != s:
                raise InputError(f'原 run seed {seed}：{ORIG_LOCAL_RUN[seed]} EVAL692 success={ev_s} 与留档 {s} 不符')
            cross = f'{ORIG_LOCAL_RUN[seed]} EVAL692 success={ev_s} 一致'
        cells[seed] = {'run': ORIG_LOCAL_RUN[seed], 'source': str(p.relative_to(repo)), 'eval_stack': 'AWS 本机',
                       'cross_check': cross, 'success': s, 'episodes': n, 'pct': round(s / n * 100, 2), 'groups': groups}
    p_main = doc / 'primary700-motion50k-gl' / 'records' / 'merged' / 'progress.json'
    p_bf = doc / 'binfilldemo-motion50k-gl' / 'records' / 'merged' / 'progress.json'
    prim = json.loads(p_main.read_text(encoding='utf-8'))
    bf = json.loads(p_bf.read_text(encoding='utf-8'))
    spliced = {g: (bf[g] if g.startswith('BinFill/') else prim[g]) for g in GROUPS}
    groups = group_counts(spliced)
    s, n = totals(groups)
    if n != EPISODES or s != ORIG_EXPECT[7]:
        raise InputError(f'原 run seed 7 拼接后 success={s} episodes={n}，期望 {ORIG_EXPECT[7]}/{EPISODES}')
    cells[7] = {'run': 'primary700-motion50k-gl + binfilldemo-motion50k-gl', 'eval_stack': 'GL',
                'source': f'{p_main.relative_to(repo)}（非 BinFill） + {p_bf.relative_to(repo)}（BinFill）',
                'note': SEED7_NOTE, 'success': s, 'episodes': n, 'pct': round(s / n * 100, 2), 'groups': groups}
    return cells


def summarize(eval_root: Path, repo: Path) -> dict:
    orig = read_orig(repo, eval_root)
    rows, missing = {}, []
    for ts in TRAININGS:
        cells = {}
        for seed in SEEDS:
            if ts == 'ts42':
                cells[seed] = orig[seed]
            else:
                cell, reasons = read_new(eval_root, ts, seed)
                if cell is None:
                    missing.append(f'{ts}-s{seed}')
                    cells[seed] = {'missing': True, 'reasons': reasons}
                else:
                    cell['eval_stack'] = 'AWS 本机'
                    cell['ignored'] = reasons
                    cells[seed] = cell
        have = [cells[s] for s in SEEDS if not cells[s].get('missing')]
        row = {'train_run': TRAIN_RUN[ts], 'seeds': {f'seed{s}': cells[s] for s in SEEDS},
               'complete': len(have) == len(SEEDS)}
        if have:
            agg = {g: [sum(c['groups'][g][0] for c in have), sum(c['groups'][g][1] for c in have)] for g in GROUPS}
            s, n = totals(agg)
            row['sum_over_seeds'] = {'seeds_counted': [x for x in SEEDS if not cells[x].get('missing')],
                                     'success': s, 'episodes': n, 'pct': round(s / n * 100, 2),
                                     'groups': {g: {'success': v[0], 'episodes': v[1],
                                                    'pct': round(v[0] / v[1] * 100, 2)} for g, v in agg.items()}}
        row['mean_pct_3seed'] = (round(statistics.mean(c['pct'] for c in have), 2) if row['complete'] else None)
        rows[ts] = row
    tmeans = {ts: rows[ts]['mean_pct_3seed'] for ts in TRAININGS if rows[ts]['mean_pct_3seed'] is not None}
    vals = [rows[ts]['seeds'][f'seed{s}']['pct'] for ts in TRAININGS for s in SEEDS
            if not rows[ts]['seeds'][f'seed{s}'].get('missing')]
    overall = {
        'training_means_pct': tmeans,
        'training_means_overall': ({'n': len(tmeans), 'mean_pct': round(statistics.mean(tmeans.values()), 2),
                                    'min_pct': min(tmeans.values()), 'max_pct': max(tmeans.values())} if tmeans else None),
        'cells_9': {'n': len(vals), 'mean_pct': round(statistics.mean(vals), 2), 'min_pct': min(vals),
                    'max_pct': max(vals)} if vals else None,
    }
    complete = sum(1 for ts in TRAININGS if rows[ts]['complete'])
    if not missing:
        verdict = f'MMTS_3SEED=PASS rows={complete} seeds={len(SEEDS)}'
    else:
        verdict = (f'MMTS_3SEED=PARTIAL rows={complete} cells={len(vals)}/{len(TRAININGS) * len(SEEDS)} '
                   f'missing={",".join(missing)}')
    return {'schema': 'mmts-3seed-1202', 'episodes': EPISODES, 'groups': list(GROUPS),
            'note': SEED7_NOTE + '；非布尔条目（预标 error）按失败计入分母',
            'rows': rows, 'overall': overall, 'verdict': verdict}


def fmt_cell(c):
    return '缺' if c.get('missing') else f"{c['success']}/{c['episodes']} ({c['pct']:.2f})"


def to_markdown(doc: dict) -> str:
    L = ['# MotionMEM 512+160 modulation 训练 seed × 评估 seed 汇总（1202）', '',
         f"每次评估 692 局，ckpt 50000。{doc['note']}。", '',
         '## 每次训练 × 每个评估 seed 的成功局数（括号为 %）', '',
         '| 训练 | seed 7 | seed 0 | seed 42 | 三 seed 均值（%） |', '|---|---|---|---|---|']
    for ts, row in doc['rows'].items():
        sd = row['seeds']
        m = '—' if row['mean_pct_3seed'] is None else f"{row['mean_pct_3seed']:.2f}"
        L.append(f"| {ts}（{row['train_run']}） | {fmt_cell(sd['seed7'])} | {fmt_cell(sd['seed0'])} | "
                 f"{fmt_cell(sd['seed42'])} | {m} |")
    hdr = '| 训练 | 评估 seed | ' + ' | '.join(doc['groups']) + ' | 合计 |'
    L += ['', '## 逐任务逐难度成功率（%）', '', hdr, '|' + '---|' * (len(doc['groups']) + 3)]
    for ts, row in doc['rows'].items():
        for key, c in row['seeds'].items():
            if c.get('missing'):
                L.append(f'| {ts} | {key} | ' + ' | '.join('缺' for _ in doc['groups']) + ' | 缺 |')
                continue
            L.append(f'| {ts} | {key} | ' + ' | '.join(f"{c['groups'][g][0] / c['groups'][g][1] * 100:.1f}"
                                                       for g in doc['groups']) + f" | {c['pct']:.2f} |")
        if 'sum_over_seeds' in row:
            a = row['sum_over_seeds']
            L.append(f"| {ts} | 三 seed 合计（{','.join(map(str, a['seeds_counted']))}） | "
                     + ' | '.join(f"{a['groups'][g]['pct']:.1f}" for g in doc['groups']) + f" | {a['pct']:.2f} |")
    o = doc['overall']
    L += ['', '## 总体', '']
    if o['training_means_overall']:
        t = o['training_means_overall']
        L.append(f"- 三次训练各自三 seed 均值：{', '.join(f'{k} {v:.2f}' for k, v in o['training_means_pct'].items())}；"
                 f"这 {t['n']} 个均值的总体均值 {t['mean_pct']:.2f}，最小 {t['min_pct']:.2f}，最大 {t['max_pct']:.2f}")
    if o['cells_9']:
        c = o['cells_9']
        L.append(f"- 全部（训练 × 评估 seed）数值 {c['n']} 个：均值 {c['mean_pct']:.2f}，范围 {c['min_pct']:.2f} ~ {c['max_pct']:.2f}")
    L += ['', f"判定：`{doc['verdict']}`", '']
    return '\n'.join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--eval-root', type=Path, default=EVAL_ROOT_DEFAULT)
    ap.add_argument('--repo', type=Path, default=REPO_DEFAULT)
    a = ap.parse_args(argv)
    try:
        doc = summarize(a.eval_root, a.repo)
    except (InputError, OSError, KeyError, json.JSONDecodeError) as e:
        print(f'MMTS_3SEED=FAIL reason={type(e).__name__}:{e}', flush=True)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'mmts_3seed.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (a.out / 'mmts_3seed.md').write_text(to_markdown(doc), encoding='utf-8')
    for ts, row in doc['rows'].items():
        print(f"MMTS_ROW train={ts} mean_pct={row['mean_pct_3seed']} "
              + ' '.join(f"s{s}={'missing' if row['seeds'][f'seed{s}'].get('missing') else row['seeds'][f'seed{s}']['success']}"
                         for s in SEEDS), flush=True)
    print(f"MMTS_3SEED_OUT json={a.out / 'mmts_3seed.json'} md={a.out / 'mmts_3seed.md'}", flush=True)
    print(doc['verdict'], flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

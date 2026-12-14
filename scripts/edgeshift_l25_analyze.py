#!/usr/bin/env python3
"""EdgeShift L2.5: validate Tera Term L2.4 UART logs, export CSV summaries.

Usage:
  python3 edgeshift_l25_analyze.py run1.txt run2.txt --out l25_results

Each input file may contain multiple complete EDGESHIFT_L24_BEGIN/END blocks.
Only complete, validated blocks contribute to results. No third-party dependencies.
"""
import argparse
import csv
import pathlib
import re
import statistics
import sys
from collections import defaultdict

POLICIES = ("FastOnly", "NeuralOnly", "ConfidenceOnly", "EdgeShift")
COUNT = 8
CONF = (30, 82, 61, 94, 40, 88, 52, 72)
ARRIVALS = (0, 0, 100000, 150000, 300000, 450000, 600000, 750000)
FAST_TICKS = 90000
NEURAL_EST = 290000
MARGIN = 20000
CONF_LIMIT = 75


def parse_kv(line):
    pieces = line.strip().split(',')
    return pieces[0], dict(piece.split('=', 1) for piece in pieces[1:] if '=' in piece)


def fail(errors, where, message):
    errors.append(f'{where}: {message}')


def expected_path(policy, conf, start, deadline):
    if policy == 'FastOnly':
        return 'F'
    if policy == 'NeuralOnly':
        return 'N'
    if conf >= CONF_LIMIT:
        return 'F'
    if policy == 'ConfidenceOnly':
        return 'N'
    return 'N' if (deadline > start and deadline - start >= NEURAL_EST + MARGIN) else 'F'


def validate_trial(trial, origin):
    errors = []
    rows = trial['requests']
    summaries = trial['summaries']
    if set(rows) != set(POLICIES):
        fail(errors, origin, f'policy sets {list(rows)} instead of {list(POLICIES)}')
    if set(summaries) != set(POLICIES):
        fail(errors, origin, 'missing/extra policy summaries')
    normalized = []
    for policy in POLICIES:
        records = rows.get(policy, [])
        if len(records) != COUNT:
            fail(errors, origin, f'{policy}: {len(records)} request records; expected {COUNT}')
            continue
        ids = []
        prev_finish = None
        success = 0
        neural = 0
        for record in records:
            where = f'{origin}, {policy}'
            try:
                rid = int(record['id'])
                arrival = int(record['arrival'])
                deadline = int(record['deadline'])
                conf = int(record['conf'])
                start = int(record['start'])
                finish = int(record['finish'])
                wait = int(record['wait'])
                met = int(record['met'])
                result = int(record['result'])
                path = record['path']
            except (ValueError, KeyError) as exc:
                fail(errors, where, f'bad request fields: {exc}')
                continue
            if rid < 0 or rid >= COUNT:
                fail(errors, where, f'out of range id={rid}')
                continue
            ids.append(rid)
            if arrival != ARRIVALS[rid] or deadline != ARRIVALS[rid] + 900000 or conf != CONF[rid]:
                fail(errors, where, f'request {rid} differs from shared workload')
            if not (arrival <= start <= finish):
                fail(errors, where, f'request {rid}: invalid arrival/start/finish')
            if prev_finish is not None and start < prev_finish:
                fail(errors, where, f'request {rid}: overlaps previous request')
            prev_finish = finish
            if wait != start - arrival:
                fail(errors, where, f'request {rid}: wait={wait} != start-arrival')
            if met not in (0, 1) or met != int(finish <= deadline):
                fail(errors, where, f'request {rid}: wrong deadline flag')
            if path not in ('F', 'N') or path != expected_path(policy, conf, start, deadline):
                fail(errors, where, f'request {rid}: wrong path {path}')
            if result != 0:
                fail(errors, where, f'request {rid}: ML API/result nonzero ({result})')
            success += met
            neural += (path == 'N')
            normalized.append({'source': trial['source'], 'run': trial['run'], 'policy': policy,
                               'id': rid, 'arrival': arrival, 'deadline': deadline, 'confidence': conf,
                               'path': path, 'start': start, 'finish': finish,
                               'wait': wait, 'service': finish - start,
                               'response': finish - arrival, 'met': met, 'result': result})
        if ids != list(range(COUNT)):
            fail(errors, origin, f'{policy}: expected ordered unique IDs 0..7, got {ids}')
        summary = summaries.get(policy)
        if summary is not None:
            try:
                expected = {'completed': COUNT, 'met': success, 'missed': COUNT - success,
                            'neural': neural, 'synthetic_fast': COUNT - neural}
                for k, value in expected.items():
                    if int(summary[k]) != value:
                        fail(errors, origin, f'{policy}: summary {k}={summary[k]} expected {value}')
            except (KeyError, ValueError) as exc:
                fail(errors, origin, f'{policy}: bad summary: {exc}')
    return normalized, errors


def collect(text, source):
    trials, errors = [], []
    trial = None
    run = 0
    current_policy = None
    for lineno, line in enumerate(text.splitlines(), 1):
        tag, kv = parse_kv(line)
        if tag == 'EDGESHIFT_L24_BEGIN':
            if trial is not None:
                fail(errors, source, 'new trial begins before previous trial ends')
            run += 1
            trial = {'source': source, 'run': run, 'requests': defaultdict(list),
                     'summaries': {}, 'error': []}
            current_policy = None
        elif tag == 'EDGESHIFT_L24_END':
            if trial is None:
                fail(errors, f'{source}:{lineno}', 'unmatched end marker')
            else:
                if current_policy is not None:
                    fail(trial['error'], source, 'unclosed policy')
                trials.append(trial)
                trial = None
                current_policy = None
        elif trial is not None:
            if tag == 'EDGESHIFT_POLICY_BEGIN':
                current_policy = kv.get('name')
            elif tag == 'POLICY_REQ':
                policy = kv.get('policy')
                if policy != current_policy:
                    fail(trial['error'], f'{source}:{lineno}', 'request outside matching policy block')
                trial['requests'][policy].append(kv)
            elif tag == 'EDGESHIFT_POLICY_END':
                policy = kv.get('name')
                if policy != current_policy or policy in trial['summaries']:
                    fail(trial['error'], f'{source}:{lineno}', 'mismatched/duplicate policy end')
                trial['summaries'][policy] = kv
                current_policy = None
            elif tag == 'EDGESHIFT_ERROR':
                fail(trial['error'], f'{source}:{lineno}', f'firmware error: {line}')
    if trial is not None:
        fail(errors, source, 'incomplete trial: EDGESHIFT_L24_END missing')
    return trials, errors


def write_csv(path, rows, keys):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=pathlib.Path)
    parser.add_argument('--out', type=pathlib.Path, default=pathlib.Path('l25_results'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    errors = []
    valid_trials = 0
    for log in args.logs:
        if not log.exists():
            errors.append(f'{log}: file not found')
            continue
        trials, parse_errors = collect(log.read_text(encoding='utf-8-sig', errors='replace'), log.name)
        errors.extend(parse_errors)
        for trial in trials:
            rows, validation_errors = validate_trial(trial, f'{log.name}:trial{trial["run"]}')
            validation_errors.extend(trial['error'])
            if validation_errors:
                errors.extend(validation_errors)
            else:
                valid_trials += 1
                all_rows.extend(rows)
    if not all_rows:
        errors.append('No complete, valid L2.4 trials found.')
    req_fields = ['source','run','policy','id','arrival','deadline','confidence','path','start','finish','wait','service','response','met','result']
    write_csv(args.out / 'hardware_requests.csv', all_rows, req_fields)
    summary_rows = []
    for policy in POLICIES:
        rows = [r for r in all_rows if r['policy'] == policy]
        if not rows:
            continue
        by_run = defaultdict(list)
        for row in rows:
            by_run[(row['source'], row['run'])].append(row)
        deadline_rates = [sum(r['met'] for r in rs)/len(rs) for rs in by_run.values()]
        neural_counts = [sum(r['path'] == 'N' for r in rs) for rs in by_run.values()]
        waits = [r['wait'] for r in rows]
        summary_rows.append({
            'policy': policy, 'valid_runs': len(by_run), 'requests': len(rows),
            'met': sum(r['met'] for r in rows), 'missed': sum(not r['met'] for r in rows),
            'deadline_success_pct': round(100 * statistics.mean(deadline_rates), 4),
            'run_success_sd_pct': round(100 * statistics.stdev(deadline_rates), 4) if len(deadline_rates) > 1 else '',
            'mean_neural_per_run': round(statistics.mean(neural_counts), 4),
            'mean_wait_ticks': round(statistics.mean(waits), 2),
            'mean_service_ticks': round(statistics.mean(r['service'] for r in rows), 2),
            'mean_response_ticks': round(statistics.mean(r['response'] for r in rows), 2),
        })
    sum_fields = ['policy','valid_runs','requests','met','missed','deadline_success_pct',
                  'run_success_sd_pct','mean_neural_per_run','mean_wait_ticks','mean_service_ticks','mean_response_ticks']
    write_csv(args.out / 'hardware_summary.csv', summary_rows, sum_fields)
    report = [f'EdgeShift L2.5 validation: {valid_trials} complete valid run(s), {len(all_rows)} request records.']
    for s in summary_rows:
        report.append(f'{s["policy"]:16s} met={s["met"]}/{s["requests"]} '
                      f'({s["deadline_success_pct"]:.1f}%), neural/run={s["mean_neural_per_run"]:.2f}, '
                      f'mean_wait_ticks={s["mean_wait_ticks"]:.1f}')
    report.append(f'Errors: {len(errors)}')
    report.extend('ERROR: ' + e for e in errors)
    output = '\n'.join(report) + '\n'
    (args.out / 'validation.txt').write_text(output, encoding='utf-8')
    print(output)
    print(f'CSV and validation files: {args.out.resolve()}')
    if errors:
        sys.exit(1)


if __name__ == '__main__':
    main()

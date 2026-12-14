#!/usr/bin/env python3
"""EdgeShift L2.6 figures from the actual L2.5 CSV summary.
Usage: python3 scripts/edgeshift_l26_figures.py results/hardware/analyzed/hardware_summary.csv --out docs/figures
Requires matplotlib; pip install matplotlib if needed.
"""
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def create_figures(summary_path: Path, output: Path):
    with summary_path.open(newline='', encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    expected=['FastOnly','NeuralOnly','ConfidenceOnly','EdgeShift']
    by_name={x['policy']:x for x in records}
    missing=[x for x in expected if x not in by_name]
    if missing: raise ValueError('Missing policies: '+', '.join(missing))
    policies=expected; records=[by_name[p] for p in policies]
    output.mkdir(parents=True,exist_ok=True)
    def save(name):
        plt.tight_layout();plt.savefig(output/name,dpi=180,bbox_inches='tight');plt.close()
    plt.figure(figsize=(8,4.8))
    vals=[float(r['deadline_success_pct']) for r in records]
    bars=plt.bar(policies, vals)
    plt.ylabel('Deadline success (%)');plt.ylim(0,112)
    plt.title('E84 deadline completion (synthetic arrival/deadline trace)')
    for b,v in zip(bars,vals): plt.text(b.get_x()+b.get_width()/2,v+2,f'{v:g}%',ha='center')
    plt.figtext(.5,-.015,'Fast path is synthetic busy-wait and generates no prediction.',ha='center',fontsize=9)
    save('hardware_deadline_success.png')
    plt.figure(figsize=(8,4.8))
    neural=[float(r['mean_neural_per_run']) for r in records]
    fast=[8-x for x in neural]
    plt.bar(policies,neural,label='Real neural inference')
    plt.bar(policies,fast,bottom=neural,label='Synthetic fast (no prediction)')
    plt.ylabel('Requests per 8-request run');plt.ylim(0,9)
    plt.title('Path selection on PSoC Edge E84');plt.legend()
    save('hardware_path_mix.png')
    plt.figure(figsize=(8,4.8))
    waits=[float(r['mean_wait_ticks']) for r in records]
    bars=plt.bar(policies,waits)
    plt.ylabel('Mean queue wait (hardware timer ticks)')
    plt.title('Average waiting time over validated runs')
    for b,v in zip(bars,waits):plt.text(b.get_x()+b.get_width()/2,v+11000,f'{v:,.0f}',ha='center',fontsize=9)
    plt.ylim(0,max(waits)*1.18)
    save('hardware_mean_wait.png')
    print('Figures created in',output)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('--out',type=Path,default=Path('docs/figures'))
    a=parser.parse_args();create_figures(a.summary,a.out)

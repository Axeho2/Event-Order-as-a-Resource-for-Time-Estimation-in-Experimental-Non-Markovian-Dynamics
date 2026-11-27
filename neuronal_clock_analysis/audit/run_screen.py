#!/usr/bin/env python3
"""Run the prespecified full protocol on all additional usable recordings.

At most two child analyses run concurrently. No record is selected by outcome.
Failed analyses remain explicit in the manifest and must be reviewed.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time


ROOT=Path(__file__).resolve().parents[1]
MANIFEST=Path(__file__).resolve().parent/'run_screen_manifest.json'
EXCLUDE={
    'BIC_recordings/d1_basal.mat':'no physical sampling frequency metadata',
    'BIC_recordings/d1_BIC.mat':'no physical sampling frequency metadata',
    'BIC_recordings/d2_basal.mat':'primary analysis owned by parent',
    'BIC_recordings/d2_BIC.mat':'primary analysis owned by parent',
    'SPONT_recordings/d12_spont.mat':'overlaps fully with retained d9 event subset',
    'SPONT_recordings/d13_spont.mat':'overlaps fully with retained d10 event subset',
    'SPONT_recordings/d14_spont.mat':'overlaps fully with retained d11 event subset',
}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save(manifest):
    MANIFEST.write_text(json.dumps(manifest,indent=2))


def aggregate(records):
    import pandas as pd
    comparisons=[];metrics=[];overview=[]
    for record in records:
        p=Path(record);category=p.parent.name.split('_')[0].lower()
        label=f'screen_{category}_{p.stem}'
        directory=ROOT/'results'/label
        required=['config.json','metrics.csv','comparison.csv','fold_metrics.csv']
        if not all((directory/name).exists() for name in required):
            overview.append({'record':record,'label':label,'completed':False})
            continue
        c=pd.read_csv(directory/'comparison.csv');m=pd.read_csv(directory/'metrics.csv')
        comparisons.append(c);metrics.append(m)
        row={'record':record,'label':label,'completed':True}
        for _,v in c.iterrows():
            row[f'J_ratio_tau_{v.nominal_tau:g}']=v.J_ratio_Sigma_over_N
        for model in ('N','Sigma'):
            mm=m[m.model==model]
            row[f'{model}_maximum_absolute_relative_bias']=float(mm.relative_bias.abs().max())
            row[f'{model}_minimum_response_slope']=float(mm.response_slope.min())
            row[f'{model}_maximum_response_slope']=float(mm.response_slope.max())
            row[f'{model}_maximum_negative_fraction']=float(mm.negative_fraction.max())
            row[f'{model}_n_folds']=int(mm.n_folds.min())
        overview.append(row)
    if comparisons:
        pd.concat(comparisons,ignore_index=True).to_csv(ROOT/'results'/'screen_all_comparison.csv',index=False)
        pd.concat(metrics,ignore_index=True).to_csv(ROOT/'results'/'screen_all_metrics.csv',index=False)
    pd.DataFrame(overview).to_csv(ROOT/'results'/'screen_overview.csv',index=False)
    progress={'updated_utc':timestamp(),'n_expected':len(records),
              'n_completed':sum(x['completed'] for x in overview),
              'records':overview}
    (ROOT/'results'/'screen_progress.json').write_text(json.dumps(progress,indent=2))
    print('AGGREGATED',progress['n_completed'],'of',progress['n_expected'],flush=True)


def main():
    global MANIFEST
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reverse-tail',action='store_true',help='Extra workers: take currently queued records in reverse order; requires per-label source lock.')
    parser.add_argument('--retry-failed',action='store_true',help='Retry failed extra-controller attempts with the unchanged protocol.')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--aggregate-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=2:
        raise ValueError('Each controller permits at most two children')
    records=[str(p.relative_to(ROOT/'raw')) for p in sorted((ROOT/'raw').rglob('*.mat'))
             if str(p.relative_to(ROOT/'raw')) not in EXCLUDE]
    assert len(records)==20
    if args.aggregate_only:
        aggregate(records)
        return
    if args.reverse_tail and args.retry_failed:
        raise ValueError('Select one auxiliary mode')
    if args.retry_failed:
        previous=json.loads(MANIFEST.with_name('run_screen_extra_manifest.json').read_text())
        failed={x['record'] for x in previous['records'] if x['status']=='failed'}
        records=[r for r in records if r in failed]
        MANIFEST=MANIFEST.with_name('run_screen_retry_manifest.json')
    if args.reverse_tail:
        previous=json.loads(MANIFEST.read_text())
        queued={x['record'] for x in previous['records'] if x['status']=='queued'}
        records=[r for r in records[::-1] if r in queued]
        if 'def analysis_lock(' not in (ROOT/'src'/'clock_analysis.py').read_text():
            raise RuntimeError('Extra workers require source per-label locking')
        MANIFEST=MANIFEST.with_name('run_screen_extra_manifest.json')
    manifest={'created_utc':timestamp(),'protocol':{'folds':'0,1,2,3,4','cap':1200,'guard_seconds':9.,
                'delta':.2,'ridges':[.003,.03,.3,3.,30.,300.,3000.],'bootstrap_replicates':500,
                'max_parallel_processes':args.workers,'threadpool_threads_each':2,
                'extra_reverse_tail_controller':args.reverse_tail,'retry_failed_attempts':args.retry_failed},
              'exclusions':EXCLUDE,'records':[],
              'source_sha256_at_start':hashlib.sha256((ROOT/'src'/'clock_analysis.py').read_bytes()).hexdigest()}
    for record in records:
        p=Path(record)
        category=p.parent.name.split('_')[0].lower()
        label=f'screen_{category}_{p.stem}'
        manifest['records'].append({'record':record,'label':label,'status':'queued'})
    save(manifest)
    pending=list(range(len(records)))
    running={}
    started=time.monotonic()
    while pending or running:
        while pending and len(running)<args.workers:
            i=pending.pop(0); item=manifest['records'][i]
            directory=ROOT/'results'/item['label'];directory.mkdir(parents=True,exist_ok=True)
            outputs=[directory/x for x in ('config.json','metrics.csv','comparison.csv','fold_metrics.csv')]
            if all(p.exists() for p in outputs):
                item['status']='already_completed';save(manifest)
                print('SKIP_COMPLETED',item['label'],flush=True)
                continue
            command=[sys.executable,str(ROOT/'src'/'clock_analysis.py'),
                     '--record',item['record'],'--label',item['label'],
                     '--folds','0,1,2,3,4','--cap','1200','--guard','9',
                     '--delta','.2','--ridges','.003,.03,.3,3,30,300,3000','--bootstrap','500']
            env=os.environ.copy()
            env.update({'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                        'NUMEXPR_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})
            log=(directory/'run.log').open('a')
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
            item.update(status='running',started_utc=timestamp(),pid=process.pid,command=command)
            running[i]=(process,log,time.monotonic())
            print('STARTED',item['label'],'PID',process.pid,flush=True);save(manifest)
        for i,(process,log,began) in list(running.items()):
            code=process.poll()
            if code is None:continue
            log.close();item=manifest['records'][i]
            item.update(status='completed' if code==0 else 'failed',returncode=code,
                        ended_utc=timestamp(),elapsed_seconds=time.monotonic()-began)
            del running[i]
            print('FINISHED',item['label'],'status',item['status'],'seconds',round(item['elapsed_seconds'],1),flush=True)
            save(manifest)
        if running:time.sleep(2)
    manifest['total_elapsed_seconds']=time.monotonic()-started
    manifest['ended_utc']=timestamp()
    manifest['all_successful']=all(i['status'] in ('completed','already_completed') for i in manifest['records'])
    save(manifest)
    print('SURVEY_FINISHED',manifest['all_successful'],'seconds',round(manifest['total_elapsed_seconds'],1),flush=True)
    aggregate([str(p.relative_to(ROOT/'raw')) for p in sorted((ROOT/'raw').rglob('*.mat'))
               if str(p.relative_to(ROOT/'raw')) not in EXCLUDE])


if __name__=='__main__':
    main()

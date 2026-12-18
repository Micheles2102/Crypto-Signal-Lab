"""Final read-only-parent calibration diagnostic; no market estimator is refit."""
from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from filelock import FileLock
from . import transform_increment as engine

BASE=engine.BASE
OUTPUT=BASE/'output/causal-bias-calibration-2026-11-05'
PARENTS=('transform-increment','multisignal-transform')


def _logit(p):
    p=np.clip(p,1e-6,1-1e-6)
    return np.log(p/(1-p))


def _sigmoid(x): return 1/(1+np.exp(-np.clip(x,-40,40)))


def fit_bias(v,p,actual,classes):
    v,p,actual,classes=map(np.asarray,(v,p,actual,classes))
    if (v.ndim!=1 or len(v)==0 or any(a.shape!=v.shape for a in (p,actual,classes)) or
        not np.isfinite([v,p,actual,classes]).all() or (v<=0).any() or
        (actual<=0).any() or ((p<0)|(p>1)).any() or not np.isin(classes,[0,1]).all()):
        raise ValueError('Invalid causal calibration arrays')
    factor=float(np.clip(np.dot(v,actual)/np.dot(v,v),.5,2.))
    logits=_logit(p); lo=-5.; hi=5.; prevalence=float(classes.mean())
    for _ in range(70):
        mid=(lo+hi)/2
        if _sigmoid(logits+mid).mean()<prevalence: lo=mid
        else: hi=mid
    return factor,(lo+hi)/2


def apply_bias(v,p,factor,offset):
    probability=np.asarray(p).copy() if offset==0 else _sigmoid(_logit(np.asarray(p))+offset)
    return np.asarray(v)*factor,probability


def validation_targets(saved,cutoff):
    cutoff=pd.Timestamp(cutoff)
    decision=pd.to_datetime(saved['decision_time'],utc=True)
    end=pd.to_datetime(saved['target_end'],utc=True)
    mask=(saved['asset']=='BTCUSDT')&(decision>=cutoff-pd.Timedelta(days=180))&(end<=cutoff)
    return saved['target_volatility'][mask]


def load_parent_checkpoint(path):
    # The first frozen runner was invoked with -m and serialized __main__.ForecastPair.
    import __main__
    sentinel=object(); previous=getattr(__main__,'ForecastPair',sentinel)
    if previous is not sentinel and previous is not engine.ForecastPair:
        raise ValueError('Conflicting legacy checkpoint class')
    __main__.ForecastPair=engine.ForecastPair
    try: return joblib.load(path)
    finally:
        if previous is sentinel: delattr(__main__,'ForecastPair')
        else: __main__.ForecastPair=previous


def context():
    first=BASE/'output/transform-increment-2026-11-05'
    parent_identity=json.loads((first/'identity.json').read_text())
    old=json.loads((BASE/'output/transformer-multicrypto-2026-11-05/manifest.json').read_text())
    engine.verify_frozen_cache(old['config']['feature_cache'],old['data_signature'],parent_identity['feature_cache'])
    path=Path(old['config']['feature_cache'])/f"sequences-{old['data_signature']}.npz"
    with np.load(path,allow_pickle=False) as values:
        saved={k:values[k].copy() for k in ('asset','decision_time','target_end','target_volatility')}
    identity={'source_sha256':engine._hash(__file__),'target_cache_sha256':engine._hash(path),
        'historical_only':True,'new_market_estimator_fits':0,'parents':{}}
    for name,count,module in [('transform-increment',40,'transform_increment.py'),
                              ('multisignal-transform',32,'multisignal_transform.py')]:
        root=BASE/f'output/{name}-2026-11-05'; work=BASE/f'.superpowers/sdd/2026-11-05-{name}'
        selected=engine.load_frozen_selection(root); ident=json.loads((root/'identity.json').read_text())
        if engine._hash(BASE/'crypto_signal_lab'/module)!=ident['source_sha256']:
            raise ValueError('Parent source differs')
        records=sorted((work/'attempts').glob('*.json'))
        if len(records)!=count: raise ValueError('Parent attempt count differs')
        for record in records:
            r=json.loads(record.read_text()); key=r['key']
            if (r['status']!='complete' or r['spec']['context']!=engine._hash(root/'identity.json') or
                engine._hash(root/f'case-{key}.joblib')!=r['checkpoint_sha256'] or
                engine._hash(root/f'case-{key}.csv')!=r['prediction_sha256']):
                raise ValueError('Parent case identity/hash differs')
        identity['parents'][name]={'identity_sha256':engine._hash(root/'identity.json'),
            'selection_sha256':engine._hash(root/'selection.json'),
            'attempts_sha256':sha256(b''.join(p.read_bytes() for p in records)).hexdigest(),
            'selected_recipe':selected['recipe']}
    OUTPUT.mkdir(parents=True,exist_ok=True); (OUTPUT/'.gitignore').write_text('*\n')
    path=OUTPUT/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity: raise ValueError('Frozen calibration identity differs')
    if not path.exists(): engine._write_json(path,identity)
    return saved,identity


def corrected_cases(stage,saved,identity,flags=None):
    rows=[]; parameters=[]
    for name in PARENTS:
        root=BASE/f'output/{name}-2026-11-05'; work=BASE/f'.superpowers/sdd/2026-11-05-{name}'
        recipe=identity['parents'][name]['selected_recipe']
        for block in range(1,3 if stage=='screen' else 7):
            prefix=f'{stage}-{recipe}'; base_key=f'{prefix}-traditional-{block}'
            baseline=load_parent_checkpoint(root/f'case-{base_key}.joblib')
            cutoff=baseline.audit['cutoff']; actual=validation_targets(saved,cutoff)
            classes=(actual>baseline.threshold).astype(int)
            for group in engine.GROUPS:
                key=f'{prefix}-{group}-{block}'
                pair=load_parent_checkpoint(root/f'case-{key}.joblib')
                record=json.loads((work/f'attempts/{key}.json').read_text())
                wv=record['regression_weight']; wp=record['classification_weight']
                vv=baseline.validation_v if group=='traditional' else (1-wv)*baseline.validation_v+wv*pair.validation_v
                vp=baseline.validation_p if group=='traditional' else (1-wp)*baseline.validation_p+wp*pair.validation_p
                factor,offset=fit_bias(vv,vp,actual,classes)
                if flags is not None:
                    if not flags[name]['regression']: factor=1.
                    if not flags[name]['classification']: offset=0.
                frame=pd.read_csv(root/f'case-{key}.csv',parse_dates=['decision_time','target_end'])
                frame['uncalibrated_volatility']=frame.volatility
                frame['uncalibrated_probability']=frame.probability
                frame['volatility'],frame['probability']=apply_bias(frame.volatility,frame.probability,factor,offset)
                frame['study']=name; engine._score(frame); rows.append(frame)
                parameters.append({'study':name,'case':key,'factor':factor,'offset':offset,
                    'validation_samples':len(actual),'cutoff':cutoff,'last_validation_label_time':cutoff})
    return pd.concat(rows,ignore_index=True),parameters


def choose_flags(frame):
    choices={}
    for name in PARENTS:
        part=frame[(frame.study==name)&(frame['group']=='traditional')]
        choices[name]={'regression':bool(np.mean((part.volatility-part.actual)**2)<
            np.mean((part.uncalibrated_volatility-part.actual)**2)),
            'classification':bool(np.mean((part.probability-part.actual_class)**2)<
            np.mean((part.uncalibrated_probability-part.actual_class)**2))}
    return choices


def calibration_evidence(frame):
    evidence={}
    for name,study in frame.groupby('study'):
        results={}
        for (recipe,group),part in study.groupby(['recipe','group']):
            reference=study[(study['recipe']==recipe)&(study['group']=='traditional')]
            before=part.assign(volatility=part.uncalibrated_volatility,probability=part.uncalibrated_probability)
            matched=engine.paired_evidence(part,reference)
            own=engine.paired_evidence(part,before)
            results[f'{recipe}/{group}']={'matched_traditional':matched,'calibration_vs_uncalibrated':own,
                'incremental_joint_historical_gate':bool(group!='traditional' and
                    all(matched[m]['historical_gate'] for m in ('rmse','brier'))),
                'calibration_joint_historical_gate':bool(all(own[m]['historical_gate'] for m in ('rmse','brier')))}
        evidence[name]=results
    return evidence


def calibration_summary(frame):
    rows=[]
    for (study,recipe,group),part in frame.groupby(['study','recipe','group']):
        before=part.assign(volatility=part.uncalibrated_volatility,probability=part.uncalibrated_probability)
        for view,values in [('uncalibrated_blend',engine._score(before)),
                            ('calibrated_blend',engine._score(part)),('parent_raw',engine._score(part,'raw'))]:
            rows.append({'study':study,'recipe':recipe,'group':group,'view':view,**values})
    return pd.DataFrame(rows)


def run(stage):
    saved,identity=context(); root=OUTPUT; decision=root/'selection.json'
    if stage=='screen':
        frame,parameters=corrected_cases(stage,saved,identity)
        path=root/'screen_predictions.csv'; frame.to_csv(path,index=False)
        chosen={'flags':choose_flags(frame),'identity_sha256':engine._hash(root/'identity.json'),
            'screen_predictions_sha256':engine._hash(path)}
        if decision.exists() and json.loads(decision.read_text())!=chosen: raise ValueError('Frozen calibration choice differs')
        if not decision.exists(): engine._write_json(decision,chosen)
    else:
        chosen=json.loads(decision.read_text())
        screen=pd.read_csv(root/'screen_predictions.csv')
        if (chosen['identity_sha256']!=engine._hash(root/'identity.json') or
            chosen['screen_predictions_sha256']!=engine._hash(root/'screen_predictions.csv') or
            chosen['flags']!=choose_flags(screen)):
            raise ValueError('Calibration development choice/hash differs')
        frame,parameters=corrected_cases(stage,saved,identity,chosen['flags'])
        frame.to_csv(root/'predictions.csv',index=False)
        calibration_summary(frame).to_csv(root/'summary.csv',index=False)
        engine._write_json(root/'evidence.json',calibration_evidence(frame))
    engine._write_json(root/f'{stage}_parameters.json',parameters)
    return chosen


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['screen','evaluate'],required=True)
    args=parser.parse_args()
    with FileLock(str(OUTPUT)+'.lock'): print(json.dumps(run(args.stage)),flush=True)

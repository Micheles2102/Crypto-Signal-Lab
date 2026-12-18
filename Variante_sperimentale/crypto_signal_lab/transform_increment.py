"""Controlled incremental transform information, causal recent refits, real BTC."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from filelock import FileLock
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

GROUPS=('traditional','fourier','scattering','combined')
RECIPES=('linear','boosting')
SEED=20261105
BASE=Path(__file__).resolve().parent.parent
WORK=BASE/'.superpowers/sdd/2026-11-05-transform-increment'
OUTPUT=BASE/'output/transform-increment-2026-11-05'


def feature_matrix(data,group):
    parts={'traditional':[data.traditional],
           'fourier':[data.traditional,data.fourier],
           'scattering':[data.traditional,data.scattering_summary],
           'combined':[data.traditional,data.fourier,data.scattering_summary]}
    if group not in parts: raise ValueError('Unknown feature group')
    x=np.concatenate(parts[group],axis=1)
    if not np.isfinite(x).all(): raise ValueError('Non-finite input features')
    return x


def temporal_partition(data,cutoff):
    if set(data.asset)!={'BTCUSDT'}: raise ValueError('BTC-only controlled experiment')
    cutoff=pd.Timestamp(cutoff)
    if cutoff.tzinfo is None: raise ValueError('UTC-aware cutoff required')
    start=cutoff-pd.Timedelta(days=1095); boundary=cutoff-pd.Timedelta(days=180)
    eligible=(data.target_end<=cutoff)&(data.decision_time>=start)
    train=data.take(eligible & (data.target_end<=boundary))
    val=data.take(eligible & (data.decision_time>=boundary))
    full=data.take(eligible)
    if len(train)<180 or len(val)<60: raise ValueError('Insufficient chronological history')
    return train,val,full


def choose_blend(base,extra,actual):
    base,extra,actual=map(lambda a:np.asarray(a,dtype=float),(base,extra,actual))
    if (base.shape!=extra.shape or base.shape!=actual.shape or base.ndim!=1 or
        not len(base) or not np.isfinite([base,extra,actual]).all()):
        raise ValueError('Invalid blend arrays')
    return min((0.,.25,.5,.75,1.),key=lambda w:(np.mean(((1-w)*base+w*extra-actual)**2),w))


def _checked(v,p):
    if not np.isfinite(v).all() or not np.isfinite(p).all():
        raise FloatingPointError('Non-finite prediction')
    if np.any(p<0) or np.any(p>1): raise FloatingPointError('Invalid probability')
    return np.maximum(v,1e-12),p


@dataclass
class ForecastPair:
    group: str
    recipe: str
    scaler: object
    regressor: object
    classifier: object
    threshold: float
    smear: float
    validation_v: np.ndarray
    validation_p: np.ndarray
    audit: dict

    def predict(self,data):
        x=self.scaler.transform(feature_matrix(data,self.group))
        raw=self.regressor.predict(x)
        with np.errstate(over='raise',invalid='raise'):
            v=np.exp(raw)*self.smear if self.recipe=='linear' else raw
        return _checked(v,self.classifier.predict_proba(x)[:,1])


def _smear(actual,prediction):
    with np.errstate(over='raise',invalid='raise'):
        value=float(np.mean(np.exp(actual-prediction)))
    if not np.isfinite(value) or value<=0: raise FloatingPointError('Invalid smearing')
    return value


def fit_group(data,cutoff,group,recipe):
    train,val,full=temporal_partition(data,cutoff)
    if recipe not in RECIPES: raise ValueError('Unknown learner recipe')
    threshold=float(np.median(train.target_volatility))
    y=(train.target_volatility>threshold).astype(int)
    vy=(val.target_volatility>threshold).astype(int)
    fy=(full.target_volatility>threshold).astype(int)
    if len(np.unique(y))!=2: raise ValueError('Single-class inner training')
    inner_scaler=StandardScaler().fit(feature_matrix(train,group))
    x=inner_scaler.transform(feature_matrix(train,group)); z=inner_scaler.transform(feature_matrix(val,group))
    scaler=StandardScaler().fit(feature_matrix(full,group)); f=scaler.transform(feature_matrix(full,group))
    if recipe=='linear':
        candidates=[]
        for alpha in (.1,1.,10.,100.):
            model=Ridge(alpha=alpha).fit(x,train.target_log_volatility)
            s=_smear(train.target_log_volatility,model.predict(x))
            v=np.exp(model.predict(z))*s
            candidates.append((float(np.mean((v-val.target_volatility)**2)),alpha,v))
        _,alpha,validation_v=min(candidates,key=lambda a:(a[0],a[1]))
        candidates=[]
        for c in (.01,.1,1.,10.):
            model=LogisticRegression(C=c,max_iter=1000,random_state=SEED).fit(x,y)
            p=model.predict_proba(z)[:,1]
            candidates.append((float(np.mean((p-vy)**2)),c,p))
        _,c,validation_p=min(candidates,key=lambda a:(a[0],a[1]))
        reg=Ridge(alpha=alpha).fit(f,full.target_log_volatility)
        clf=LogisticRegression(C=c,max_iter=1000,random_state=SEED).fit(f,fy)
        smear=_smear(full.target_log_volatility,reg.predict(f))
        parameters={'alpha':alpha,'C':c}; fits=10
    else:
        settings=dict(learning_rate=.05,max_leaf_nodes=7,max_depth=3,min_samples_leaf=60,
            l2_regularization=10.,max_bins=63,random_state=SEED)
        tune=dict(max_iter=200,early_stopping=True,n_iter_no_change=20,tol=1e-7)
        reg=HistGradientBoostingRegressor(**settings,**tune,scoring='neg_mean_squared_error')
        clf=HistGradientBoostingClassifier(**settings,**tune,scoring='neg_brier_score')
        reg.fit(x,train.target_volatility,X_val=z,y_val=val.target_volatility)
        clf.fit(x,y,X_val=z,y_val=vy)
        validation_v,validation_p=_checked(reg.predict(z),clf.predict_proba(z)[:,1])
        parameters={'reg_iterations':int(reg.n_iter_),'clf_iterations':int(clf.n_iter_)}
        reg=HistGradientBoostingRegressor(**settings,max_iter=reg.n_iter_,early_stopping=False).fit(f,full.target_volatility)
        clf=HistGradientBoostingClassifier(**settings,max_iter=clf.n_iter_,early_stopping=False).fit(f,fy)
        smear=1.; fits=4
    validation_v,validation_p=_checked(validation_v,validation_p)
    audit={'cutoff':pd.Timestamp(cutoff).isoformat(),'threshold':threshold,
        'inner_train_rows':len(train),'validation_rows':len(val),'refit_rows':len(full),
        'inner_max_label_time':train.target_end.max().isoformat(),
        'validation_start':val.decision_time.min().isoformat(),
        'validation_max_label_time':val.target_end.max().isoformat(),
        'refit_max_label_time':full.target_end.max().isoformat(),
        'parameters':parameters,'sklearn_fits':fits,'scaler_fits':2,'features':f.shape[1],
        'regression_training_target':'log_volatility' if recipe=='linear' else 'volatility',
        'positive_prediction_floor':1e-12}
    return ForecastPair(group,recipe,scaler,reg,clf,threshold,smear,validation_v,validation_p,audit)


def _hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


class AttemptStore:
    """A reservation survives interruption; this study never retries its fitting."""
    def __init__(self,path,limit=48):
        self.path=Path(path); self.limit=limit
        self.path.mkdir(parents=True,exist_ok=True)
        budget=self.path/'budget'
        with FileLock(str(self.path)+'.lock'):
            if budget.exists() and budget.read_text()!=str(limit):
                raise ValueError('Cannot change existing training budget')
            if not budget.exists(): budget.write_text(str(limit))

    def reserve(self,key,spec):
        with FileLock(str(self.path)+'.lock'):
            path=self.path/f'{key}.json'
            if path.exists(): raise RuntimeError('Attempt already reserved; no repeated training')
            if len(list(self.path.glob('*.json')))>=self.limit: raise RuntimeError('Training budget exhausted')
            with path.open('x',encoding='utf-8') as handle:
                json.dump({'key':key,'spec':spec,'status':'reserved'},handle,indent=2)

    def read(self,key):
        path=self.path/f'{key}.json'
        return json.loads(path.read_text()) if path.exists() else None

    def finish(self,key,record):
        path=self.path/f'{key}.json'; previous=self.read(key)
        if previous is None or previous['status']!='reserved':
            raise RuntimeError('Invalid attempt transition')
        _write_json(path,{**previous,**record})


def _score(frame,view='blended'):
    v=frame.raw_volatility.to_numpy() if view=='raw' else frame.volatility.to_numpy()
    p=frame.raw_probability.to_numpy() if view=='raw' else frame.probability.to_numpy()
    actual=frame.actual.to_numpy(); y=frame.actual_class.to_numpy()
    if not np.isfinite([v,p,actual,y]).all() or np.any(v<=0) or np.any((p<0)|(p>1)):
        raise ValueError('Invalid finite paired predictions')
    return {'rmse':float(np.sqrt(np.mean((v-actual)**2))),
            'brier':float(np.mean((p-y)**2)),'mae':float(np.mean(abs(v-actual))),
            'bias':float(np.mean(v-actual)),'mean_probability':float(np.mean(p)),
            'positive_fraction':float(np.mean(y)),'weeks':len(frame)}


def cached_case(data,dates,group,recipe,phase,block,root,store,baseline=None):
    root=Path(root); key=f'{phase}-{recipe}-{group}-{block}'
    cp=root/f'case-{key}.joblib'; csv=root/f'case-{key}.csv'
    context=_hash(root/'identity.json')
    selection_hash=_hash(root/'selection.json') if phase=='evaluate' else None
    spec={'context':context,'selection_hash':selection_hash,'group':group,'recipe':recipe,
        'phase':phase,'block':block,'dates':[x.isoformat() for x in dates]}
    with FileLock(str(cp)+'.lock'):
        entry=store.read(key)
        if entry is not None:
            if entry['spec']!=spec: raise ValueError('Attempt identity mismatch')
            if entry['status']!='complete': raise RuntimeError('Interrupted/failed attempt; automatic refit forbidden')
            if _hash(cp)!=entry['checkpoint_sha256'] or _hash(csv)!=entry['prediction_sha256']:
                raise ValueError('Checkpoint/prediction hash mismatch')
            result=pd.read_csv(csv,parse_dates=['decision_time','target_end'])
            _score(result); _score(result,'raw')
            return joblib.load(cp),result
        store.reserve(key,spec)
        try:
            pair=fit_group(data,dates[0],group,recipe)
            test=data.take(data.decision_time.isin(dates))
            if len(test)!=len(dates) or not test.decision_time.equals(dates):
                raise ValueError('Missing or reordered evaluation dates')
            raw_v,raw_p=pair.predict(test)
            if group=='traditional':
                wv=wp=0.; v,p=raw_v,raw_p
            else:
                if baseline is None or baseline.recipe!=recipe or baseline.group!='traditional':
                    raise ValueError('Matched traditional baseline required')
                for name in ('threshold','inner_max_label_time','validation_start','refit_max_label_time'):
                    if pair.audit[name]!=baseline.audit[name]: raise ValueError('Unpaired training/threshold')
                validation=temporal_partition(data,dates[0])[1]
                wv=choose_blend(baseline.validation_v,pair.validation_v,validation.target_volatility)
                wp=choose_blend(baseline.validation_p,pair.validation_p,
                    (validation.target_volatility>pair.threshold).astype(int))
                bv,bp=baseline.predict(test)
                v=(1-wv)*bv+wv*raw_v; p=(1-wp)*bp+wp*raw_p
            result=pd.DataFrame({'decision_time':test.decision_time,'target_end':test.target_end,
                'actual':test.target_volatility,'actual_class':(test.target_volatility>pair.threshold).astype(int),
                'threshold':pair.threshold,'volatility':v,'probability':p,
                'raw_volatility':raw_v,'raw_probability':raw_p,'regression_weight':wv,
                'classification_weight':wp,'block':block,'group':group,'recipe':recipe})
            _score(result); _score(result,'raw')
            joblib.dump(pair,cp); result.to_csv(csv,index=False)
            store.finish(key,{'status':'complete','audit':pair.audit,'regression_weight':wv,
                'classification_weight':wp,'checkpoint_sha256':_hash(cp),'prediction_sha256':_hash(csv)})
        except Exception as exc:
            entry=store.read(key)
            if entry['status']=='reserved': store.finish(key,{'status':'failed','error':repr(exc)})
            raise
        print(json.dumps({'case':key,'sklearn_fits':pair.audit['sklearn_fits'],
            'weights':[wv,wp],'attempts':len(list(store.path.glob('*.json')))}),flush=True)
        return pair,result


def summarize(frame,development=False):
    rows=[]
    for (recipe,group),part in frame.groupby(['recipe','group']):
        for view in ('raw','blended'):
            row={'recipe':recipe,'group':group,'view':view,**_score(part,view)}
            if development:
                scores=[_score(fold,view) for _,fold in part.groupby('block')]
                for metric in ('rmse','brier','mae'):
                    row[metric]=float(np.mean([x[metric] for x in scores]))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(['view','rmse','recipe','group'])


def freeze_selection(root,summary):
    root=Path(root); path=root/'selection.json'
    table=summary[summary['view']=='blended'].copy()
    traditional=table[table['group']=='traditional']
    table['score']=table.rmse/traditional.rmse.min()+table.brier/traditional.brier.min()
    best=table.sort_values(['score','recipe','group']).iloc[0]
    control=table[table['group']=='traditional'].sort_values(['score','recipe']).iloc[0]
    selection={'recipe':str(best.recipe),'group':str(best.group),'traditional_recipe':str(control.recipe),
        'criterion':'minimum normalized RMSE+Brier on development only; same recipe evaluated for all four groups',
        'identity_sha256':_hash(root/'identity.json'),
        'screen_predictions_sha256':_hash(root/'screen_predictions.csv'),
        'screen_summary_sha256':_hash(root/'screen_summary.csv')}
    if path.exists() and json.loads(path.read_text())!=selection:
        raise ValueError('Cannot change frozen selection')
    if not path.exists(): _write_json(path,selection)
    return selection


def load_frozen_selection(root):
    root=Path(root); s=json.loads((root/'selection.json').read_text())
    for file,key in [('identity.json','identity_sha256'),('screen_predictions.csv','screen_predictions_sha256'),
                     ('screen_summary.csv','screen_summary_sha256')]:
        if _hash(root/file)!=s[key]: raise ValueError('Frozen development artifact hash mismatch')
    return freeze_selection(root,pd.read_csv(root/'screen_summary.csv'))


def paired_evidence(candidate,reference):
    a=candidate.sort_values('decision_time'); b=reference.sort_values('decision_time')
    if (not len(a) or len(a)!=len(b) or a.decision_time.nunique()!=len(a) or
        not np.array_equal(a.decision_time,b.decision_time) or not np.array_equal(a.block,b.block) or
        not np.allclose(a.actual,b.actual,rtol=1e-12,atol=1e-15) or
        not np.array_equal(a.actual_class,b.actual_class)):
        raise ValueError('Unpaired evaluation targets/calendar')
    for x in (a,b):
        if not np.isfinite(x[['actual','volatility','probability']]).all().all():
            raise ValueError('Non-finite evidence')
    n=len(a); rng=np.random.default_rng(SEED)
    starts=rng.integers(0,n,size=(2000,(n+12)//13))
    index=((starts[:,:,None]+np.arange(13))%n).reshape(2000,-1)[:,:n]
    result={}
    for metric,col in [('rmse','volatility'),('brier','probability')]:
        target=a.actual.to_numpy() if metric=='rmse' else a.actual_class.to_numpy()
        ea=a[col].to_numpy()-target; eb=b[col].to_numpy()-target
        score=lambda x:np.sqrt(np.mean(x*x,axis=-1)) if metric=='rmse' else np.mean(x*x,axis=-1)
        ca=float(score(ea)); rb=float(score(eb)); gain=100*(rb-ca)/rb if rb else 0.
        lo,hi=np.quantile(score(ea[index])-score(eb[index]),[.025,.975])
        blocks=int(sum(score(ea[a.block==k])<score(eb[b.block==k]) for k in a.block.unique()))
        result[metric]={'candidate':ca,'reference':rb,'improvement_percent':gain,
            'ci_low':float(lo),'ci_high':float(hi),'blocks_won':blocks,
            'historical_gate':bool(gain>=2 and hi<0 and blocks>=4),'historical_only':True}
    return result


def feature_evidence(frame,selection):
    control=frame[(frame['recipe']==selection['traditional_recipe'])&(frame['group']=='traditional')]
    evidence={}
    for (recipe,group),part in frame.groupby(['recipe','group']):
        matched=frame[(frame['recipe']==recipe)&(frame['group']=='traditional')]
        incremental=paired_evidence(part,matched)
        raw=part.assign(volatility=part.raw_volatility,probability=part.raw_probability)
        evidence[f'{recipe}/{group}']={
            'matched_traditional':incremental,
            'development_traditional':paired_evidence(part,control),
            'raw_matched_traditional':paired_evidence(raw,matched),
            'incremental_joint_historical_gate':bool(group!='traditional' and
                all(incremental[m]['historical_gate'] for m in ('rmse','brier'))),
            'nonzero_regression_blocks':int(part.groupby('block').regression_weight.first().gt(0).sum()),
            'nonzero_classification_blocks':int(part.groupby('block').classification_weight.first().gt(0).sum())}
    return evidence


def verify_frozen_cache(cache_dir,signature,expected=None):
    path=Path(cache_dir)/f'sequences-{signature}.npz'; meta=path.with_suffix('.json')
    if not path.is_file() or not meta.is_file():
        raise ValueError('Frozen feature cache missing; rebuilding is forbidden')
    record=json.loads(meta.read_text())
    hashes={'npz_sha256':_hash(path),'metadata_sha256':_hash(meta)}
    if expected is not None and hashes!=expected: raise ValueError('Frozen feature cache differs')
    if record.get('signature')!=signature or record.get('sha256')!=hashes['npz_sha256']:
        raise ValueError('Invalid frozen cache sidecar/hash')
    return hashes


def load_inputs(root):
    import sklearn
    from .input_ablation import load_frozen_panel,previous_attempt_count
    from .transformer_features import build_sequence_dataset
    old=BASE/'output/transformer-multicrypto-2026-11-05'
    manifest=json.loads((old/'manifest.json').read_text())
    for name,digest in manifest['source'].items():
        if _hash(BASE/'crypto_signal_lab'/name)!=digest: raise ValueError('Frozen previous source differs')
    previous_attempt_count(manifest,Path(manifest['ledger_path']))
    ablation=BASE/'output/input-ablation-2026-11-05/manifest.json'
    ablation_manifest=json.loads(ablation.read_text())
    if (_hash(old/'manifest.json')!=ablation_manifest['previous_manifest_sha256'] or
        _hash(Path(manifest['ledger_path']))!=ablation_manifest['old_ledger_sha256'] or
        _hash(BASE/'crypto_signal_lab/input_ablation.py')!=ablation_manifest['source_sha256']):
        raise ValueError('Inherited experiment anchors differ')
    old_new_ledger=BASE/'.superpowers/sdd/2026-11-05-input-ablation/fits.json'
    if _hash(old_new_ledger)!=ablation_manifest['new_ledger_sha256']:
        raise ValueError('Previous ablation ledger differs')
    root=Path(root); prior_path=root/'identity.json'
    prior=json.loads(prior_path.read_text()) if prior_path.exists() else None
    if prior is not None and 'feature_cache' not in prior: raise ValueError('Missing frozen cache identity')
    config=manifest['config']
    cache_hashes=verify_frozen_cache(config['feature_cache'],manifest['data_signature'],
        prior['feature_cache'] if prior is not None else None)
    panel=load_frozen_panel(config,manifest['data_signature'])
    data=build_sequence_dataset(panel,cache_dir=Path(config['feature_cache']))
    data=data.take(data.asset=='BTCUSDT')
    identity={'source_sha256':_hash(__file__),'previous_manifest_sha256':_hash(old/'manifest.json'),
        'ablation_manifest_sha256':_hash(ablation),'data_signature':manifest['data_signature'],
        'feature_cache':cache_hashes,
        'previous_source':manifest['source'],'versions':{'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
        'spec_sha256':_hash(BASE/'docs/superpowers/specs/2026-11-05-transform-increment-design.md'),
        'recipes':list(RECIPES),'groups':list(GROUPS),'lookback_days':1095,'validation_days':180,
        'seed':SEED,'fit_cap':48,'historical_only':True,'quota_soft_stop':24,'quota_hard_stop':27,
        'protected_tests':{name:_hash(BASE/'tests'/name) for name in
            ('test_app_helpers.py','test_rolling_evaluation_plots.py','test_streamlit_app.py')}}
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    (root/'.gitignore').write_text('*\n')
    path=root/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity: raise ValueError('Frozen study identity differs')
    if not path.exists(): _write_json(path,identity)
    return data


def run(stage):
    from .transformer_experiment import DEVELOPMENT,TEST_DATES
    root=OUTPUT; data=load_inputs(root); store=AttemptStore(WORK/'attempts')
    rows=[]
    if stage=='screen':
        if (root/'selection.json').exists(): return load_frozen_selection(root)
        for recipe in RECIPES:
            for block,dates in enumerate(DEVELOPMENT,1):
                baseline,pred=cached_case(data,dates,'traditional',recipe,stage,block,root,store)
                rows.append(pred)
                for group in GROUPS[1:]:
                    _,pred=cached_case(data,dates,group,recipe,stage,block,root,store,baseline)
                    rows.append(pred)
        frame=pd.concat(rows,ignore_index=True); frame.to_csv(root/'screen_predictions.csv',index=False)
        summary=summarize(frame,development=True); summary.to_csv(root/'screen_summary.csv',index=False)
        return freeze_selection(root,summary)
    if stage!='evaluate': raise ValueError('Unknown stage')
    selection=load_frozen_selection(root)
    for block in range(1,7):
        dates=TEST_DATES[(block-1)*15:block*15]
        recipe=selection['recipe']
        baseline,pred=cached_case(data,dates,'traditional',recipe,stage,block,root,store)
        rows.append(pred)
        for group in GROUPS[1:]:
            _,pred=cached_case(data,dates,group,recipe,stage,block,root,store,baseline)
            rows.append(pred)
        if selection['traditional_recipe']!=recipe:
            _,pred=cached_case(data,dates,'traditional',selection['traditional_recipe'],stage,block,root,store)
            rows.append(pred)
    frame=pd.concat(rows,ignore_index=True); frame.to_csv(root/'predictions.csv',index=False)
    summarize(frame).to_csv(root/'summary.csv',index=False)
    _write_json(root/'evidence.json',feature_evidence(frame,selection))
    return selection


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['screen','evaluate'],required=True)
    args=parser.parse_args()
    with FileLock(str(WORK)+'.run.lock'):
        print(json.dumps(run(args.stage)),flush=True)

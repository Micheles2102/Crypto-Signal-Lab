"""Real high/low and volume transforms, with an equally informed BTC control."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from . import transform_increment as engine
from .scattering import _transform_signals,_features_from_coefficients
from .fourier_wavelet_features import _fourier_activity_scale,FOURIER_ACTIVITY_SCALES

BASE=engine.BASE
WORK=BASE/'.superpowers/sdd/2026-11-05-multisignal-transform'
OUTPUT=BASE/'output/multisignal-transform-2026-11-05'


def signals_from_frame(frame,n):
    values=frame[['high','low','volume']].to_numpy(dtype=float)
    if (n<1 or len(frame)<n+255 or not np.isfinite(values).all() or
        (values<=0).any() or (frame.high<frame.low).any()):
        raise ValueError('Invalid observed OHLCV data')
    windows=lambda x:np.lib.stride_tricks.sliding_window_view(np.asarray(x),256)[:n].copy()
    ranges=windows(np.log(frame.high.to_numpy()/frame.low.to_numpy()))
    volume=windows(np.log(frame.volume.to_numpy()))
    volume-=volume.mean(axis=1,keepdims=True)
    return ranges,volume


def build_multisignal(data,frame):
    n=len(data)
    expected=pd.DatetimeIndex(frame.open_time.iloc[255:255+n])+pd.Timedelta(days=1)
    if (set(data.asset)!={'BTCUSDT'} or n!=len(frame)-262 or not data.decision_time.equals(expected)):
        raise ValueError('Frozen data/candle chronology differs')
    ranges,volume=signals_from_frame(frame,n)
    returns=data.raw_patches.reshape(n,256)
    traditional=[data.traditional]
    for k in (1,7,30,90):
        traditional.append(np.log(1e-12+np.sqrt(np.sum(returns[:,-k:]**2,axis=1)))[:,None])
    for k in (1,7,30,90):
        traditional.append(np.log(1e-12+ranges[:,-k:].mean(axis=1))[:,None])
    for k in (7,30,90):
        traditional.extend([volume[:,-k:].mean(axis=1)[:,None],volume[:,-k:].std(axis=1)[:,None]])
    fourier=[data.fourier]; scattering=[data.scattering_summary]
    for signal in (ranges,volume):
        fourier.append(np.asarray([[value for scale in FOURIER_ACTIVITY_SCALES
            for value in _fourier_activity_scale(row,scale).values()] for row in signal]))
        chunks=[]
        for start in range(0,n,128):
            chunks.append(_features_from_coefficients(_transform_signals(signal[start:start+128])))
        scattering.append(np.concatenate(chunks))
    result=replace(data,traditional=np.concatenate(traditional,axis=1),
        fourier=np.concatenate(fourier,axis=1),scattering_summary=np.concatenate(scattering,axis=1))
    if result.summary.shape!=(n,215) or not np.isfinite(result.summary).all():
        raise ValueError('Invalid extended feature matrix')
    return result


def cached_views(data,frame,root,parent_identity,expected_hashes=None):
    root=Path(root)
    path=root/'multisignal.npz'; meta=root/'multisignal.json'
    if expected_hashes is not None:
        if not path.is_file() or not meta.is_file(): raise ValueError('Pinned feature cache missing; no rebuilding')
        if {'npz':engine._hash(path),'metadata':engine._hash(meta)}!=expected_hashes:
            raise ValueError('Pinned extended cache hash mismatch')
    root.mkdir(parents=True,exist_ok=True)
    raw_signature=sha256(pd.util.hash_pandas_object(frame,index=False).values.tobytes()).hexdigest()
    identity={'parent':parent_identity,'source_sha256':engine._hash(__file__),
        'raw_frame_sha256':raw_signature,'rows':len(data),
        'decision_times_sha256':sha256(data.decision_time.asi8.tobytes()).hexdigest()}
    if path.exists() or meta.exists():
        if not path.is_file() or not meta.is_file(): raise ValueError('Incomplete feature cache; no rebuilding')
        record=json.loads(meta.read_text())
        if record['identity']!=identity: raise ValueError('Extended cache identity differs')
        if record['sha256']!=engine._hash(path): raise ValueError('Extended feature cache hash mismatch')
        with np.load(path,allow_pickle=False) as saved:
            return replace(data,traditional=saved['traditional'],fourier=saved['fourier'],
                scattering_summary=saved['scattering_summary'])
    result=build_multisignal(data,frame)
    np.savez_compressed(path,traditional=result.traditional,fourier=result.fourier,
        scattering_summary=result.scattering_summary)
    engine._write_json(meta,{'identity':identity,'sha256':engine._hash(path)})
    return result


def verify_parent_study(parent):
    parent=Path(parent)
    required=('identity.json','selection.json','screen_predictions.csv','screen_summary.csv','predictions.csv')
    if any(not (parent/name).is_file() for name in required):
        raise ValueError('Frozen parent study missing; restoration/rebuilding forbidden')
    identity=json.loads((parent/'identity.json').read_text())
    engine.load_frozen_selection(parent)
    if engine._hash(engine.__file__)!=identity['source_sha256']:
        raise ValueError('Frozen parent engine source differs')
    return identity


def verify_run_state(root,store):
    root=Path(root)
    for path in list(root.glob('case-*.joblib'))+list(root.glob('case-*.csv')):
        key=path.stem.removeprefix('case-')
        if store.read(key) is None: raise ValueError('Orphan case artifact; repeat fitting forbidden')
    expected=lambda phase,blocks:{f'{phase}-linear-{group}-{block}'
        for group in engine.GROUPS for block in range(1,blocks+1)}
    entries={p.stem:json.loads(p.read_text()) for p in store.path.glob('*.json')}
    if set(entries)-expected('screen',2)-expected('evaluate',6): raise ValueError('Unknown training reservation')
    if (root/'selection.json').exists():
        if any(entries.get(key,{}).get('status')!='complete' for key in expected('screen',2)):
            raise ValueError('Frozen development reservation missing/incomplete')
    if any((root/name).exists() for name in ('predictions.csv','summary.csv','evidence.json')):
        if any(entries.get(key,{}).get('status')!='complete' for key in expected('evaluate',6)):
            raise ValueError('Completed historical reservation missing/incomplete')


def load_data():
    from .input_ablation import load_frozen_panel
    from .transformer_features import build_sequence_dataset
    prior_path=OUTPUT/'identity.json'
    prior=json.loads(prior_path.read_text()) if prior_path.exists() else None
    if prior is not None and prior['source_sha256']!=engine._hash(__file__):
        raise ValueError('Frozen multisignal source differs')
    parent=engine.OUTPUT; parent_identity=verify_parent_study(parent)
    manifest=json.loads((BASE/'output/transformer-multicrypto-2026-11-05/manifest.json').read_text())
    if (engine._hash(BASE/'output/transformer-multicrypto-2026-11-05/manifest.json')!=parent_identity['previous_manifest_sha256'] or
        engine._hash(BASE/'output/input-ablation-2026-11-05/manifest.json')!=parent_identity['ablation_manifest_sha256']):
        raise ValueError('Inherited parent anchors differ')
    for name,digest in manifest['source'].items():
        if engine._hash(BASE/'crypto_signal_lab'/name)!=digest: raise ValueError('Inherited source differs')
    ablation=json.loads((BASE/'output/input-ablation-2026-11-05/manifest.json').read_text())
    if (engine._hash(BASE/'crypto_signal_lab/input_ablation.py')!=ablation['source_sha256'] or
        engine._hash(Path(manifest['ledger_path']))!=ablation['old_ledger_sha256'] or
        engine._hash(BASE/'.superpowers/sdd/2026-11-05-input-ablation/fits.json')!=ablation['new_ledger_sha256']):
        raise ValueError('Inherited experiment ledger/loader differs')
    engine.verify_frozen_cache(manifest['config']['feature_cache'],manifest['data_signature'],parent_identity['feature_cache'])
    panel=load_frozen_panel(manifest['config'],manifest['data_signature'])
    data=build_sequence_dataset(panel,cache_dir=Path(manifest['config']['feature_cache']))
    data=data.take(data.asset=='BTCUSDT')
    attempts=sorted((engine.WORK/'attempts').glob('*.json'))
    if len(attempts)!=40 or any(json.loads(p.read_text())['status']!='complete' for p in attempts):
        raise ValueError('Parent study must remain complete with40bundles')
    identity={'source_sha256':engine._hash(__file__),'engine_sha256':engine._hash(engine.__file__),
        'parent_identity_sha256':engine._hash(parent/'identity.json'),
        'parent_selection_sha256':engine._hash(parent/'selection.json'),
        'parent_predictions_sha256':engine._hash(parent/'predictions.csv'),
        'parent_attempts_sha256':sha256(b''.join(p.read_bytes() for p in attempts)).hexdigest(),
        'plan_sha256':engine._hash(BASE/'docs/superpowers/plans/2026-11-05-multisignal-transform.md'),
        'groups':list(engine.GROUPS),'feature_dimensions':[29,113,131,215],
        'recipe':'linear','fit_cap':32,'historical_only':True,'historical_data_previously_examined':True,
        'quota_soft_stop':24,'quota_hard_stop':27}
    expected={'npz':prior['feature_cache_sha256'],'metadata':prior['feature_metadata_sha256']} if prior else None
    data=cached_views(data,panel['BTCUSDT'],WORK/'features',identity,expected_hashes=expected)
    identity['feature_cache_sha256']=engine._hash(WORK/'features/multisignal.npz')
    identity['feature_metadata_sha256']=engine._hash(WORK/'features/multisignal.json')
    OUTPUT.mkdir(parents=True,exist_ok=True); (OUTPUT/'.gitignore').write_text('*\n')
    path=OUTPUT/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity: raise ValueError('Frozen multisignal study differs')
    if not path.exists(): engine._write_json(path,identity)
    return data


def run(stage):
    from .transformer_experiment import DEVELOPMENT,TEST_DATES
    root=OUTPUT; store=engine.AttemptStore(WORK/'attempts',limit=32)
    verify_run_state(root,store)
    data=load_data()
    if stage=='screen' and (root/'selection.json').exists(): return engine.load_frozen_selection(root)
    if stage not in ('screen','evaluate'): raise ValueError('Unknown stage')
    selection=engine.load_frozen_selection(root) if stage=='evaluate' else None
    periods=DEVELOPMENT if stage=='screen' else [TEST_DATES[i*15:(i+1)*15] for i in range(6)]
    rows=[]
    for block,dates in enumerate(periods,1):
        baseline,pred=engine.cached_case(data,dates,'traditional','linear',stage,block,root,store)
        rows.append(pred)
        for group in engine.GROUPS[1:]:
            _,pred=engine.cached_case(data,dates,group,'linear',stage,block,root,store,baseline)
            rows.append(pred)
    frame=pd.concat(rows,ignore_index=True)
    stem='screen_' if stage=='screen' else ''
    frame.to_csv(root/f'{stem}predictions.csv',index=False)
    summary=engine.summarize(frame,development=stage=='screen')
    summary.to_csv(root/f'{stem}summary.csv',index=False)
    if stage=='screen': return engine.freeze_selection(root,summary)
    engine._write_json(root/'evidence.json',engine.feature_evidence(frame,selection))
    return selection


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['screen','evaluate'],required=True)
    args=parser.parse_args()
    with FileLock(str(WORK)+'.run.lock'):
        print(json.dumps(run(args.stage)),flush=True)

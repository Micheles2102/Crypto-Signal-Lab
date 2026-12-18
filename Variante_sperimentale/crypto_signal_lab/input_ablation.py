"""Controlled BTC input comparison; previous experiment remains immutable."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from filelock import FileLock

from .multicrypto_data import load_panel
from .transformer_features import build_sequence_dataset,dataset_signature
from .transformer_models import FitLedger,NumericNetwork,SequencePredictor,_tensor
from .scattering import _transform_signals
from .fourier_wavelet_features import FOURIER_ACTIVITY_SCALES,_fourier_activity_scale
from .transformer_experiment import (SEEDS,DEVELOPMENT,causal_split,_fit_cached,_verified_checkpoint,
    _test_data,_attach,_rank,prepare_identity,load_selection,metrics)

BASE=Path(__file__).resolve().parent.parent
PREVIOUS=BASE/"output/transformer-multicrypto-2026-11-05"
WORK=BASE/".superpowers/sdd/2026-11-05-input-ablation"
OUTPUT=BASE/"output/input-ablation-2026-11-05"
CASES=("prices_scaled","prices_unscaled","simple_returns","fusion_complete")


def build_views(base,frame):
    if set(base.asset)!={"BTCUSDT"}: raise ValueError("This controlled experiment is BTC-only")
    n=len(base); close=frame.close.to_numpy(dtype=float)
    if n!=len(frame)-262: raise ValueError("Dataset and source prices differ")
    expected=pd.DatetimeIndex(frame.open_time.iloc[255:255+n])+pd.Timedelta(days=1)
    if not base.decision_time.equals(expected): raise ValueError("Source price timestamps differ")
    prices=np.lib.stride_tricks.sliding_window_view(close,256)[:n].copy()
    simple=np.empty((n,256)); simple[:,0]=close[:n]/frame.open.to_numpy(dtype=float)[:n]-1
    simple[:,1:]=np.lib.stride_tricks.sliding_window_view(close[1:]/close[:-1]-1,255)[:n]
    price_wst=[]
    for start in range(0,n,128):
        price_wst.append(np.stack(_transform_signals(prices[start:start+128]),axis=-1))
    price_wst=np.concatenate(price_wst)
    price_fourier=[]
    for row in prices:
        price_fourier.append([v for scale in FOURIER_ACTIVITY_SCALES for v in _fourier_activity_scale(row,scale).values()])
    price_fourier=np.asarray(price_fourier)
    broadcast=lambda x:np.broadcast_to(x[:,None,:],(n,16,x.shape[1]))
    patches=prices.reshape(n,16,16)
    fusion=np.concatenate([patches,base.wst,price_wst,broadcast(base.traditional),
                           broadcast(base.fourier),broadcast(price_fourier)],axis=2)
    assert fusion.shape==(n,16,147)
    return {"prices_scaled":replace(base,raw_patches=patches),
            "prices_unscaled":replace(base,raw_patches=patches),
            "simple_returns":replace(base,raw_patches=simple.reshape(n,16,16)),
            "fusion_complete":replace(base,raw_patches=patches,wst=fusion)}


def checked_smearing(actual,fitted):
    with np.errstate(over="raise",invalid="raise"):
        value=float(np.mean(np.exp(actual-fitted)))
    if not np.isfinite(value) or value<=0: raise FloatingPointError("Unstable inverse log-target")
    return value


def assert_paired(prediction,reference):
    a=prediction.copy(); b=reference.copy()
    for frame in (a,b):
        frame["decision_time"]=pd.to_datetime(frame.decision_time,utc=True)
        frame["target_end"]=pd.to_datetime(frame.target_end,utc=True)
    a=a.sort_values("decision_time"); b=b.sort_values("decision_time")
    if (len(a)!=len(b) or not np.array_equal(a.decision_time,b.decision_time) or
        not np.array_equal(a.target_end,b.target_end)):
        raise ValueError("Unpaired evaluation calendar")
    if (not np.allclose(a.actual,b.actual,rtol=1e-12,atol=1e-15) or
        not np.array_equal(a.actual_class,b.actual_class)):
        raise ValueError("Unpaired targets or class labels")


def previous_attempt_count(manifest,path):
    verification=manifest["verification"]
    if sha256(path.read_bytes()).hexdigest()!=verification["canonical_ledger_sha256"]:
        raise ValueError("Previous ledger hash differs")
    old=json.loads(path.read_text()); count=len(old["fits"])
    if (old["limit"]!=36 or count!=manifest["fit_count"] or count!=verification["experimental_fits"]
        or not all(x["status"]=="complete" for x in old["fits"])):
        raise ValueError("Previous ledger count/completion differs")
    return count


def load_frozen_panel(config,expected_signature):
    request={"symbols":config["symbols"],"end_date":config["end_date"],"interval":"1d"}
    key=sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()[:16]
    if not (Path(config["data_dir"])/f"panel-{key}.json").is_file():
        raise ValueError("Frozen panel cache missing; downloading is forbidden in this ablation")
    panel=load_panel(tuple(config["symbols"]),config["end_date"],Path(config["data_dir"]))
    if dataset_signature(panel)!=expected_signature: raise ValueError("Frozen data signature differs")
    return panel


def validate_scores(prediction):
    values=prediction[["actual","volatility","probability"]].to_numpy()
    if (not np.isfinite(values).all() or (prediction.volatility<=0).any() or
        not prediction.probability.between(0,1).all()):
        raise FloatingPointError("Non-finite or invalid predictions")
    with np.errstate(over="raise",invalid="raise"):
        score=metrics(prediction)
    if not np.isfinite([score["rmse"],score["brier"]]).all():
        raise FloatingPointError("Non-finite primary metrics")
    return score


def recover_interrupted(ledger,fit_id,checkpoint,case,fold,context):
    existing=[x for x in ledger.entries if x.get("logical_id",x["id"])==fit_id]
    if not existing: return None
    if len(existing)!=1 or existing[0]["spec"].get("context")!=context:
        raise ValueError("Ablation requires one registered attempt per case/fold")
    entry=existing[0]
    if entry["status"] in ("complete","trained") and (checkpoint/"metadata.json").exists():
        return None
    status=entry["status"]
    if status in ("reserved","trained","complete"):
        status="interrupted"; ledger.update(entry["id"],status,{"error":"No complete checkpoint; automatic refit forbidden"})
    return {"case":case,"fold":fold,"context":context,"status":status,
            "error":entry.get("statistics",{}).get("error","Interrupted or failed attempt; no refit")}


def run_case(data,dates,case,fold,root,ledger,references,context):
    fit_id=f"ablation-{case}-{fold}"; receipt_path=root/f"{fit_id}.json"; csv_path=root/f"{fit_id}.csv"
    checkpoint=root/"checkpoints"/fit_id
    spec={"variant":"wst" if case=="fusion_complete" else "raw","seed":SEEDS[0],"layers":1,"pooled":False}
    with FileLock(str(receipt_path)+".lock"):
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
            if receipt["context"]!=context or receipt["case"]!=case or receipt["fold"]!=fold+1:
                raise ValueError("Receipt identity mismatch")
            existing=[x for x in ledger.entries if x.get("logical_id",x["id"])==fit_id]
            if len(existing)!=1 or existing[0]["spec"].get("context")!=context:
                raise ValueError("Receipt has no unique registered attempt/context")
            if receipt["status"]=="ok":
                if existing[0]["status"]!="complete": raise ValueError("Successful receipt without completed attempt")
                _verified_checkpoint(checkpoint,spec,fit_id,root,ledger)
                if sha256(csv_path.read_bytes()).hexdigest()!=receipt["prediction_sha256"]:
                    raise ValueError("Prediction hash mismatch")
                prediction=pd.read_csv(csv_path); validate_scores(prediction)
                return receipt,prediction
            if existing[0]["status"]!=receipt["status"]: raise ValueError("Failure receipt/ledger mismatch")
            return receipt,None
        recovered=recover_interrupted(ledger,fit_id,checkpoint,case,fold+1,context)
        if recovered is not None:
            receipt_path.write_text(json.dumps(recovered,indent=2),encoding="utf-8")
            return recovered,None
        try:
            if case=="prices_unscaled":
                predictor=_verified_checkpoint(checkpoint,spec,fit_id,root,ledger)
                if predictor is None:
                    train,val=causal_split(data,dates[0],pooled=False)
                    predictor=fit_unscaled_price(train,val,ledger=ledger,fit_id=fit_id,context=context)
                    predictor.save(checkpoint)
            else: predictor=_fit_cached(data,dates[0],spec,fit_id,root,ledger)
            test=_test_data(data,dates)
            with np.errstate(over="raise",invalid="raise"):
                prediction=_attach(predictor,test,dates,fold+1,case,SEEDS[0])
                assert_paired(prediction,references[(references.model=="log_returns_reference") & (references.block==fold+1)])
                validate_scores(prediction)
            prediction.to_csv(csv_path,index=False)
            receipt={"case":case,"fold":fold+1,"context":context,"status":"ok",
                     "prediction_sha256":sha256(csv_path.read_bytes()).hexdigest(),
                     "epochs":len(predictor.history),"parameters":predictor.statistics["parameter_count"]}
        except FloatingPointError as exc:
            prediction=None
            receipt={"case":case,"fold":fold+1,"context":context,"status":"numerical_failure","error":str(exc)}
            match=[x for x in ledger.entries if x.get("logical_id",x["id"])==fit_id]
            if match: ledger.update(match[-1]["id"],"numerical_failure",{"error":str(exc)})
        receipt_path.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
        return receipt,prediction


def fit_unscaled_price(train,validation,*,ledger,fit_id,context,max_epochs=50,scale_input=False):
    """Same training recipe as the reference; only external input scaling differs."""
    if not 1<=max_epochs<=50 or train.target_end.max()>validation.decision_time.min():
        raise ValueError("Invalid causal training configuration")
    seed=SEEDS[0]
    thresholds={a:float(np.median(train.target_volatility[train.asset==a])) for a in np.unique(train.asset)}
    if any(len(np.unique(train.target_volatility[train.asset==a]>thresholds[a]))<2 for a in thresholds):
        raise ValueError("Single-class training asset")
    recipe={"variant":"raw","seed":seed,"layers":1,"input_variant":"hybrid","context":context,
            "scale_input":scale_input,"train_rows":len(train),"assets":sorted(thresholds),
            "train_max_label_time":train.target_end.max().isoformat(),
            "validation_start":validation.decision_time.min().isoformat()}
    attempt=ledger.reserve(fit_id,recipe)
    try:
        torch.set_num_threads(1); torch.manual_seed(seed); random.seed(seed)
        torch.use_deterministic_algorithms(True)
        s={"thresholds":thresholds,"train_rows":len(train),"seed":seed,"fit_id":fit_id,"attempt_id":attempt,
           "recipe":recipe,"ledger_path":str(ledger.path.resolve()),"ledger_limit":ledger.limit,
           "y_mean":float(train.target_log_volatility.mean()),
           "y_scale":float(max(train.target_log_volatility.std(),1e-8)),"smearing":1.}
        for name,values,axes in [("wst",train.wst,(0,1)),("raw",train.raw_patches,(0,1)),
                                 ("fourier",train.fourier,0),("summary",train.summary,0)]:
            s[name+"_mean"]=values.mean(axis=axes).tolist()
            s[name+"_scale"]=np.maximum(values.std(axis=axes),1e-8).tolist()
        if not scale_input:
            s["raw_mean"]=np.zeros(16).tolist(); s["raw_scale"]=np.ones(16).tolist()
        predictor=SequencePredictor(NumericNetwork("raw",train.wst.shape[-1],1),s)
        model=predictor.model; optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        xt=predictor._inputs(train); xv=predictor._inputs(validation)
        def target(data):
            return (_tensor((data.target_log_volatility-s["y_mean"])/s["y_scale"]),
                    _tensor([float(v>thresholds[a]) for a,v in zip(data.asset,data.target_volatility)]))
        yt,ct=target(train); yv,cv=target(validation)
        def loss(out,y,c): return nn.functional.mse_loss(out[:,0],y)+nn.functional.binary_cross_entropy_with_logits(out[:,1],c)
        counts={a:int((train.asset==a).sum()) for a in thresholds}
        weights=np.array([1/counts[a] for a in train.asset]); weights/=weights.sum()
        rng=np.random.default_rng(seed); best=float("inf"); stale=0; best_state=None
        for epoch in range(max_epochs):
            model.train(); order=rng.choice(len(train),len(train),replace=True,p=weights); total=0.
            for start in range(0,len(order),64):
                index=order[start:start+64]; optimizer.zero_grad()
                value=loss(model(*(x[index] for x in xt)),yt[index],ct[index])
                if not torch.isfinite(value): raise FloatingPointError("Non-finite training loss")
                value.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
                total+=float(value.detach())*len(index)
            model.eval()
            with torch.no_grad(): value=float(loss(model(*xv),yv,cv))
            predictor.history.append({"epoch":epoch+1,"train_loss":total/len(train),"validation_loss":value})
            if value<best-1e-7: best=value; best_state=deepcopy(model.state_dict()); stale=0
            else:
                stale+=1
                if stale>=8: break
        if best_state is None: raise FloatingPointError("No finite validation checkpoint")
        model.load_state_dict(best_state)
        fitted=predictor._outputs(train)[:,0]*s["y_scale"]+s["y_mean"]
        s["smearing"]=checked_smearing(train.target_log_volatility,fitted)
        s.update(best_validation_loss=best,epochs=len(predictor.history),
                 parameter_count=sum(p.numel() for p in model.parameters()),torch_version=str(torch.__version__))
        with np.errstate(over="raise",invalid="raise"): predictor.predict(validation)
        ledger.update(attempt,"trained",{k:s[k] for k in ["epochs","parameter_count","best_validation_loss"]})
        return predictor
    except Exception as exc:
        ledger.update(attempt,"failed",{"error":type(exc).__name__+": "+str(exc)})
        raise


def run():
    WORK.mkdir(parents=True,exist_ok=True); OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/".gitignore").write_text("*\n")
    old=json.loads((PREVIOUS/"manifest.json").read_text()); load_selection(PREVIOUS)
    if str(torch.__version__)!=old["versions"]["torch"]:
        raise ValueError("Reference PyTorch version differs")
    for name,expected in old["source"].items():
        if sha256((BASE/"crypto_signal_lab"/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Previous reference code changed; cannot claim a controlled comparison")
    old_ledger=BASE/".superpowers/sdd/2026-11-05-transformer-multicrypto-volatility/fits.json"
    previous_count=previous_attempt_count(old,old_ledger)
    old_hash=sha256(old_ledger.read_bytes()).hexdigest()
    config=old["config"]
    identity={"new_request":"input-representation-ablation","old_ledger_sha256":old_hash,"previous_attempts":previous_count,
              "previous_manifest_sha256":sha256((PREVIOUS/"manifest.json").read_bytes()).hexdigest(),
              "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"max_new_attempts":8,
              "torch_version":str(torch.__version__),
              "case_order":list(CASES),"old_reference":str(PREVIOUS/"screen_predictions.csv")}
    ledger=FitLedger(WORK/"fits.json",limit=8); prepare_identity(OUTPUT,identity,ledger)
    panel=load_frozen_panel(config,old["data_signature"])
    base=build_sequence_dataset(panel,cache_dir=Path(config["feature_cache"])); base=base.take(base.asset=="BTCUSDT")
    views=build_views(base,panel["BTCUSDT"])
    previous=pd.read_csv(PREVIOUS/"screen_predictions.csv")
    references=previous[previous.model.isin(["raw","fourier","linear-traditional-btc","linear-77-btc"])].copy()
    references["model"]=references.model.replace({"raw":"log_returns_reference","fourier":"fourier_reference"})
    for fold,dates in enumerate(DEVELOPMENT):
        train,_=causal_split(base,dates[0],pooled=False); truth=_test_data(base,dates)
        target=pd.DataFrame({"decision_time":truth.decision_time,"target_end":truth.target_end,
            "actual":truth.target_volatility,"actual_class":(truth.target_volatility>np.median(train.target_volatility)).astype(int)})
        for name,g in references[references.block==fold+1].groupby("model"):
            assert_paired(target,g)
    rows=[references]; outcomes=[]
    context=sha256((OUTPUT/"identity.json").read_bytes()).hexdigest()
    for case in CASES:
        data=views[case]
        for fold,dates in enumerate(DEVELOPMENT):
            receipt,prediction=run_case(data,dates,case,fold,OUTPUT,ledger,references,context)
            outcomes.append(receipt)
            if prediction is not None: rows.append(prediction)
            print(json.dumps({"case":case,"fold":fold+1,"status":receipt["status"],"new_attempts":len(ledger.entries)}),flush=True)
    detail=pd.concat(rows,ignore_index=True); detail.to_csv(OUTPUT/"predictions.csv",index=False)
    ranking=_rank(detail)
    for case in CASES:
        if sum(x["status"]=="ok" for x in outcomes if x["case"]==case)!=2:
            ranking=ranking[ranking.model!=case]
            status=";".join(sorted({x["status"] for x in outcomes if x["case"]==case and x["status"]!="ok"}))
            ranking=pd.concat([ranking,pd.DataFrame([{"model":case,"rmse":None,"brier":None,"diagnostic_status":status}])])
    ranking.to_csv(OUTPUT/"summary.csv",index=False)
    assert sha256(old_ledger.read_bytes()).hexdigest()==old_hash
    report(OUTPUT,ranking,outcomes,ledger)
    manifest={**identity,"new_attempts":len(ledger.entries),"new_ledger_sha256":sha256(ledger.path.read_bytes()).hexdigest(),
              "cumulative_attempts":previous_count+len(ledger.entries),"outcomes":outcomes,
              "development_only":True,"traditional_feature_count":15,"fusion_channels":147,
              "artifacts":{str(p.relative_to(OUTPUT)):sha256(p.read_bytes()).hexdigest() for p in OUTPUT.rglob('*')
                  if p.is_file() and p.name!='manifest.json' and not p.name.endswith('.lock')}}
    (OUTPUT/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(ranking[["model","rmse","brier"]].to_string(index=False),flush=True)


def report(root,ranking,outcomes,ledger):
    lines=["# Controllo degli ingressi: prezzi, rendimenti e fusione", "",
        "Protocollo: massimo otto nuovi addestramenti. I modelli di riferimento sono quelli dello studio precedente.",
        "Target e architettura raw invariati. Due periodi di sviluppo 2023/2024, 52 settimane; un seed. Risultati esplorativi, senza un test indipendente.",
        "", "| Ingresso | RMSE medio fold ↓ | Brier ↓ |", "|---|---:|---:|"]
    for row in ranking.itertuples():
        rmse=f"{row.rmse:.6f}" if pd.notna(row.rmse) else "non definito"
        brier=f"{row.brier:.6f}" if pd.notna(row.brier) else "non definito"
        lines.append(f"| {row.model} | {rmse} | {brier} |")
    lines += ["",f"Nuovi tentativi: {len(ledger.entries)}/8. Riferimenti riusati, non riaddestrati.",
        "", "## Cosa cambia", "",
        "- prices_scaled: 256 chiusure originali in USDT, nessun log sull'ingresso; scaling appreso sul training.",
        "- prices_unscaled: stessi prezzi, senza scaling esterno. LayerNorm interna invariata. Eventuali overflow sono fallimenti, non score sostituiti.",
        "- simple_returns: rapporti diretti prezzo/prezzo_precedente meno 1; scaling del training.",
        "- log_returns_reference: 256 log-rendimenti; risultato raw riusato dall'esperimento precedente.",
        "- fusion_complete: 16 token da 147 canali; prezzi, WST dei rendimenti, WST dei prezzi, 15 indicatori tradizionali, Fourier dei rendimenti e Fourier dei prezzi.",
        "", "La fusione contiene più informazioni e più parametri: un suo eventuale beneficio non dimostra che il solo logaritmo fosse il problema.",
        "Il target resta basato sui log-rendimenti futuri. Cambiare anche il target misurerebbe un compito diverso.",
        "Le 28 feature Fourier precedenti sono quote di potenza normalizzate: non conservano l'energia assoluta complessiva del segnale. La fusione aggiunge anche livello e ampiezza tramite altri canali.",
        "", "Per la descrizione esatta dei 15 indicatori, dei coefficienti e dei target: docs/experiments/2026-11-05-model-inputs.md."]
    for outcome in outcomes:
        if outcome["status"]!="ok": lines.append(f"\nFallimento {outcome['case']}, fold {outcome['fold']}: {outcome.get('error','instabilità')}.")
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__": run()

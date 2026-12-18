"""Bounded, causal screening and exploratory weekly evaluation. No app effects."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score,recall_score,f1_score,average_precision_score

from .multicrypto_data import load_panel,utc
from .transformer_features import SequenceDataset,build_sequence_dataset,dataset_signature
from .transformer_models import FitLedger,SequencePredictor,fit_sequence_model
from .fourier_wavelet_volatility_stats import _circular_block_bootstrap_indices

SEEDS=(20261105,20261106,20261107)
LINEAR_REFERENCES={f"linear-{features}-{cohort}" for features in ("77","traditional") for cohort in ("btc","pooled")}
CANONICAL_LEDGER=Path(__file__).resolve().parent.parent/".superpowers/sdd/2026-11-05-transformer-multicrypto-volatility/fits.json"
TEST_DATES=pd.date_range("2025-02-04",periods=90,freq="7D",tz="UTC")
DEVELOPMENT=(pd.date_range("2023-01-03",periods=26,freq="7D",tz="UTC"),
             pd.date_range("2024-01-02",periods=26,freq="7D",tz="UTC"))


def causal_split(data: SequenceDataset,cutoff,*,pooled: bool):
    eligible=(data.target_end<=utc(cutoff))
    btc_times=data.decision_time[eligible & (data.asset=="BTCUSDT")].sort_values()
    if len(btc_times)<30: raise ValueError("Insufficient mature BTC history")
    boundary=btc_times[int(.8*len(btc_times))]
    train=eligible & (data.target_end<=boundary)
    if not pooled: train &= data.asset=="BTCUSDT"
    if pooled and set(data.asset[train])!=set(data.asset):
        raise ValueError("Pooled asset has insufficient mature training history")
    validation=eligible & (data.decision_time>=boundary) & (data.asset=="BTCUSDT")
    return data.take(train),data.take(validation)


class ReferencePredictor:
    def __init__(self,scaler,ridge,logistic,thresholds,smear,summary):
        self.scaler=scaler; self.ridge=ridge; self.logistic=logistic
        self.thresholds=thresholds; self.smear=smear; self.summary=summary

    def predict(self,data):
        x=self.scaler.transform(data.summary if self.summary else data.traditional)
        return pd.DataFrame({"asset":data.asset,"decision_time":data.decision_time,
            "target_end":data.target_end,"volatility":np.exp(self.ridge.predict(x))*self.smear,
            "probability":self.logistic.predict_proba(x)[:,1],
            "threshold":[self.thresholds[a] for a in data.asset]})


def fit_reference(train,validation,*,summary: bool):
    if train.target_end.max()>validation.decision_time.min(): raise ValueError("Reference causal overlap")
    thresholds={a:float(np.median(train.target_volatility[train.asset==a])) for a in np.unique(train.asset)}
    scaler=StandardScaler().fit(train.summary if summary else train.traditional)
    x=scaler.transform(train.summary if summary else train.traditional)
    v=scaler.transform(validation.summary if summary else validation.traditional)
    y=np.array([int(t>thresholds[a]) for t,a in zip(train.target_volatility,train.asset)])
    vy=np.array([int(t>thresholds[a]) for t,a in zip(validation.target_volatility,validation.asset)])
    if len(np.unique(y))<2: raise ValueError("Single-class reference training")
    if any(len(np.unique(y[train.asset==a]))<2 for a in thresholds):
        raise ValueError("Single-class reference training asset")
    sample_weight=np.array([1/np.sum(train.asset==a) for a in train.asset]); sample_weight*=len(train)/sample_weight.sum()
    regressors=[]
    for alpha in (.1,1.,10.,100.):
        model=Ridge(alpha=alpha).fit(x,train.target_log_volatility,sample_weight=sample_weight)
        smear=float(np.mean(np.exp(train.target_log_volatility-model.predict(x))))
        score=float(np.mean((np.exp(model.predict(v))*smear-validation.target_volatility)**2))
        regressors.append((score,model,smear))
    _,ridge,smear=min(regressors,key=lambda a:a[0])
    classifiers=[]
    for c in (.01,.1,1.,10.):
        model=LogisticRegression(C=c,max_iter=1000,random_state=SEEDS[0]).fit(x,y,sample_weight=sample_weight)
        classifiers.append((float(np.mean((model.predict_proba(v)[:,1]-vy)**2)),model))
    _,logistic=min(classifiers,key=lambda a:a[0])
    return ReferencePredictor(scaler,ridge,logistic,thresholds,smear,summary)


def metrics(frame):
    error=frame.volatility.to_numpy()-frame.actual.to_numpy()
    y=frame.actual_class.to_numpy(); p=frame.probability.to_numpy(); labels=p>=.5
    tp=int(np.sum(labels & (y==1))); fp=int(np.sum(labels & (y==0))); fn=int(np.sum(~labels & (y==1)))
    missing=[name for name,denom in [("precision",tp+fp),("recall",tp+fn),("f1",2*tp+fp+fn)] if denom==0]
    return {"rmse":float(np.sqrt(np.mean(error**2))),"mae":float(np.mean(np.abs(error))),
            "brier":float(np.mean((p-y)**2)),"precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "pr_auc":float(average_precision_score(y,p)) if np.any(y) else None,
            "positive_weeks":int(y.sum()),"weeks":len(frame),"diagnostic_status":"undefined:"+",".join(missing) if missing else "ok"}


def compare_predictions(candidate,reference,metric):
    a=candidate.sort_values("week"); b=reference.sort_values("week")
    if (len(a)!=90 or len(b)!=90 or a.week.nunique()!=90 or
        not np.array_equal(a.week,b.week) or not np.array_equal(a.block,b.block)):
        raise ValueError("Paired support requires the same90 unique calendar weeks")
    if not np.array_equal(a.actual,b.actual) or not np.array_equal(a.actual_class,b.actual_class):
        raise ValueError("Paired targets differ")
    if metric=="rmse": ea=a.volatility.to_numpy()-a.actual.to_numpy(); eb=b.volatility.to_numpy()-b.actual.to_numpy()
    elif metric=="brier": ea=a.probability.to_numpy()-a.actual_class.to_numpy(); eb=b.probability.to_numpy()-b.actual_class.to_numpy()
    else: raise ValueError("Unknown primary metric")
    value=lambda x:np.sqrt(np.mean(x**2,axis=-1)) if metric=="rmse" else np.mean(x**2,axis=-1)
    ca=float(value(ea)); rb=float(value(eb)); improvement=100*(rb-ca)/rb if rb>0 else None
    index=_circular_block_bootstrap_indices(90,rng=np.random.default_rng(SEEDS[0]))
    lo,hi=np.quantile(value(ea[index])-value(eb[index]),[.025,.975])
    blocks=sum(float(value(ea[a.block.to_numpy()==k]))<float(value(eb[b.block.to_numpy()==k])) for k in np.unique(a.block))
    return {"metric":metric,"candidate":ca,"reference":rb,"improvement_percent":improvement,
            "ci_low":float(lo),"ci_high":float(hi),"blocks_won":int(blocks),"historical_only":True,
            "historical_gate_passed":bool(improvement is not None and improvement>=2 and hi<0 and blocks>=2)}


def _attach(predictor,data,dates,block,model,seed=0):
    result=predictor.predict(data)
    result["actual"]=data.target_volatility
    result["actual_class"]=(data.target_volatility>result.threshold.to_numpy()).astype(int)
    positions={t:i+1 for i,t in enumerate(dates)}
    result["week"]=[positions[t] for t in data.decision_time]
    result["block"]=block; result["model"]=model; result["seed"]=seed
    return result


def _test_data(data,dates,pooled=False):
    chosen=data.decision_time.isin(dates)
    if not pooled: chosen &= data.asset=="BTCUSDT"
    result=data.take(chosen)
    if (result.asset=="BTCUSDT").sum()!=len(dates): raise ValueError("Missing planned BTC weeks")
    return result


def _verified_checkpoint(path,spec,fit_id,root,ledger):
    if not (path/"metadata.json").exists(): return None
    predictor=SequencePredictor.load(path); s=predictor.statistics; recipe=s.get("recipe",{})
    expected={"variant":spec["variant"],"seed":spec["seed"],"layers":spec.get("layers",1),
              "input_variant":spec.get("input_variant","hybrid"),
              "context":sha256((root/"identity.json").read_bytes()).hexdigest()}
    existing=[x for x in ledger.entries if x["id"]==s.get("attempt_id") and
              x.get("logical_id",x["id"])==fit_id and x["spec"]==recipe and x["status"] in ("complete","trained")]
    if s.get("fit_id")!=fit_id or any(recipe.get(k)!=v for k,v in expected.items()) or not existing:
        raise ValueError("Checkpoint recipe/registered ledger mismatch")
    if existing[0]["status"]=="trained":
        ledger.complete(s["attempt_id"],{k:s[k] for k in ["epochs","parameter_count","best_validation_loss"]})
    return predictor


def _fit_cached(data,cutoff,spec,fit_id,root,ledger):
    path=root/"checkpoints"/fit_id
    path.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(path)+".lock"):
        context=sha256((root/"identity.json").read_bytes()).hexdigest()
        existing=[x for x in ledger.entries if x.get("logical_id",x["id"])==fit_id]
        predictor=_verified_checkpoint(path,spec,fit_id,root,ledger)
        if predictor is not None: return predictor
        if any(x["status"]=="complete" for x in existing): raise ValueError("Completed checkpoint missing")
        train,val=causal_split(data,cutoff,pooled=spec["pooled"])
        predictor=fit_sequence_model(train,val,variant=spec["variant"],seed=spec["seed"],
            layers=spec.get("layers",1),input_variant=spec.get("input_variant","hybrid"),
            ledger=ledger,fit_id=fit_id,retry=bool(existing),context=context)
        predictor.save(path)
        print(json.dumps({"fit":fit_id,"count":len(ledger.entries),"epochs":len(predictor.history)}),flush=True)
        return predictor


def _screen_candidate(data,spec,name,root,ledger):
    rows=[]
    for fold,dates in enumerate(DEVELOPMENT):
        predictor=_fit_cached(data,dates[0],spec,f"screen-{name}-{fold}",root,ledger)
        test=_test_data(data,dates)
        rows.append(_attach(predictor,test,dates,fold+1,name,spec["seed"]))
    return pd.concat(rows,ignore_index=True)


def _screen_references(data):
    rows=[]
    for pooled in (False,True):
        for summary in (False,True):
            name=f"linear-{'77' if summary else 'traditional'}-{'pooled' if pooled else 'btc'}"
            for fold,dates in enumerate(DEVELOPMENT):
                train,val=causal_split(data,dates[0],pooled=pooled)
                rows.append(_attach(fit_reference(train,val,summary=summary),_test_data(data,dates),dates,fold+1,name))
    return pd.concat(rows,ignore_index=True)


def _rank(frame):
    rows=[]
    for name,group in frame.groupby("model"):
        result={"model":name,**metrics(group)}
        per_fold=[metrics(fold) for _,fold in group.groupby("block")]
        for metric in ("rmse","mae","brier"): result[metric]=float(np.mean([f[metric] for f in per_fold]))
        result["folds"]=len(per_fold); rows.append(result)
    return pd.DataFrame(rows).sort_values(["rmse","model"])


def pooling_allowed(ranking):
    btc=ranking[ranking.model=="hybrid"].iloc[0]
    pooled=ranking[ranking.model=="hybrid_pooled"].iloc[0]
    return bool(pooled.rmse<=btc.rmse and pooled.brier<=btc.brier)


def screen(data,root,ledger):
    rows=[_screen_references(data)]; specs={}
    for variant in ("raw","wst","fourier","hybrid","mlp_summary","mlp_flat"):
        spec={"variant":variant,"pooled":False,"seed":SEEDS[0],"layers":1}
        specs[variant]=spec; rows.append(_screen_candidate(data,spec,variant,root,ledger))
    pooled={"variant":"hybrid","pooled":True,"seed":SEEDS[0],"layers":1}
    specs["hybrid_pooled"]=pooled; rows.append(_screen_candidate(data,pooled,"hybrid_pooled",root,ledger))
    frame=pd.concat(rows,ignore_index=True); ranking=_rank(frame)
    refs=ranking[ranking.model.str.startswith("linear")|ranking.model.str.startswith("mlp")]
    def competitive(row):
        return bool(np.isfinite(row.rmse) and np.isfinite(row.brier) and
                    row.rmse<=1.02*refs.rmse.min() and row.brier<=1.05*refs.brier.min())
    candidates=ranking[~ranking.model.str.startswith(("linear","mlp"))]
    pooled_ok=pooling_allowed(ranking)
    if not pooled_ok: candidates=candidates[candidates.model!="hybrid_pooled"]
    advancing=candidates[candidates.apply(competitive,axis=1)]
    if not advancing.empty:
        best=advancing.iloc[0]; alternative={**specs[best.model],"layers":2}
        specs["two_layers"]=alternative
        extra=_screen_candidate(data,alternative,"two_layers",root,ledger)
        frame=pd.concat([frame,extra],ignore_index=True); ranking=_rank(frame)
        candidates=ranking[~ranking.model.str.startswith(("linear","mlp"))]
        if not pooled_ok: candidates=candidates[candidates.model!="hybrid_pooled"]
        advancing=candidates[candidates.apply(competitive,axis=1)]
    frame.to_csv(root/"screen_predictions.csv",index=False); ranking.to_csv(root/"screen_summary.csv",index=False)
    linear=refs[refs.model.str.startswith("linear")]
    selection={"continue":not advancing.empty,"specs":specs,"pooling_allowed":pooled_ok,
        "best_reference_rmse":str(linear.loc[linear.rmse.idxmin(),"model"]),
        "best_reference_brier":str(linear.loc[linear.brier.idxmin(),"model"]),
        "reference_policy":"Development gate uses all controls; final comparisons are validation-selected linear references and exactly matched MLP. MLP77 not claimed beaten on final weeks.",
        "criterion":"RMSE within2% and Brier within5% of strongest development references; both required"}
    if not advancing.empty:
        winner=advancing.iloc[0].model
        selection.update(winner=winner,spec=specs[winner])
    else:
        selection["reason"]="No Transformer meets the predeclared development gate; final evaluation not opened"
    (root/"selection.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    return selection


def evaluate(data,root,ledger,selection):
    if not selection["continue"]: return
    if any(selection["best_reference_"+metric] not in LINEAR_REFERENCES for metric in ("rmse","brier")):
        raise ValueError("Unresolved final reference recipe")
    planned=[f"evaluate-{model}-{block}-{seed}" for block in range(3)
             for model in ("transformer","matched_mlp") for seed in SEEDS]
    needed=sum(not (root/"checkpoints"/name/"metadata.json").exists() for name in planned)
    if len(ledger.entries)+needed>ledger.limit: raise RuntimeError("Final fit budget insufficient before evaluation")
    for block in range(3):
        for model in ("transformer","matched_mlp"):
            for seed in SEEDS:
                spec={**selection["spec"],"seed":seed}
                if model=="matched_mlp": spec.update(variant="mlp_flat",input_variant=selection["spec"]["variant"],layers=1)
                fit_id=f"evaluate-{model}-{block}-{seed}"
                _verified_checkpoint(root/"checkpoints"/fit_id,spec,fit_id,root,ledger)
    selected=selection["spec"]; rows=[]
    for block in range(3):
        dates=TEST_DATES[block*30:(block+1)*30]
        for model in ("transformer","matched_mlp"):
            for seed in SEEDS:
                spec={**selected,"seed":seed}
                if model=="matched_mlp":
                    spec.update(variant="mlp_flat",input_variant=selected["variant"],layers=1)
                predictor=_fit_cached(data,dates[0],spec,f"evaluate-{model}-{block}-{seed}",root,ledger)
                test=_test_data(data,dates,pooled=selected["pooled"])
                row=_attach(predictor,test,TEST_DATES,block+1,model,seed); rows.append(row)
        for pooled in (False,True):
            for summary in (False,True):
                train,val=causal_split(data,dates[0],pooled=pooled)
                name=f"linear-{'77' if summary else 'traditional'}-{'pooled' if pooled else 'btc'}"
                rows.append(_attach(fit_reference(train,val,summary=summary),_test_data(data,dates),TEST_DATES,block+1,name))
    detail=pd.concat(rows,ignore_index=True); detail.to_csv(root/"detail.csv",index=False)
    key=["asset","decision_time","target_end","week","block","model"]
    ensemble=detail.groupby(key,as_index=False).agg({"volatility":"mean","probability":"mean",
        "actual":"first","actual_class":"first","threshold":"first"})
    ensemble.to_csv(root/"ensemble.csv",index=False)
    btc=ensemble[ensemble.asset=="BTCUSDT"]
    _rank(btc).to_csv(root/"summary.csv",index=False)
    comparisons=[]
    for metric in ("rmse","brier"):
        candidate=btc[btc.model=="transformer"]
        references=[selection["best_reference_"+metric],"matched_mlp"]
        for name in dict.fromkeys(references):
            comparisons.append({"reference_model":name,**compare_predictions(candidate,btc[btc.model==name],metric)})
    pd.DataFrame(comparisons).to_csv(root/"evidence.csv",index=False)
    by_block=[]
    for (name,block),group in btc.groupby(["model","block"]): by_block.append({"model":name,"block":block,**metrics(group)})
    pd.DataFrame(by_block).to_csv(root/"block_metrics.csv",index=False)
    by_seed=[]
    for (name,seed),group in detail[detail.asset=="BTCUSDT"].groupby(["model","seed"]):
        by_seed.append({"model":name,"seed":seed,**metrics(group)})
    pd.DataFrame(by_seed).to_csv(root/"seed_metrics.csv",index=False)
    pd.DataFrame(by_seed).groupby("model")[["rmse","brier"]].agg(["mean","std"]).to_csv(root/"seed_dispersion.csv")
    if selected["pooled"]:
        pd.DataFrame([{"asset":asset,"model":name,**metrics(group)} for (asset,name),group
                      in ensemble.groupby(["asset","model"])]).to_csv(root/"asset_metrics.csv",index=False)


def plots(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    checkpoints=list((root/"checkpoints").glob("*/metadata.json"))
    fig,ax=plt.subplots(figsize=(9,4.5))
    for path in checkpoints:
        metadata=json.loads(path.read_text())
        history=metadata["history"]
        ax.plot([h["epoch"] for h in history],[h["validation_loss"] for h in history],alpha=.65,
                label=path.parent.name.removeprefix("screen-"))
    ax.set(xlabel="Epoca",ylabel="Loss di validazione",title="Apprendimento: validazione interna causale")
    ax.grid(alpha=.2)
    if len(checkpoints)<=16: ax.legend(fontsize=6,ncol=2)
    fig.tight_layout(); fig.savefig(root/"learning.png",dpi=150); plt.close(fig)
    for stage,file in [("Sviluppo","screen_predictions.csv"),("Storico esplorativo","ensemble.csv")]:
        path=root/file
        if not path.exists(): continue
        rows=pd.read_csv(path); rows=rows[rows.asset=="BTCUSDT"]
        fig,ax=plt.subplots(figsize=(7,5)); ax.plot([0,1],[0,1],"--",color="gray",linewidth=1)
        for name,g in rows.groupby("model"):
            bins=pd.cut(g.probability,np.linspace(0,1,6),include_lowest=True)
            points=g.groupby(bins,observed=True).agg(p=("probability","mean"),y=("actual_class","mean"))
            ax.plot(points.p,points.y,"o-",label=name,linewidth=1)
        ax.set(xlabel="Probabilità prevista",ylabel="Frequenza osservata",title=f"Calibrazione — {stage}",xlim=(0,1),ylim=(0,1))
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(root/("calibration-"+file.replace(".csv",".png")),dpi=150); plt.close(fig)


def prepare_identity(root,identity,ledger):
    root=Path(root); root.mkdir(parents=True,exist_ok=True); path=root/"identity.json"
    if path.exists():
        if not ledger.path.exists(): raise ValueError("Canonical fit ledger missing; refuse budget reset")
        if json.loads(path.read_text())!=identity: raise ValueError("Output identity differs; frozen experiment")
    else:
        if any(p.name!=".gitignore" for p in root.iterdir()): raise ValueError("Nonempty output without identity")
        ledger.initialize(); path.write_text(json.dumps(identity,indent=2),encoding="utf-8")


def load_selection(root):
    manifest=json.loads((root/"manifest.json").read_text())
    for relative,expected in manifest["artifacts"].items():
        path=root/relative
        if not path.is_file() or sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")
    selection=json.loads((root/"selection.json").read_text())
    if selection!=manifest["selection"]: raise ValueError("Frozen selection differs")
    return selection


def write_report(root,panel,selection,ledger):
    lines=["# Transformer Fourier/Scattering: esperimento multi-crypto", "",
        "Obiettivo: volatilità BTC a sette giorni. Dati pubblici reali Binance; nessuna previsione di direzione.", "",
        "## Dati congelati", "", "| Asset | Giornate | Inizio | Fine |", "|---|---:|---|---|"]
    for asset,frame in panel.items():
        lines.append(f"| {asset} | {len(frame)} | {frame.open_time.iloc[0].date()} | {frame.open_time.iloc[-1].date()} |")
    lines += ["",f"Addestramenti sperimentali consumati: **{len(ledger.entries)}/36**.",
        "WST: 16 posizioni temporali e 30 cammini; Fourier: 28 descrittori. Scaler e target maturi solo dal passato.",
        "", "## Screening cronologico", "",
        "Due fold di sviluppo, precedenti a febbraio 2025. RMSE e Brier sono medie dei valori per fold; più bassi sono migliori.",
        "", "| Modello | RMSE | Brier |", "|---|---:|---:|"]
    for row in pd.read_csv(root/"screen_summary.csv").itertuples():
        lines.append(f"| {row.model} | {row.rmse:.6f} | {row.brier:.6f} |")
    lines += ["", f"Pooling ammesso dal confronto BTC: **{selection['pooling_allowed']}**."]
    if not selection["continue"]:
        lines += ["", "## Esito", "", "Nessun Transformer supera il filtro di sviluppo prefissato:",
            "RMSE entro il 2% e Brier entro il 5% dei migliori riferimenti, contemporaneamente.",
            "Le 90 settimane finali non sono state aperte per questo nuovo esperimento. L'espansione è stata arrestata per evitare costi senza un segnale utile."]
    else:
        lines += ["",f"Finalista: **{selection['winner']}**."]
        if (root/"summary.csv").exists():
            lines += ["", "## Valutazione storica esplorativa", "", "| Modello | RMSE medio blocchi | Brier |", "|---|---:|---:|"]
            for row in pd.read_csv(root/"summary.csv").itertuples():
                lines.append(f"| {row.model} | {row.rmse:.6f} | {row.brier:.6f} |")
            lines += ["", "Le 90 settimane erano già note nel progetto: il risultato non è una conferma su un test intatto.",
                "Le evidenze appaiate in evidence.csv calcolano RMSE complessivo sulle 90 settimane e Brier complessivo; summary.csv media invece le metriche dei tre blocchi.",
                "Tre seed misurano variabilità dell'addestramento; non sono tre repliche indipendenti dei dati."]
    lines += ["", "## Limiti e riproducibilità", "",
        "Le criptovalute sono correlate e selezionate fra asset tuttora disponibili. Più finestre sovrapposte non equivalgono a più storie indipendenti.",
        "Il gate di sviluppo include MLP77; nel finale i riferimenti sono il migliore lineare scelto in sviluppo e la MLP sugli stessi ingressi. Nessun vantaggio finale su MLP77 è dichiarato senza misura.",
        "Checkpoint, selezione e dati sono verificati con hash. Il ledger canonico conserva anche tentativi interrotti/falliti e non si azzera cambiando directory di output.",
        "Curva di apprendimento: learning.png. Calibrazione: calibration-screen_predictions.png.",
        "Le misure per blocco descrivono periodi diversi della stessa serie storica."]
    (root/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--stage",choices=["screen","evaluate"],required=True)
    parser.add_argument("--output-dir",type=Path,required=True); args=parser.parse_args()
    config=json.loads(args.config.read_text()); root=args.output_dir; root.mkdir(parents=True,exist_ok=True)
    (root/".gitignore").write_text("*\n",encoding="utf-8")
    panel=load_panel(tuple(config["symbols"]),config["end_date"],Path(config["data_dir"]))
    signature=dataset_signature(panel)
    import torch,sklearn,kymatio
    source={name:sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in
            ["multicrypto_data.py","transformer_features.py","transformer_models.py","transformer_experiment.py",
             "scattering.py","fourier_wavelet_features.py","fourier_wavelet_volatility_stats.py","volatility.py"]}
    identity={"config":config,"data_signature":signature,"source":source,"ledger_path":str(CANONICAL_LEDGER),
              "versions":{"torch":str(torch.__version__),"numpy":np.__version__,"pandas":pd.__version__,
                          "sklearn":sklearn.__version__,"kymatio":kymatio.__version__}}
    ledger=FitLedger(CANONICAL_LEDGER); prepare_identity(root,identity,ledger)
    data=build_sequence_dataset(panel,cache_dir=Path(config["feature_cache"]))
    if args.stage=="screen": selection=screen(data,root,ledger)
    else:
        selection=load_selection(root); evaluate(data,root,ledger,selection)
    plots(root)
    write_report(root,panel,selection,ledger)
    manifest={**identity,"stage":args.stage,"fit_count":len(ledger.entries),"historical_only":True,
              "assets":{s:len(f) for s,f in panel.items()},"supervised_rows":len(data),
              "wst_shape":list(data.wst.shape),"selection":selection,
              "artifacts":{str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
                  if p.is_file() and p.name not in ["manifest.json"] and not p.name.endswith(".lock")}}
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"stage":args.stage,"fits":len(ledger.entries),"selection":selection}),flush=True)


if __name__=="__main__": main()

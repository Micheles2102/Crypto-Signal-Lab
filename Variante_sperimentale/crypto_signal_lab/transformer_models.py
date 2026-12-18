"""Small numeric encoders, training-only preprocessing and a persistent fit cap."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import time
from uuid import uuid4

from filelock import FileLock
import numpy as np
import pandas as pd
import torch
from torch import nn

from .transformer_features import SequenceDataset

VARIANTS=("raw","wst","fourier","hybrid","mlp_summary","mlp_flat")


class FitLedger:
    def __init__(self,path: Path,limit: int=36):
        if not 1<=limit<=36:
            raise ValueError("Fit limit must be between1 and36")
        self.path=Path(path); self.limit=limit
        self.path.parent.mkdir(parents=True,exist_ok=True)

    @property
    def entries(self):
        if not self.path.exists(): return []
        data=json.loads(self.path.read_text())
        if data["limit"]!=self.limit: raise RuntimeError("Cannot change existing fit budget")
        return data["fits"]

    def _write(self,entries):
        temporary=self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"limit":self.limit,"fits":entries},indent=2),encoding="utf-8")
        temporary.replace(self.path)

    def initialize(self):
        with FileLock(str(self.path)+".lock"):
            if not self.path.exists(): self._write([])

    def reserve(self,fit_id,spec,*,retry=False):
        with FileLock(str(self.path)+".lock"):
            entries=self.entries
            previous=[x for x in entries if x.get("logical_id",x["id"])==fit_id]
            if previous and not retry: raise RuntimeError("Fit already reserved; resume its checkpoint")
            if len(entries)>=self.limit: raise RuntimeError("Experimental fit budget limit reached")
            if previous and previous[-1]["spec"]!=spec: raise ValueError("Retry recipe differs")
            for item in previous:
                if item["status"] in ("reserved","trained"): item["status"]="interrupted"
            attempt=fit_id if not previous else f"{fit_id}-attempt-{len(previous)+1}"
            entries.append({"id":attempt,"logical_id":fit_id,"spec":spec,"status":"reserved"})
            self._write(entries)
            return attempt

    def complete(self,fit_id,statistics):
        self.update(fit_id,"complete",statistics)

    def update(self,fit_id,status,statistics=None):
        with FileLock(str(self.path)+".lock"):
            entries=self.entries
            for item in entries:
                if item["id"]==fit_id:
                    item["status"]=status
                    if statistics is not None: item["statistics"]=statistics
            self._write(entries)


class NumericNetwork(nn.Module):
    def __init__(self,variant,paths,layers=1,input_variant="hybrid"):
        super().__init__(); self.variant=variant; self.paths=paths; self.layers=layers; self.input_variant=input_variant
        if variant.startswith("mlp"):
            size=(77 if variant=="mlp_summary" else
                  {"raw":256,"wst":16*paths,"fourier":28,"hybrid":16*paths+28}[input_variant])
            self.encoder=nn.Sequential(nn.Linear(size,64),nn.GELU(),nn.Dropout(.1),
                                       nn.Linear(64,64),nn.GELU(),nn.Dropout(.1))
            self.head=nn.Linear(64,2)
        else:
            channels=16 if variant=="raw" else 7 if variant=="fourier" else paths
            self.projection=nn.Linear(channels,32)
            self.position=nn.Parameter(torch.empty(16,32))
            nn.init.normal_(self.position,std=.02)
            self.context=nn.Linear(28,32)
            self.context_type=nn.Parameter(torch.zeros(1,1,32))
            layer=nn.TransformerEncoderLayer(32,4,64,.1,activation="gelu",batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
            self.head=nn.Linear(32,2)

    def forward(self,sequence,fourier,summary):
        v=self.variant
        if v=="mlp_summary": return self.head(self.encoder(summary))
        if v=="mlp_flat":
            values=(fourier if self.input_variant=="fourier" else
                    torch.cat([sequence.flatten(1),fourier],dim=1) if self.input_variant=="hybrid" else sequence.flatten(1))
            return self.head(self.encoder(values))
        if v=="fourier": tokens=self.projection(fourier.reshape(-1,4,7)); length=4
        else: tokens=self.projection(sequence); length=16
        tokens=tokens+self.position[:length]
        if v=="hybrid": tokens=torch.cat([tokens,self.context(fourier)[:,None,:]+self.context_type],dim=1)
        return self.head(self.encoder(tokens)[:,:length].mean(dim=1))


def _tensor(value):
    return torch.from_numpy(np.asarray(value,dtype=np.float32))


class SequencePredictor:
    def __init__(self,model,statistics,history=None):
        self.model=model; self.statistics=statistics; self.history=history or []

    def _inputs(self,data):
        s=self.statistics; raw=(self.model.variant=="raw" or
                              self.model.variant=="mlp_flat" and self.model.input_variant=="raw")
        sequence=data.raw_patches if raw else data.wst
        mean=np.array(s["raw_mean" if raw else "wst_mean"])
        scale=np.array(s["raw_scale" if raw else "wst_scale"])
        return (_tensor((sequence-mean)/scale),
                _tensor((data.fourier-np.array(s["fourier_mean"]))/np.array(s["fourier_scale"])),
                _tensor((data.summary-np.array(s["summary_mean"]))/np.array(s["summary_scale"])))

    def _outputs(self,data):
        self.model.eval(); inputs=self._inputs(data); chunks=[]
        with torch.no_grad():
            for start in range(0,len(data),256):
                chunks.append(self.model(*(x[start:start+256] for x in inputs)).numpy())
        return np.concatenate(chunks)

    def predict(self,data):
        if not len(data): raise ValueError("Empty prediction dataset")
        output=self._outputs(data); s=self.statistics
        volatility=np.exp(output[:,0]*s["y_scale"]+s["y_mean"])*s["smearing"]
        probability=torch.sigmoid(_tensor(output[:,1])).numpy().astype(float)
        if not np.isfinite(volatility).all() or (volatility<=0).any():
            raise FloatingPointError("Invalid predicted volatility")
        return pd.DataFrame({"asset":data.asset,"decision_time":data.decision_time,
                             "target_end":data.target_end,"volatility":volatility,
                             "probability":probability,
                             "threshold":[s["thresholds"][a] for a in data.asset]})

    def save(self,path: Path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists(): raise ValueError("Refusing checkpoint overwrite")
        temporary=path.parent/(".part-"+uuid4().hex[:8]); temporary.mkdir()
        torch.save(self.model.state_dict(),temporary/"weights.pt")
        metadata={"variant":self.model.variant,"paths":self.model.paths,"layers":self.model.layers,
                  "input_variant":self.model.input_variant,
                  "statistics":self.statistics,"history":self.history,
                  "weights_sha256":sha256((temporary/"weights.pt").read_bytes()).hexdigest()}
        (temporary/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        for attempt in range(5):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
        s=self.statistics
        if "ledger_path" in s:
            FitLedger(Path(s["ledger_path"]),limit=s["ledger_limit"]).complete(s["attempt_id"],
                {k:s[k] for k in ["epochs","parameter_count","best_validation_loss"]})

    @classmethod
    def load(cls,path: Path):
        path=Path(path); metadata=json.loads((path/"metadata.json").read_text())
        if sha256((path/"weights.pt").read_bytes()).hexdigest()!=metadata.get("weights_sha256"):
            raise ValueError("Checkpoint weights hash mismatch")
        model=NumericNetwork(metadata["variant"],metadata["paths"],metadata["layers"],metadata["input_variant"])
        model.load_state_dict(torch.load(path/"weights.pt",weights_only=True,map_location="cpu"))
        return cls(model,metadata["statistics"],metadata["history"])


def _fit_sequence_model(train: SequenceDataset,validation: SequenceDataset,*,variant: str,
                       seed: int,layers: int=1,ledger: FitLedger|None=None,
                       fit_id: str|None=None,max_epochs: int=50,input_variant: str="hybrid",
                       retry: bool=False,context: str="") -> SequencePredictor:
    if variant not in VARIANTS or layers not in (1,2) or not 1<=max_epochs<=50:
        raise ValueError("Invalid fixed training configuration")
    if not len(train) or not len(validation) or train.target_end.max()>validation.decision_time.min():
        raise ValueError("Training labels must be mature before validation; causal overlap rejected")
    thresholds={a:float(np.median(train.target_volatility[train.asset==a])) for a in np.unique(train.asset)}
    if any(len(np.unique(train.target_volatility[train.asset==a]>thresholds[a]))<2 for a in thresholds):
        raise ValueError("Single-class training asset")
    if not set(validation.asset).issubset(thresholds): raise ValueError("Validation asset absent from training")
    ledger=ledger or FitLedger(Path(".superpowers/sdd/2026-11-05-transformer-multicrypto-volatility/fits.json"))
    fit_id=fit_id or f"{variant}-{seed}-{pd.Timestamp.now().value}"
    recipe={"variant":variant,"seed":seed,"layers":layers,"input_variant":input_variant,
                           "context":context,"train_rows":len(train),"assets":sorted(thresholds),
                           "train_max_label_time":train.target_end.max().isoformat(),
                           "validation_start":validation.decision_time.min().isoformat()}
    attempt=ledger.reserve(fit_id,recipe,retry=retry)
    torch.set_num_threads(1); torch.manual_seed(seed); random.seed(seed)
    torch.use_deterministic_algorithms(True)
    statistics={"thresholds":thresholds,"train_rows":len(train),"seed":seed,
                "fit_id":fit_id,"attempt_id":attempt,"recipe":recipe,
                "ledger_path":str(ledger.path.resolve()),"ledger_limit":ledger.limit,
                "y_mean":float(train.target_log_volatility.mean()),
                "y_scale":float(max(train.target_log_volatility.std(),1e-8)),"smearing":1.}
    for name,values,axes in [("wst",train.wst,(0,1)),("raw",train.raw_patches,(0,1)),
                             ("fourier",train.fourier,0),("summary",train.summary,0)]:
        statistics[name+"_mean"]=values.mean(axis=axes).tolist()
        statistics[name+"_scale"]=np.maximum(values.std(axis=axes),1e-8).tolist()
    predictor=SequencePredictor(NumericNetwork(variant,train.wst.shape[-1],layers,input_variant),statistics)
    model=predictor.model; optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    xtrain=predictor._inputs(train); xval=predictor._inputs(validation)
    def target(data):
        return (_tensor((data.target_log_volatility-statistics["y_mean"])/statistics["y_scale"]),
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
            value=loss(model(*(x[index] for x in xtrain)),yt[index],ct[index])
            if not torch.isfinite(value): raise FloatingPointError("Non-finite training loss")
            value.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            total+=float(value.detach())*len(index)
        model.eval()
        with torch.no_grad(): value=float(loss(model(*xval),yv,cv))
        predictor.history.append({"epoch":epoch+1,"train_loss":total/len(train),"validation_loss":value})
        if value<best-1e-7:
            best=value; best_state=deepcopy(model.state_dict()); stale=0
        else:
            stale+=1
            if stale>=8: break
    if best_state is None: raise FloatingPointError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    fitted=predictor._outputs(train)[:,0]*statistics["y_scale"]+statistics["y_mean"]
    statistics["smearing"]=float(np.mean(np.exp(train.target_log_volatility-fitted)))
    statistics.update(best_validation_loss=best,epochs=len(predictor.history),
                      parameter_count=sum(p.numel() for p in model.parameters()),torch_version=torch.__version__)
    ledger.update(attempt,"trained",{k:statistics[k] for k in ["epochs","parameter_count","best_validation_loss"]})
    return predictor


def fit_sequence_model(train: SequenceDataset,validation: SequenceDataset,*,variant: str,
                       seed: int,layers: int=1,ledger: FitLedger|None=None,
                       fit_id: str|None=None,max_epochs: int=50,input_variant: str="hybrid",
                       retry: bool=False,context: str="") -> SequencePredictor:
    ledger=ledger or FitLedger(Path(".superpowers/sdd/2026-11-05-transformer-multicrypto-volatility/fits.json"))
    fit_id=fit_id or f"{variant}-{seed}-{pd.Timestamp.now().value}"
    count_before=len(ledger.entries)
    try:
        return _fit_sequence_model(train,validation,variant=variant,seed=seed,layers=layers,
            ledger=ledger,fit_id=fit_id,max_epochs=max_epochs,input_variant=input_variant,retry=retry,context=context)
    except Exception:
        matching=[x for x in ledger.entries if x.get("logical_id",x["id"])==fit_id]
        if len(ledger.entries)>count_before and matching and matching[-1]["status"]=="reserved":
            ledger.update(matching[-1]["id"],"failed")
        raise

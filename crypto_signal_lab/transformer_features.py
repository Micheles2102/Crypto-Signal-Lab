"""Causal sequence inputs with explicit decision and label-availability times."""
from __future__ import annotations

from dataclasses import dataclass,fields
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .multicrypto_data import DAY,validate_daily_frame
from .scattering import (_transform_signals,_features_from_coefficients,window_log_returns,
                         scattering_runtime_metadata,_get_scattering,MAIN_WST_CONFIG)
from .fourier_wavelet_features import extract_fourier_activity_features
from .volatility import extract_traditional_features


@dataclass
class SequenceDataset:
    asset: np.ndarray
    decision_time: pd.DatetimeIndex
    target_end: pd.DatetimeIndex
    wst: np.ndarray
    fourier: np.ndarray
    raw_patches: np.ndarray
    traditional: np.ndarray
    scattering_summary: np.ndarray
    target_volatility: np.ndarray
    target_log_volatility: np.ndarray

    def __len__(self):
        return len(self.asset)

    def take(self,index) -> "SequenceDataset":
        return SequenceDataset(**{f.name:getattr(self,f.name)[index] for f in fields(self)})

    @property
    def summary(self):
        return np.concatenate([self.traditional,self.fourier,self.scattering_summary],axis=1)


def extract_wst_sequence(window: pd.DataFrame) -> np.ndarray:
    return np.stack(_transform_signals(window_log_returns(window)[None,:]),axis=-1)[0]


def dataset_signature(panel: dict[str,pd.DataFrame]) -> str:
    digest=sha256(b"transformer-sequences-v1")
    digest.update(json.dumps(scattering_runtime_metadata(),sort_keys=True).encode())
    for name in ["transformer_features.py","scattering.py","fourier_wavelet_features.py","volatility.py"]:
        digest.update((Path(__file__).parent/name).read_bytes())
    digest.update(f"numpy={np.__version__};pandas={pd.__version__}".encode())
    for symbol,frame in sorted(panel.items()):
        digest.update(symbol.encode())
        digest.update(pd.util.hash_pandas_object(frame,index=False).values.tobytes())
    return digest.hexdigest()


def build_sequence_dataset(panel: dict[str,pd.DataFrame], *, cache_dir: Path|None=None) -> SequenceDataset:
    key=dataset_signature(panel)
    if cache_dir is not None:
        root=Path(cache_dir); root.mkdir(parents=True,exist_ok=True)
        path=root/f"sequences-{key}.npz"; meta=path.with_suffix(".json")
        if path.exists() and meta.exists():
            m=json.loads(meta.read_text())
            if m.get("signature")!=key: raise ValueError("Sequence cache identity/signature mismatch")
            if m["sha256"]!=sha256(path.read_bytes()).hexdigest():
                raise ValueError("Sequence cache hash mismatch")
            with np.load(path,allow_pickle=False) as saved:
                values={f.name:saved[f.name] for f in fields(SequenceDataset)}
            for name in ["decision_time","target_end"]:
                values[name]=pd.to_datetime(values[name],utc=True)
            return SequenceDataset(**values)
    chunks=[]
    for symbol,frame in sorted(panel.items()):
        validate_daily_frame(frame,symbol=symbol)
        n=len(frame)-262
        if n<=0:
            raise ValueError(f"{symbol}: not enough mature seven-day targets")
        close=frame.close.to_numpy(dtype=float)
        logs=np.log(close)
        internal=np.diff(logs)
        signals=np.empty((n,256),dtype=float)
        signals[:,0]=np.log(close[:n]/frame.open.to_numpy(dtype=float)[:n])
        signals[:,1:]=np.lib.stride_tricks.sliding_window_view(internal,255)[:n]
        seq=[]; summaries=[]
        for start in range(0,n,128):
            coefficients=_transform_signals(signals[start:start+128])
            seq.append(np.stack(coefficients,axis=-1))
            summaries.append(_features_from_coefficients(coefficients))
        fourier=[]; traditional=[]
        for i in range(n):
            window=frame.iloc[i:i+256]
            fourier.append(list(extract_fourier_activity_features(window).values()))
            traditional.append(list(extract_traditional_features(window,"1d").values()))
        future=np.lib.stride_tricks.sliding_window_view(internal,7)[255:255+n]
        target=np.sqrt(np.sum(future**2,axis=1))
        times=pd.DatetimeIndex(frame.open_time)
        chunks.append(SequenceDataset(
            np.full(n,symbol),times[255:255+n]+DAY,times[262:262+n]+DAY,
            np.concatenate(seq),np.array(fourier),signals.reshape(n,16,16),
            np.array(traditional),np.concatenate(summaries),target,np.log(target+1e-12)))
    if not chunks:
        raise ValueError("Empty panel")
    values={}
    for f in fields(SequenceDataset):
        parts=[getattr(c,f.name) for c in chunks]
        values[f.name]=(parts[0].append(parts[1:]) if f.name in ["decision_time","target_end"]
                        else np.concatenate(parts))
    result=SequenceDataset(**values)
    if cache_dir is not None:
        payload={f.name:(getattr(result,f.name).asi8 if f.name in ["decision_time","target_end"]
                         else getattr(result,f.name)) for f in fields(result)}
        np.savez_compressed(path,**payload)
        layout=_get_scattering(MAIN_WST_CONFIG).meta()
        paths=[{"order":int(order),"key":list(map(int,k)),
                "xi":[float(x) if np.isfinite(x) else None for x in xi]}
               for order,k,xi in zip(layout["order"],layout["key"],layout["xi"])]
        meta.write_text(json.dumps({"signature":key,"sha256":sha256(path.read_bytes()).hexdigest(),
                                    "rows":len(result),"paths":result.wst.shape[-1],"ordered_paths":paths}),encoding="utf-8")
    return result

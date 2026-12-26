"""Data-only versioned classifier artifact and offline monitoring helpers."""

import hashlib
import json
import numpy as np

FORMAT="ai-learning-logistic-v1"
MAX_ARTIFACT_BYTES=65536
MAX_FEATURES=64
MAX_ROWS=10000


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _unique_pairs(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise ValueError("Duplicate JSON key.")
        result[k]=v
    return result


def _reject_constant(value):
    raise ValueError("Nonfinite JSON number.")


def _vector(values,n,positive=False):
    if (not isinstance(values,list) or len(values)!=n
            or any(type(v) not in (int,float) for v in values)):
        raise ValueError("Invalid numeric vector.")
    try: a=np.asarray(values,dtype=float)
    except (ValueError,OverflowError) as exc: raise ValueError("Invalid numeric range.") from exc
    if not np.isfinite(a).all() or (positive and np.any(a<=0)):
        raise ValueError("Nonfinite or nonpositive numeric vector.")
    return a


def _short_string(v):
    return isinstance(v,str) and 0<len(v)<=128


def validate_artifact(obj):
    required={"format","model_id","features","classes","mean","scale","weights","bias","metadata"}
    if not isinstance(obj,dict) or set(obj)!=required or obj["format"]!=FORMAT:
        raise ValueError("Unsupported or malformed schema.")
    if not _short_string(obj["model_id"]): raise ValueError("Invalid model ID.")
    fields=obj["features"]
    if (not isinstance(fields,list) or not 1<=len(fields)<=MAX_FEATURES
            or not all(_short_string(x) for x in fields) or len(set(fields))!=len(fields)):
        raise ValueError("Invalid feature schema.")
    if obj["classes"]!=[0,1] or any(type(x) is not int for x in obj["classes"]):
        raise ValueError("Expected binary integer classes [0,1].")
    n=len(fields)
    for key in ("mean","scale","weights"):
        _vector(obj[key],n,positive=key=="scale")
    _vector([obj["bias"]],1)
    meta=obj["metadata"]
    if (not isinstance(meta,dict) or set(meta)!={"seed","numpy","sklearn","recipe"}
            or type(meta["seed"]) is not int or not 0<=meta["seed"]<2**32
            or not all(_short_string(meta[k]) for k in ("numpy","sklearn","recipe"))):
        raise ValueError("Invalid metadata.")
    return obj


def dump_artifact(obj):
    validate_artifact(obj)
    data=json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
    if len(data)>MAX_ARTIFACT_BYTES: raise ValueError("Artifact too large.")
    return data


def load_artifact(data,expected_sha=None):
    """Parse bounded JSON only, never executable pickle/joblib. Hash is optional integrity check."""
    if not isinstance(data,bytes) or not 0<len(data)<=MAX_ARTIFACT_BYTES:
        raise ValueError("Invalid artifact size.")
    if expected_sha is not None and digest(data)!=expected_sha:
        raise ValueError("Artifact hash mismatch.")
    try:
        obj=json.loads(data.decode("utf-8"),object_pairs_hook=_unique_pairs,parse_constant=_reject_constant)
        return validate_artifact(obj)
    except (TypeError,UnicodeError,RecursionError,OverflowError) as exc:
        raise ValueError("Malformed artifact.") from exc


def predict_probabilities(artifact,X,feature_names):
    validate_artifact(artifact)
    if list(feature_names)!=artifact["features"]:
        raise ValueError("Feature names/order mismatch.")
    X=np.asarray(X,dtype=float)
    if (X.ndim!=2 or not 1<=len(X)<=MAX_ROWS or X.shape[1]!=len(feature_names)
            or not np.isfinite(X).all()):
        raise ValueError("Invalid feature matrix.")
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        z=((X-np.asarray(artifact["mean"]))/np.asarray(artifact["scale"]))@np.asarray(artifact["weights"])+artifact["bias"]
    if not np.isfinite(z).all(): raise ValueError("Prediction overflow.")
    ez=np.exp(-np.abs(z))
    positive=np.where(z>=0,1/(1+ez),ez/(1+ez))
    return np.column_stack([1-positive,positive])


def artifact_from_pipeline(pipeline,features,model_id,seed,recipe):
    import sklearn
    scaler,model=pipeline.steps[0][1],pipeline.steps[1][1]
    if not np.array_equal(model.classes_,[0,1]):
        raise ValueError("Expected fitted binary logistic model.")
    obj={"format":FORMAT,"model_id":model_id,"features":list(features),"classes":[0,1],
         "mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
         "weights":model.coef_[0].tolist(),"bias":float(model.intercept_[0]),
         "metadata":{"seed":seed,"numpy":np.__version__,"sklearn":sklearn.__version__,"recipe":recipe}}
    return validate_artifact(obj)


FEATURES=("sensor_a","sensor_b","aux_sensor")


def sensor_batch(count,seed,scenario="in_range"):
    """Original independent synthetic sensor cohort, no user/real-world data."""
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(count,3))
    if scenario=="covariate": X[:,0]+=1.3
    elif scenario=="irrelevant_shift": X[:,2]+=2.5
    elif scenario not in {"in_range","concept"}: raise ValueError("Unknown scenario.")
    latent=X[:,0]+.8*X[:,1]+rng.normal(0,.24,count)
    if scenario=="concept": latent=-latent
    return X,(latent>0).astype(int)


def monitor_batch(artifact,X,reference_mean,reference_std,drift_threshold,accuracy_floor,labels=None):
    """Feature drift is an unlabeled signal; accuracy is unavailable until labels arrive."""
    if not np.isfinite(drift_threshold) or drift_threshold<=0 or not 0<=accuracy_floor<=1:
        raise ValueError("Invalid fixed thresholds.")
    P=predict_probabilities(artifact,X,artifact["features"])
    X=np.asarray(X,dtype=float)
    n=X.shape[1]
    a=_vector(list(reference_mean),n); b=_vector(list(reference_std),n,positive=True)
    drift=np.abs(X.mean(axis=0)-a)/b
    if labels is None:
        acc=None
    else:
        y=np.asarray(labels)
        if y.shape!=(len(X),) or not np.isin(y,[0,1]).all():
            raise ValueError("Invalid delayed labels.")
        acc=float(np.mean(P.argmax(axis=1)==y))
    return {"drift_by_feature":drift.tolist(),"drift_alert":bool(drift.max()>drift_threshold),
            "accuracy":acc,"performance_alert":None if acc is None else bool(acc<accuracy_floor)}

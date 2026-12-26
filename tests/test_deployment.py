import copy
import json
import numpy as np
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from practical_ml.deployment import (
    FEATURES,sensor_batch,artifact_from_pipeline,dump_artifact,load_artifact,digest,
    predict_probabilities,monitor_batch,MAX_ARTIFACT_BYTES)


def fitted():
    X,y=sensor_batch(180,1)
    model=make_pipeline(StandardScaler(),LogisticRegression()).fit(X,y)
    return model,artifact_from_pipeline(model,FEATURES,"test",1,"test-recipe")


def test_artifact_roundtrip_and_schema():
    model,obj=fitted()
    data=dump_artifact(obj)
    restored=load_artifact(data,digest(data))
    X,_=sensor_batch(25,2)
    assert np.array_equal(predict_probabilities(obj,X,FEATURES),predict_probabilities(restored,X,FEATURES))
    assert np.allclose(model.predict_proba(X),predict_probabilities(restored,X,FEATURES))
    with pytest.raises(ValueError): load_artifact(data,"bad-hash")
    with pytest.raises(ValueError): predict_probabilities(restored,X,FEATURES[::-1])
    with pytest.raises(ValueError): predict_probabilities(restored,np.ones((1,2)),FEATURES)
    with pytest.raises(ValueError): predict_probabilities(restored,np.array([[0,1,np.nan]]),FEATURES)


def test_reject_malformed_and_oversized_artifacts():
    _,obj=fitted()
    for data in (b"nope",b'{"format": "x", "format":"y"}',b'{"x":NaN}',b"x"*(MAX_ARTIFACT_BYTES+1)):
        with pytest.raises(ValueError): load_artifact(data)
    for key,value in [("weights",[1]),("scale",[0,1,1]),("bias",float("inf")),
                      ("format","v999"),("classes",[False,True]),("metadata",{})]:
        bad=copy.deepcopy(obj);bad[key]=value
        with pytest.raises(ValueError): load_artifact(json.dumps(bad).encode())
    bad=copy.deepcopy(obj);del bad["mean"]
    with pytest.raises(ValueError): load_artifact(json.dumps(bad).encode())


def test_label_delay_and_drift_scenarios():
    _,obj=fitted()
    ref,ref_y=sensor_batch(1000,3)
    X,y=sensor_batch(500,4,"in_range")
    concept,y2=sensor_batch(500,4,"concept")
    assert np.array_equal(X,concept) and np.array_equal(y,1-y2)
    args=(obj,X,ref.mean(axis=0).tolist(),ref.std(axis=0).tolist(),.5,.8)
    no_labels=monitor_batch(*args)
    real=monitor_batch(*args,y)
    reversed_labels=monitor_batch(*args,y2)
    assert no_labels["accuracy"] is None and no_labels["performance_alert"] is None
    assert not real["drift_alert"] and not reversed_labels["drift_alert"]
    assert real["accuracy"]>.8 and reversed_labels["accuracy"]<.2
    assert not real["performance_alert"] and reversed_labels["performance_alert"]
    shifted,sy=sensor_batch(500,5,"irrelevant_shift")
    result=monitor_batch(obj,shifted,args[2],args[3],.5,.8,sy)
    assert result["drift_alert"]
    assert result==monitor_batch(obj,shifted,args[2],args[3],.5,.8,sy)

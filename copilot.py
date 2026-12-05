from functools import lru_cache
import json
from pathlib import Path
from typing import Literal
import pandas as pd
import joblib
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel
from features import features
from policy import retrieve,context
from tickets import validated
import mock_llm

class RetentionBrief(BaseModel):
    subscriber_id:str
    risk_band:Literal["High","Medium","Low"]
    recommended_action:str
    policy_source:str

@lru_cache
def inputs():
    """Load the scored priority queue, segments and fitted pipeline."""
    return (pd.read_csv("outputs/retention_priority.csv").set_index("subscriber_id"),
            pd.read_csv("outputs/segments.csv").set_index("subscriber_id"),
            joblib.load("outputs/churn_model.joblib"))

def build_brief(subscriber_id):
    """Reconcile SQL facts and model score before validating an offer."""
    priority,segments,model=inputs()
    row=features(subscriber_id)
    prob=priority.loc[subscriber_id,"churn_probability"]
    assert round(model.predict_proba(row)[0,1],4)==round(prob,4)
    risk="High" if prob>=.40 else "Medium" if prob>=.20 else "Low"
    tenure,failed=int(row.tenure_months.iloc[0]),int(row.n_failed_6m.iloc[0])
    facts=dict(subscriber_id=subscriber_id,risk_band=risk,tenure_months=tenure,failed_recharges_6m=failed,segment=segments.loc[subscriber_id,"segment_name"])
    hits=retrieve(f"retention offer for a {risk} risk subscriber with {tenure} months tenure and {failed} failed recharges")
    user="FACTS:\n"+"\n".join(f"{k}: {v}" for k,v in facts.items())+"\n\nPOLICY CONTEXT:\n"+context(hits)
    expected=("No retention offer applies" if risk!="High" else "auto-renew setup call" if failed>=3 else "loyalty discount of 15 percent" if tenure>=12 else "free add-on pack for 2 months")
    def check(record):
        """Reject mismatched identities, sources and policy actions."""
        if (record.subscriber_id!=subscriber_id or record.risk_band!=risk or record.policy_source!="retention_offers_policy.txt" or not (Path("data/policies")/record.policy_source).is_file() or expected not in record.recommended_action):
            raise ValueError("Identity, risk band, action or policy source is inconsistent")
    record,attempts,_=validated([dict(role="system",content="RETENTION BRIEF. Reply with one JSON object only. Use only the policy context."),dict(role="user",content=user)],PydanticOutputParser(pydantic_object=RetentionBrief),check)
    return dict(facts=facts,brief=record.model_dump() if record else None,attempts=attempts,status="valid" if record else "manual_review")

if __name__=="__main__":
    mock_llm.reset()
    rows=[build_brief(sid) for sid in inputs()[0].index]
    Path("outputs/retention_briefs.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    print(pd.Series([r["status"] for r in rows]).value_counts())
    valid=pd.DataFrame([r["brief"] for r in rows if r["brief"]])
    print(valid.risk_band.value_counts(),valid.recommended_action.value_counts())

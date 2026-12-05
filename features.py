import sqlite3
import pandas as pd
import numpy as np

NUM="tenure_months age add_on_count monthly_recharge_inr hours_watched_per_week hd_hours_per_week sports_hours_per_week channels_watched support_calls_90d n_success_6m n_failed_6m recency_days".split()
CAT="city plan_id payment_mode auto_renew".split()

def features(subscriber_id=None):
    """Join subscriber facts to recharge history known at the March cutoff."""
    query="""SELECT s.*,coalesce(h.n_success_6m,0) n_success_6m,
    coalesce(h.n_failed_6m,0) n_failed_6m,h.recency_days FROM subscribers s LEFT JOIN
    (SELECT subscriber_id,sum(status='success') n_success_6m,sum(status='failed') n_failed_6m,
    julianday('2026-03-31')-julianday(max(case when status='success' then recharge_date end)) recency_days
    FROM recharges WHERE recharge_date BETWEEN '2025-10-01' AND '2026-03-31' GROUP BY subscriber_id) h
    USING(subscriber_id)"""
    with sqlite3.connect("data/tataplay.db") as db:
        return pd.read_sql(query+(" WHERE s.subscriber_id=?" if subscriber_id else "")+" ORDER BY s.rowid",db,params=[subscriber_id] if subscriber_id else []).replace({None:np.nan})

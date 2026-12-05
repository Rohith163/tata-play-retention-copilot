from pathlib import Path
import sqlite3
import pandas as pd

raw = Path("data/raw")
clean = Path("data/clean")
clean.mkdir(exist_ok=True)
s,r,p = [pd.read_csv(raw / f"{name}.csv") for name in ("subscribers","recharges","plans")]
for frame in (s,r):
    print(frame.shape, "duplicate rows", frame.duplicated().sum())
    print(pd.DataFrame({"type":frame.dtypes,"missing":frame.isna().sum(),"percent":frame.isna().mean()*100}).round(2))
print("IDs, invalid ages, city and renew variants",s.subscriber_id.nunique(),((s.age<10)|(s.age>100)).sum(),s.city.nunique(),s.auto_renew.nunique())
print("Recharge IDs, malformed amounts, status variants, orphans",r.recharge_id.nunique(),pd.to_numeric(r.amount_inr,errors="coerce").isna().sum(),r.status.nunique(),(~r.subscriber_id.isin(s.subscriber_id)).sum())
s=s.drop_duplicates().copy()
cities=s.city.str.strip().str.title().replace(dict(Bangalore="Bengaluru",Bombay="Mumbai",Madras="Chennai",Calcutta="Kolkata",**{"New Delhi":"Delhi","Hyd":"Hyderabad"}))
renew=s.auto_renew.str.strip().str.lower().map(dict(yes="Yes",y="Yes",no="No",n="No",true="Yes",false="No"))
assert renew.notna().all()
print("City and renew edits",cities.ne(s.city).sum(),renew.ne(s.auto_renew).sum())
s.city,s.auto_renew=cities,renew
print("Invalid ages after deduplication",((s.age<10)|(s.age>100)).sum())
s.age=s.age.where(s.age.between(10,100))
print(s.city.value_counts(),s.auto_renew.value_counts(),s[['age','payment_mode']].isna().sum(),s.churned.sum())
r=r.drop_duplicates().loc[lambda x:x.subscriber_id.isin(s.subscriber_id)].copy()
print("Status edits",sum(r.status!=r.status.str.lower()))
r.status=r.status.str.lower()
amount=pd.to_numeric(r.amount_inr,errors="coerce")
print("Amounts rebuilt",amount.isna().sum())
r.amount_inr=amount.fillna(r.subscriber_id.map(s.set_index("subscriber_id").monthly_recharge_inr)).astype(int)
r.recharge_date=pd.to_datetime(r.recharge_date).dt.date
print("Dates parsed",len(r),r.status.value_counts(),r.loc[r.status=="success","amount_inr"].sum())
with sqlite3.connect("data/tataplay.db") as db:
    for name,frame in zip(("subscribers","recharges","plans"),(s,r,p)):
        frame.to_csv(clean/f"{name}.csv",index=False)
        frame.to_sql(name,db,index=False,if_exists="replace")
    a,b,c,d=[pd.read_sql(q,db) for q in Path("sql/queries.sql").read_text().split(";") if q.strip()]
print(a.to_string(index=False),len(b),sum(b.tenure_months==0),c[c['rank']==1].city.value_counts(),c[c.city=="Kolkata"].head(4),d,sep="\n")
check=r.query("status=='success'").merge(s).merge(p).groupby("plan_name").amount_inr.sum()
assert check["Premium"]==a.iloc[0].revenue

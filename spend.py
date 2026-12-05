import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,mean_absolute_error,root_mean_squared_error
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.model_selection import train_test_split,GridSearchCV
from features import features

data=features()
cols=["tenure_months","hours_watched_per_week","monthly_recharge_inr"]
scaler=StandardScaler().fit(data[cols])
z=scaler.transform(data[cols])
for k in range(2,9):
    fit=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z)
    print("K, inertia, silhouette",k,round(fit.inertia_,2),round(silhouette_score(z,fit.labels_),4))
    if k==4:
        model=fit
profile=data.groupby(model.labels_)[cols+["churned"]].mean()
names={profile.monthly_recharge_inr.idxmax():"Premium",profile.churned.idxmax():"At-Risk"}
for i in profile.index.difference(list(names)):
    names[i]="Light viewers" if profile.loc[i,"hours_watched_per_week"]<18 else "Regular viewers"
data["segment_id"]=model.labels_
data["segment_name"]=data.segment_id.map(names)
print(profile.assign(count=np.bincount(model.labels_),name=names).to_string())
new=scaler.transform(pd.DataFrame([[4,15,520]],columns=cols))
dist=np.linalg.norm(model.cluster_centers_-new,axis=1)
assert dist.argmin()==model.predict(new)[0]
print("Scaled example, distances, assignment",new,dist,names[dist.argmin()])
data[["subscriber_id","segment_id","segment_name"]].to_csv("outputs/segments.csv",index=False)
usage=["hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched"]
corr=data[usage].corr()
print(corr.to_string())
for i,c in enumerate(usage):
    print(c,"above 0.9:",corr[c].iloc[:i].loc[lambda x:x.abs()>.9].to_dict())
features_spend=["monthly_recharge_inr","tenure_months"]+usage+["support_calls_90d"]
stayers=data.query("churned==0")
X,V,y,w=train_test_split(stayers[features_spend],stayers.next_cycle_recharge_inr,test_size=.2,random_state=42)
print("Train/test",len(X),len(V))
for estimator in (LinearRegression(),Ridge(),Lasso(max_iter=10000)):
    name=type(estimator).__name__.lower()
    grid={} if name=="linearregression" else {name+"__alpha":[.001,.01,.1,.5,1,2,3,10,30,100]}
    cv=GridSearchCV(make_pipeline(StandardScaler(),estimator),grid,cv=5,scoring="r2").fit(X,y)
    pred=cv.predict(V)
    print(name,cv.best_params_,"CV/test R2, MAE, RMSE",cv.best_score_,cv.score(V,w),mean_absolute_error(w,pred),root_mean_squared_error(w,pred))
    if name=="ridge":
        ridge=cv.best_estimator_
    if name=="lasso":
        print("Zero coefficients",np.array(features_spend)[cv.best_estimator_[-1].coef_==0])
for model in (LinearRegression(),Ridge(alpha=30)):
    coefficients=[]
    for k in range(5):
        sample=X.sample(frac=.8,random_state=k)
        coefficients.append(make_pipeline(StandardScaler(),model).fit(sample,y.loc[sample.index])[-1].coef_[2])
    print(type(model).__name__,"population SD",np.std(coefficients))
priority=pd.read_csv("outputs/test_scores.csv").merge(data,on=["subscriber_id","churned"])
priority["predicted_next_recharge_inr"]=ridge.predict(priority[features_spend])
priority["revenue_at_risk_inr"]=priority.churn_probability*priority.predicted_next_recharge_inr
top=priority.nlargest(15,"revenue_at_risk_inr")
top[["subscriber_id","churn_probability","predicted_next_recharge_inr","revenue_at_risk_inr","segment_name","churned"]].to_csv("outputs/retention_priority.csv",index=False)
print("Priority total INR and observed churners",round(top.revenue_at_risk_inr.sum(),2),top.churned.sum())

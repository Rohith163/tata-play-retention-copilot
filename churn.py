import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline,Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from features import features,NUM,CAT

def pipeline(model,leak=False):
    """Place all learned transformations inside each training fold."""
    pre=ColumnTransformer([("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUM+(["next_cycle_recharge_inr"] if leak else [])),("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore")),CAT+(["closure_request_logged"] if leak else []))])
    return Pipeline([("pre",pre),("model",model)])

def metrics(y,p):
    """Return accuracy, precision, recall and F1 for churn."""
    return np.round([metric(y,p,zero_division=0) if metric!=accuracy_score else metric(y,p) for metric in (accuracy_score,precision_score,recall_score,f1_score)],4)

data=features()
rest,test=train_test_split(data,test_size=.2,stratify=data.churned,random_state=42)
train,val=train_test_split(rest,test_size=.25,stratify=rest.churned,random_state=42)
print("Missing recency",data.recency_days.isna().sum(),"rows and positives",[(len(x),x.churned.sum()) for x in (train,val,test)])
print("Baseline",metrics(val.churned,np.zeros(len(val))))
forest=RandomForestClassifier(random_state=42)
logit=LogisticRegression(max_iter=1000)
for name,model,leak in [("Leakage experiment",forest,True),("Forest",forest,False),("Logistic",logit,False),("Tree",DecisionTreeClassifier(random_state=42),False)]:
    fitted=pipeline(model,leak).fit(train,train.churned)
    print(name,"train accuracy",fitted.score(train,train.churned),"validation",metrics(val.churned,fitted.predict(val)))
pre=fitted["pre"]
matrix=pre.transform(train)
assert np.isfinite(matrix).all()
num=pre.named_transformers_["num"]
print("Width, median age, train/full tenure",matrix.shape[1],num[0].statistics_[1],num[1].mean_[0],data.tenure_months.mean())
for depth in range(1,11):
    tree=pipeline(DecisionTreeClassifier(max_depth=depth,random_state=42)).fit(train,train.churned)
    print("depth / train accuracy / validation F1",depth,round(tree.score(train,train.churned),4),round(f1_score(val.churned,tree.predict(val)),4))
results=[]
for name,model,grid in [("Logistic",logit,dict(C=[.01,.1,1,10,100])),("Forest",forest,dict(n_estimators=[50,100,150],max_depth=[3,4,5,6,8],max_features=[3,4,5]))]:
    search=GridSearchCV(pipeline(model),{"model__"+k:v for k,v in grid.items()},cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring="f1",n_jobs=2).fit(train,train.churned)
    best=search.best_estimator_
    print(name,"CV",search.best_params_,search.best_score_,search.cv_results_["std_test_score"][search.best_index_])
    names=best["pre"].get_feature_names_out()
    if name=="Forest":
        imp=best["model"].feature_importances_
        print("Top five",[(str(names[i]),round(imp[i],4)) for i in imp.argsort()[-5:][::-1]])
    else:
        print("Logit coefficients",[(str(n),round(v,4)) for n,v in zip(names,best["model"].coef_[0]) if n in ["num__support_calls_90d","num__tenure_months","num__n_failed_6m"]])
    prob=best.predict_proba(val)[:,1]
    curve=[]
    for t in range(10,91,5):
        tn,fp,fn,tp=confusion_matrix(val.churned,prob>=t/100).ravel()
        curve.append((int(300*fp+1200*fn),t/100))
    cost,threshold=min(curve)
    print(name,"validation threshold/cost",[(t,c) for c,t in curve])
    results.append((cost,name,threshold,best))
winner=min(results,key=lambda x:x[0])
print("Selected by validation",winner[:3])
for cost,name,threshold,best in results:
    prob=best.predict_proba(test)[:,1]
    pred=prob>=threshold
    tn,fp,fn,tp=confusion_matrix(test.churned,pred).ravel()
    print(name,"test TN FP FN TP",tn,fp,fn,tp,"metrics",metrics(test.churned,pred),"cost",300*fp+1200*fn)
    if name==winner[1]:
        path="outputs/churn_model.joblib"
        joblib.dump(best,path)
        assert np.array_equal(prob,joblib.load(path).predict_proba(test)[:,1])
        test.assign(churn_probability=prob)[["subscriber_id","churn_probability","churned"]].to_csv("outputs/test_scores.csv",index=False)

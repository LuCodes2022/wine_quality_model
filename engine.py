from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn

class WineEngine:
    def __init__(self, path):
        path=Path(path)
        self.versions=json.loads((path/'versions.json').read_text())
        if sklearn.__version__ != self.versions['scikit-learn']:
            raise RuntimeError(f"Model requires scikit-learn {self.versions['scikit-learn']}; installed {sklearn.__version__}.")
        self.bundle=joblib.load(path/'wine_model.joblib')
        self.features=self.bundle['feature_names']
        self.model=self.bundle['model']
        self.ref=pd.read_csv(path/'reference_profiles.csv')
        self.scaler=self.bundle['reference_scaler']
        self.nn=self.bundle['reference_neighbors']
        self.z=self.scaler.transform(self.ref[self.features])
    def frame(self, profile):
        row=pd.DataFrame([profile],columns=self.features).astype(float)
        if not np.isfinite(row.to_numpy()).all(): raise ValueError('All features must be finite.')
        return row
    def assess(self, profile):
        row=self.frame(profile); b=self.bundle
        p=float(self.model.predict(row)[0]); q=b['conformal_radius']
        d=float(self.nn.kneighbors(self.scaler.transform(row),n_neighbors=1)[0][0,0])
        outside=[f for f in self.features if not b['feature_min'][f]<=profile[f]<=b['feature_max'][f]]
        return dict(prediction=p,lower=p-q,upper=p+q,distance=d,unusual=bool(outside or d>b['novelty_threshold']),outside=outside)
    def benchmark(self,profile,k=5):
        d,i=self.nn.kneighbors(self.scaler.transform(self.frame(profile)),n_neighbors=k)
        return self.ref.iloc[i[0]].assign(distance=d[0]).reset_index(drop=True)
    def simulate(self,profile,feature,values):
        rows=[]
        for v in values:
            a=self.assess(dict(profile,**{feature:float(v)})); rows.append({feature:v,**a})
        return pd.DataFrame(rows)
    def optimize(self,profile,editable,max_edit=.75,max_other=.25,penalty=.1):
        base=self.assess(profile)
        if base['unusual']: return pd.DataFrame()
        delta=np.abs(self.z-self.scaler.transform(self.frame(profile)))
        mask=(delta<=np.array([max_edit if f in editable else max_other for f in self.features])).all(axis=1)
        out=self.ref.loc[mask,self.features].copy()
        if out.empty:return out
        out['predicted_quality']=self.model.predict(out[self.features]);out['gain']=out.predicted_quality-base['prediction'];out['distance']=np.linalg.norm(delta[mask],axis=1);out['objective']=out.gain-penalty*out.distance
        return out.loc[(out.gain>0)&(out.objective>0)].sort_values('objective',ascending=False).head(5)

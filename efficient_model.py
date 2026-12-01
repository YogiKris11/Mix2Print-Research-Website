"""Hybrid ExtraTrees + HistGradientBoosting inference for Mix2Print C17.
Trains the public-data model on website startup; no hidden labels are used.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction import DictVectorizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'mix2print_train.csv'

MATERIAL_CLASSES = ['Alginate','Gelatin','PCL','PLGA','Hyaluronic Acid','Collagen','Chitosan','Cellulose','Hydroxyapatite','Other']
KEYWORDS = ['crosslink','cacl2','calcium','pei','uv','photo','initiator','molecular weight','mw','fibronectin','cool','bath','thrombin','genipin','citrate','filler','cell','viscosity','temperature','pressure','extrusion','nozzle']

def parse_components(s):
    pat = r'([A-Za-z0-9\s\-\(\),]+?)\s*\[([0-9.]+)\s*([a-zA-Z%/]+)\]'
    return [{'name':n.strip(),'concentration':float(v),'unit':u.strip().lower()} for n,v,u in re.findall(pat,str(s))]

def parse_needle(s):
    s=str(s); m=re.search(r'([0-9.]+)\s*[µu]m',s,re.I); d=float(m.group(1)) if m else None
    if d is None:
        g=re.search(r'(\d+)\s*gauge',s,re.I)
        if g: d={18:838,19:686,20:603,21:514,22:413,23:337,24:311,25:260,26:260,27:210,30:159,32:108}.get(int(g.group(1)))
    geom='cylindrical' if 'cylindrical' in s.lower() else ('conical' if 'conical' in s.lower() else '')
    return d,geom

def features(row):
    comps=parse_components(row.get('Components',''))
    base={k:0.0 for k in MATERIAL_CLASSES}
    for c in comps:
        n=c['name'];v=c['concentration']
        if 'Alginate' in n: base['Alginate']+=v
        elif 'Gelatin' in n or 'GelMA' in n: base['Gelatin']+=v
        elif 'PCL' in n or 'Polycaprolactone' in n: base['PCL']+=v
        elif 'PLGA' in n: base['PLGA']+=v
        elif 'Hyaluronic' in n or n=='HA': base['Hyaluronic Acid']+=v
        elif 'Collagen' in n: base['Collagen']+=v
        elif 'Chitosan' in n: base['Chitosan']+=v
        elif 'Cellulose' in n or 'CNF' in n or 'CNC' in n: base['Cellulose']+=v
        elif 'Hydroxyapatite' in n or 'TCP' in n: base['Hydroxyapatite']+=v
        else: base['Other']+=v
    diam,geom=parse_needle(row.get('Needle',''))
    base.update(needle_diameter=diam if diam else 400.0,needle_cylindrical=float(geom=='cylindrical'),needle_conical=float(geom=='conical'),num_components=len(comps),total_concentration=sum(c['concentration'] for c in comps))
    raw={}; vals=[]; byunit={}; names=[]
    for c in comps:
        name=re.sub(r'\s+',' ',c['name'].strip().lower()); unit=c['unit']; val=float(c['concentration']); names.append(name); vals.append(val)
        raw['material:'+name]=1.0;raw['conc:'+name+'|'+unit]=raw.get('conc:'+name+'|'+unit,0.0)+val;byunit.setdefault(unit,[]).append(val)
    for u,vs in byunit.items(): raw['unit_sum:'+u]=sum(vs);raw['unit_max:'+u]=max(vs);raw['unit_count:'+u]=len(vs)
    raw.update(n_components=len(comps),conc_sum_all=sum(vals) if vals else 0.,conc_max_all=max(vals) if vals else 0.,conc_min_all=min(vals) if vals else 0.,conc_mean_all=float(np.mean(vals)) if vals else 0.,conc_std_all=float(np.std(vals)) if vals else 0.)
    for i in range(len(comps)):
        for j in range(i+1,len(comps)):
            a=names[i];b=names[j];pair='|'.join(sorted([a,b]));raw['pair:'+pair]=1.;raw['pairconc:'+pair]=comps[i]['concentration']*comps[j]['concentration']
    raw['needle_diameter_um']=diam if diam is not None else -1;raw['needle_diameter_missing']=float(diam is None);raw['needle_cyl']=float('cylindrical' in str(row.get('Needle','')).lower());raw['needle_conical']=float('conical' in str(row.get('Needle','')).lower())
    gm=re.search(r'(\d+)\s*gauge',str(row.get('Needle','')),re.I);raw['needle_gauge']=int(gm.group(1)) if gm else -1
    cell=str(row.get('Cells (e6/ml)',''));cm=re.search(r'([0-9]+(?:\.[0-9]+)?)',cell);raw['cells_e6_ml']=float(cm.group(1)) if cm else 0.;raw['cells_missing']=float(cm is None)
    note=str(row.get('Additional notes','')).lower()
    for kw in KEYWORDS: raw['note:'+kw]=float(kw in note)
    raw['notes_length']=len(note);raw['notes_numeric_count']=len(re.findall(r'\d+(?:\.\d+)?',note))
    return base,raw

class EfficientMix2Print:
    def __init__(self):
        df=pd.read_csv(DATA); rows=[features(r) for _,r in df.iterrows()]
        self.base_columns=list(rows[0][0].keys()); self.Xb=np.asarray([[x[0][k] for k in self.base_columns] for x in rows],dtype=float)
        self.vec=DictVectorizer(sparse=False); self.Xr=self.vec.fit_transform([x[1] for x in rows])
        self.models=[]; Y=df[['pressure','temperature','speed']].to_numpy(float)
        for j,w in enumerate([.2,.4,.6]):
            et=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=.9,random_state=42,n_jobs=-1).fit(self.Xb,Y[:,j])
            h=HistGradientBoostingRegressor(max_iter=120,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=10,l2_regularization=2,random_state=42).fit(self.Xr,Y[:,j])
            log_et=None
            if j==0: log_et=ExtraTreesRegressor(n_estimators=350,min_samples_leaf=2,max_features=.9,random_state=42,n_jobs=-1).fit(self.Xb,np.log1p(Y[:,0]))
            self.models.append((et,h,w,log_et))
        self.n_train=len(df)
    def predict(self, payload):
        comps=payload.get('components',[])
        if not isinstance(comps,list) or not 1<=len(comps)<=12: raise ValueError('Enter between 1 and 12 formulation components.')
        parts=[]
        for c in comps:
            name=str(c.get('material','')).strip(); val=float(c.get('concentration',0));unit=str(c.get('unit','wt%')).strip()
            if not name or not np.isfinite(val) or val<=0: raise ValueError('Each material needs a positive numeric concentration.')
            parts.append(f'{name} [{val:g} {unit}]')
        row={'Components':' '.join(parts),'Needle':str(payload.get('needle','')),'Cells (e6/ml)':str(payload.get('cells','')),'Additional notes':str(payload.get('notes',''))}
        b,r=features(row); xb=np.asarray([[b[k] for k in self.base_columns]],dtype=float); xr=self.vec.transform([r])
        pred=[]
        for j,(et,h,w,log_et) in enumerate(self.models):
            p=(1-w)*float(et.predict(xb)[0])+w*float(h.predict(xr)[0])
            if j==0:
                pl=float(np.expm1(log_et.predict(xb)[0]));p=.8*p+.2*pl
            pred.append(p)
        return {'prediction':{'pressure':pred[0],'temperature':pred[1],'speed':pred[2]},'model':'Pressure-corrected hybrid: ExtraTrees + HistGradientBoosting','training_records':self.n_train,'features':'15 engineered baseline descriptors + unit-aware material identity, pairwise interactions, needle, cell-density and note indicators'}

MODEL=EfficientMix2Print()

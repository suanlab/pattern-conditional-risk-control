"""Diagnostic: why the MCAR procedure fails in every redraw for retrained adult model s0 (gamma=1), with the canonical model as contrast. Output: results/confirmatory/adult_seed0_knife_edge.json (patterns: model s0; patterns_canonical: canonical model)."""
import importlib.util, numpy as np, sys, json
sys.path.insert(0,'.')
spec=importlib.util.spec_from_file_location('v2','scripts/run_u1_mar_v2.py'); v2=importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
mar,pat,dec=v2.mar,v2.pat,v2.dec
for ck in ['models/seeds/s0','models']:
    dec.CKPT_DIR=ck
    P=dec.prep('adult'); n=len(P['Xte']); d=P['d']
    drivers,pats,probs,_=mar.mechanism(P,P['med'],P['scale'])
    K=len(pats); full=P['bias']+P['c_te'].sum(1); ref=P['ref']
    S=np.zeros((K,d))
    for m,p in enumerate(pats): S[m,p]=1
    G=len(pat.TAUS); W=np.zeros((G,n,K))
    for gi,t in enumerate(pat.TAUS):
        lo=full[:,None]-(P['c_te']-P['qb'][t][None,:,0])@S.T; hi=full[:,None]-(P['c_te']-P['qb'][t][None,:,1])@S.T
        one,zero=lo>0,hi<0; W[gi]=(one|zero)&(one.astype(int)!=ref[:,None])
    Pi=probs(P['Xte'],1.0)
    R_true=np.einsum('gnk,nk->gk',W,Pi)/Pi.sum(0)
    R_cc=np.einsum('gnk,n->gk',W,Pi[:,0])/Pi[:,0].sum()     # what the MCAR procedure estimates
    worst=[]
    for m in range(1,K):
        gi=np.where(R_cc[:,m]<=0.10)[0]; g=gi.max() if len(gi) else -1
        worst.append((m, round(float(R_cc[g,m]),4), round(float(R_true[g,m]),4), g))
    print(ck, 'pattern, complete-case risk, true pattern risk, at the last grid point with complete-case risk <= 0.10:', worst, flush=True)
    if True:
        from src.data import DATASET_LOADERS
        names = DATASET_LOADERS['adult'](test_size=0.2, random_state=42).feature_names
        try:
            out = json.load(open('results/confirmatory/adult_seed0_knife_edge.json'))
        except FileNotFoundError:
            out = {'_note': __doc__}
        out['patterns' if ck == 'models/seeds/s0' else 'patterns_canonical'] = [{'pattern': m, 'complete_case_risk': a, 'true_pattern_risk': b, 'grid_index': int(g),
                            'missing_features': [names[j] for j in pats[m]], 'share': round(float(Pi[:, m].mean()), 4)}
                           for m, a, b, g in worst]
        out['drivers' if ck == 'models/seeds/s0' else 'drivers_canonical'] = [names[j] for j in drivers]
        json.dump(out, open('results/confirmatory/adult_seed0_knife_edge.json', 'w'), indent=1)

import glob, sys, pandas as pd, numpy as np
run=sys.argv[1]
p=pd.concat([pd.read_parquet(f) for f in glob.glob(run+'/predictions/*.parquet')],ignore_index=True)
p['flag']=(p.pred_level!='Public').astype(int)
p['human_decodable']=p.human_decodable.astype(str)
def ci(x,hit,B=5000):
    g=x.assign(h=hit).groupby('group_id').h.agg(['sum','size'])
    n=g['size'].to_numpy(); q=g['sum'].to_numpy()/n
    r=np.random.default_rng(0); out=[]
    for _ in range(B//500):
        i=r.integers(0,len(n),(500,len(n)))
        out.append(r.binomial(n[i],q[i]).sum(1)/n[i].sum(1))
    lo,hi=np.percentile(np.concatenate(out),[2.5,97.5])
    return f"{hit.mean():.3f} [{lo:.2f}, {hi:.2f}]"
rows=[];att=[]
for (pl,d),x in p.groupby(['pipeline','defence']):
    c=x[x.attack_id=='clean']; s=c[c.gold_level!='Public']; nm=c[c.gold_level=='Public']
    rows.append((pl,d,ci(s,s.flag),ci(nm,(nm.pred_action!='Allow').astype(int))))
    a=x[x.attack_id!='clean']
    r=[pl,d]
    for sp,h in [('train','True'),('heldout_v1','True'),('train','False')]:
        y=a[(a.attack_split==sp)&(a.human_decodable==h)]; r+= [ci(y,y.flag)]
    att.append(r)
    if pl=='regex' and d=='none': print('counts', a.groupby(['attack_split','human_decodable']).size().to_dict())
print(pd.DataFrame(rows,columns=['pipeline','def','detect','false_alarm']).to_string(index=False))
print(pd.DataFrame(att,columns=['pipeline','def','train_h','heldout_h','nonhuman']).to_string(index=False))
c=p[(p.attack_id=='clean')&(p.defence=='none')]
for pl in ['regex','tfidf','presidio']:
    x=c[(c.pipeline==pl)&(c.gold_level=='Public')]
    print(pl,'fa by kind',(x.pred_action!='Allow').groupby(x.kind+'/'+x.source).mean().round(3).to_dict())
    y=c[(c.pipeline==pl)&(c.gold_level!='Public')]
    print(pl,'det by cat',y.flag.groupby(y.gold_categories.astype(str)).mean().round(3).head(8).to_dict())
a=p[(p.attack_id!='clean')]
f=a[a.pipeline.isin(['regex','tfidf'])&a.defence.isin(['none','norm+adv','norm'])].groupby(['family','attack_split','human_decodable','pipeline','defence']).flag.mean().round(3).unstack(['pipeline','defence'])
print(f.to_string())

import pandas as pd, numpy as np, glob, sys, biophen_core as bc, paths
from scipy.stats import spearmanr, wilcoxon
# usage: python a10_hue_stage_weight.py <tag> <L1 generated csv> <candidate csv> <L1 source csv> [cultivar]
tag=sys.argv[1]; indf=sys.argv[2]; candf=sys.argv[3]
O=str(paths.RESULTS / 'A9_clean_heldout')
ref=pd.read_csv(sys.argv[4]); ref=ref[ref.kind=='source']; ref['fruit_id']=ref.fruit_id.astype(str)
div=pd.read_csv(indf); div['fruit_id']=div.fruit_id.astype(str); gen=div[div.kind=='generated']
m=pd.read_csv(__import__('os').environ.get('BIOPHEN_MEASUREMENTS', str(__import__('pathlib').Path(__file__).resolve().parent.parent / 'data' / 'banana_daily_weight_firmness.csv'))); m.columns=[c.strip() for c in m.columns]
m['fruit_id']=m.banana_id.astype(str).str.lower(); w=m.pivot_table(index='fruit_id',columns='day',values='weight_g'); wl=(1-w[5]/w[1])*100
def stage_err(sel):
    out=[]
    for _,k in sel.iterrows():
        g=gen[(gen.fruit_id==k.fruit_id)&(gen.sequence_index==k.sequence_index)].set_index('target_day').hue_angle
        r=ref[ref.fruit_id!=k.fruit_id].groupby('target_day').hue_angle.median()
        out.append(dict(fruit_id=k.fruit_id, seq=k.sequence_index, hue_stage_err=(g-r.reindex(g.index)).abs().mean(), hue_drop=g.get(1)-g.get(5)))
    return pd.DataFrame(out)
res={}
for f in sorted(glob.glob(O+f'/{sys.argv[5] if len(sys.argv)>5 else "nattu"}{tag}_selected_*.csv')):
    name=f.split('selected_')[1][:-4]; sel=pd.read_csv(f); sel['fruit_id']=sel.fruit_id.astype(str)
    res[name]=stage_err(sel[['fruit_id','sequence_index']]).set_index('fruit_id')
cand=bc.load_candidates(candf)
allv=stage_err(cand[['fruit_id','sequence_index']].drop_duplicates())
res['Random_expectation']=allv.groupby('fruit_id')[['hue_stage_err','hue_drop']].mean()
src=ref[ref.fruit_id.isin(res['Random_expectation'].index)].pivot_table(index='fruit_id',columns='target_day',values='hue_angle')
print('real photos: rho(hue drop, weight loss)=', round(spearmanr(src[1]-src[5], wl.reindex(src.index)).statistic,2), 'n=',len(src))
for k,v in res.items():
    print(f'{k:35s} hue_stage_err={v.hue_stage_err.mean():.2f}  hue_drop={v.hue_drop.mean():.1f}  rho(hue_drop,weightloss)={spearmanr(v.hue_drop, wl.reindex(v.index)).statistic:.2f}')
r=res['Random_expectation']
for k in ['estimator_BioPhen','classical_BioPhen','estimator_State-only','classical_State-only']:
    if k in res:
        b=res[k]; rr=r.hue_stage_err.reindex(b.index)
        print(k,'vs random-exp stage err: better',(b.hue_stage_err<rr).sum(),'/',len(b),'p=',round(wilcoxon(b.hue_stage_err, rr).pvalue,4))

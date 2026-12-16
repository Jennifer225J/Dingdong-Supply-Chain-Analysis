from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
DATA = ROOT / 'data'
SKUS = [834,129,580,638,600,4,267,757,379,517]
KEY = ['city_id','store_id','product_id']
H = 16
# All targets and forecasts use 06:00–22:00 normalized sales only.

def read_selected(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    parts = []
    sales, status = [], []
    cols = KEY + ['dt','hours_sale','hours_stock_status','stock_hour6_22_cnt']
    for batch in pf.iter_batches(batch_size=100000, columns=cols):
        d = batch.to_pandas()
        d = d[d.product_id.isin(SKUS)]
        if d.empty:
            continue
        y = np.stack(d.hours_sale.to_numpy()).astype('float64')
        z = np.stack(d.hours_stock_status.to_numpy())
        if y.shape[1] != 24 or z.shape[1] != 24:
            raise ValueError('小时数组长度异常')
        if not np.isfinite(y).all() or (y < 0).any() or not np.isin(z,[0,1]).all():
            raise ValueError('小时销量或状态异常')
        if not np.array_equal(z[:,6:22].sum(axis=1), d.stock_hour6_22_cnt.to_numpy()):
            raise ValueError('缺货小时不一致')
        p = d[KEY+['dt']].copy()
        p['dt'] = pd.to_datetime(p.dt,errors='raise').dt.normalize()
        parts.append(p)
        sales.append(y[:,6:22]); status.append(z[:,6:22].astype(bool))
    if not parts:
        raise ValueError(f'没有目标商品: {path}')
    d = pd.concat(parts,ignore_index=True)
    y = np.concatenate(sales); z = np.concatenate(status)
    if d.isna().any().any() or d.duplicated(KEY+['dt']).any():
        raise ValueError('主键缺失或重复')
    pairs = d[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(d.dt.unique()))
    if len(dates) != (dates[-1]-dates[0]).days+1 or len(d) != len(pairs)*len(dates):
        raise ValueError('日期或组合覆盖不完整')
    order = d.sort_values(KEY+['dt']).index.to_numpy()
    print(f'{path.name}: {len(d):,} rows, {len(pairs):,} pairs, {len(dates)} days',flush=True)
    return pairs, dates, y[order].reshape(len(pairs),len(dates),H), z[order].reshape(len(pairs),len(dates),H)


def mean_support(y, avail, axis, minimum):
    n = avail.sum(axis=axis)
    s = np.where(avail,y,0).sum(axis=axis)
    return np.divide(s,n,out=np.full(s.shape,np.nan),where=n>=minimum)


def profiles(y,z,dates,products):
    """Historical references: pair weekday/hour >=3; pair hour >=5;
    SKU weekday/hour >=10; SKU hour >=20. Only available observations."""
    avail = ~z
    weekdays = np.asarray(dates.dayofweek)
    pair_hour = mean_support(y,avail,1,5)
    p_week = np.stack([mean_support(y[:,weekdays==w],avail[:,weekdays==w],1,3) for w in range(7)],axis=1)
    sku_hour = np.full_like(pair_hour,np.nan)
    sku_week = np.full_like(p_week,np.nan)
    for sku in np.unique(products):
        idx = np.flatnonzero(products==sku)
        a,b = y[idx],avail[idx]
        sku_hour[idx] = mean_support(a,b,(0,1),20)
        for w in range(7):
            sku_week[idx,w] = mean_support(a[:,weekdays==w],b[:,weekdays==w],(0,1),10)
    refs = [p_week,np.broadcast_to(pair_hour[:,None,:],p_week.shape),sku_week,np.broadcast_to(sku_hour[:,None,:],p_week.shape)]
    value = np.full_like(p_week,np.nan)
    level = np.zeros(p_week.shape,dtype=np.uint8)
    for k,r in enumerate(refs,1):
        use = np.isnan(value)&np.isfinite(r)
        value[use] = r[use]; level[use] = k
    simple = np.where(np.isfinite(pair_hour),pair_hour,sku_hour)
    return value,level,simple


def correct(y,z,dates,ref,level):
    weekdays = np.asarray(dates.dayofweek)
    r = ref[:,weekdays,:]; l = level[:,weekdays,:]
    supported = z & np.isfinite(r)
    corrected = np.where(supported,np.maximum(y,r),y)
    levels = np.where(z,l,0)
    return corrected,supported,levels


def scores(df,group,methods):
    rows=[]
    for label,g in [('ALL',df)]+[(str(k),v) for k,v in df.groupby(group)]:
        actual=g.actual.to_numpy(float)
        for m in methods:
            pred=g[m].to_numpy(float)
            valid=np.isfinite(actual)&np.isfinite(pred)
            a,p=actual[valid],pred[valid]
            den=a.sum(); err=p-a
            rows.append({'product_id':label,'method':m,'n':len(a),'actual_sum':den,'pred_sum':p.sum(),
                         'abs_error_sum':np.abs(err).sum(),'signed_error_sum':err.sum(),
                         'MAE':np.abs(err).mean() if len(a) else np.nan,
                         'WAPE':np.abs(err).sum()/den if den>0 else np.nan,
                         'Bias':err.sum()/den if den>0 else np.nan})
    return pd.DataFrame(rows)


def compute(pairs,dates,y,z,ed,ey,ez):
    products=pairs.product_id.to_numpy()
    if len(dates)!=90 or len(ed)!=7 or dates[-1]+pd.Timedelta(days=1)!=ed[0]:
        raise ValueError('预期90天训练与连续7天评估，请核实日期')
    # Experiment A: last 14 training days; fixed reference from first 76.
    cut=len(dates)-14
    ref,lev,simple=profiles(y[:,:cut],z[:,:cut],dates[:cut],products)
    a=y[:,cut:]; b=z[:,cut:]; vd=dates[cut:]
    # Eligible = all 16 hours originally available, all six masked references supported for both methods.
    rw=ref[:,np.asarray(vd.dayofweek),10:16]
    rs=np.broadcast_to(simple[:,None,10:16],rw.shape)
    eligible=(~b).all(axis=2)&np.isfinite(rw).all(axis=2)&np.isfinite(rs).all(axis=2)
    i,j=np.where(eligible)
    mask_detail=pairs.iloc[i].reset_index(drop=True).copy()
    mask_detail['dt']=vd[j]
    mask_detail['actual']=a[i,j,10:16].sum(axis=1)
    mask_detail['M0_zero']=0.0
    mask_detail['M1_hour_mean']=rs[i,j].sum(axis=1)
    mask_detail['M2_weekday_hour']=rw[i,j].sum(axis=1)
    mask_metrics=scores(mask_detail,'product_id',['M0_zero','M1_hour_mean','M2_weekday_hour'])
    # Experiment B: fixed origin; all 90 historical days used to estimate missing demand.
    ref,lev,_=profiles(y,z,dates,products)
    c,supported,levels=correct(y,z,dates,ref,lev)
    obs=y.sum(axis=2); adj=c.sum(axis=2)
    ps=pairs.copy()
    ps['observed_sales']=obs.sum(axis=1)
    ps['estimated_demand']=adj.sum(axis=1)
    ps['estimated_increment']=ps.estimated_demand-ps.observed_sales
    ps['stockout_hours']=z.sum(axis=(1,2))
    ps['observed_hours']=len(dates)*H
    ps['supported_stockout_hours']=supported.sum(axis=(1,2))
    ps['unresolved_stockout_hours']=ps.stockout_hours-ps.supported_stockout_hours
    for k in range(1,5): ps[f'level{k}_hours']=(levels==k).sum(axis=(1,2))
    ps['fully_available_days']=(~z).all(axis=2).sum(axis=1)
    cols=['observed_sales','estimated_demand','estimated_increment','stockout_hours','observed_hours','supported_stockout_hours','unresolved_stockout_hours','level1_hours','level2_hours','level3_hours','level4_hours','fully_available_days']
    ss=ps.groupby('product_id',as_index=False)[cols].sum()
    for t in [ps,ss]:
        t['stockout_rate']=t.stockout_hours/t.observed_hours
        t['uplift']=t.estimated_increment/t.observed_sales.where(t.observed_sales>0)
        t['reference_coverage']=t.supported_stockout_hours/t.stockout_hours.where(t.stockout_hours>0)
    ss['pair_count']=ps.groupby('product_id').size().reindex(ss.product_id).to_numpy()
    # 7-day fixed-origin forecasts; no eval sales, stock status, or future weather used as inputs.
    m1=np.broadcast_to(obs[:,-7:].mean(axis=1)[:,None],(len(pairs),len(ed)))
    m2=np.empty_like(m1); m3=np.empty_like(m1)
    for j,w in enumerate(ed.dayofweek):
        ix=np.flatnonzero(dates.dayofweek==w)[-4:]
        m2[:,j]=obs[:,ix].mean(axis=1)
        m3[:,j]=adj[:,ix].mean(axis=1)
    n=len(ed)
    f=pairs.loc[pairs.index.repeat(n)].reset_index(drop=True)
    f['dt']=np.tile(ed,len(pairs))
    f['actual']=ey.sum(axis=2).ravel()
    f['eval_stockout_hours']=ez.sum(axis=2).ravel()
    f['eligible']=(f.eval_stockout_hours==0).astype(int)
    for name,v in [('M1_last7',m1),('M2_same_weekday',m2),('M3_corrected_weekday',m3)]: f[name]=v.ravel()
    ev=f[f.eligible.eq(1)].copy()
    fm=scores(ev,'product_id',['M1_last7','M2_same_weekday','M3_corrected_weekday'])
    coverage=f.groupby('product_id',as_index=False).agg(eval_rows=('eligible','size'),eligible_rows=('eligible','sum'))
    coverage['coverage']=coverage.eligible_rows/coverage.eval_rows
    # Same scale, additive SKU summary from pair estimates.
    print(f'人工遮蔽有效样本 {len(mask_detail):,} / {int((~b).all(axis=2).sum()):,} 个全天可用商品日',flush=True)
    print(f'评估集可验证商品日 {len(ev):,} / {len(f):,}',flush=True)
    return ps,ss,mask_detail,mask_metrics,f,fm,coverage,int((~b).all(axis=2).sum())


def main():
    OUT.mkdir(exist_ok=True)
    source=pd.read_excel(OUT/'abc_xyz_analysis.xlsx',sheet_name='SKU分类')
    source=source[source.product_id.isin(SKUS)].copy()
    assert len(source)==len(SKUS) and source.product_id.nunique()==len(SKUS)
    p,d,y,z=read_selected(DATA/'train.parquet')
    ep,ed,ey,ez=read_selected(DATA/'eval.parquet')
    if not p.equals(ep): raise ValueError('训练与评估门店商品组合不一致')
    assert len(p)*len(d)==int(source.records.sum())
    ps,ss,md,mm,f,fm,coverage,mask_candidates=compute(p,d,y,z,ed,ey,ez)
    ss=ss.merge(source[['product_id','abc_xyz','records','stockout_hours','sales_rank','cv']].rename(columns={'stockout_hours':'previous_stockout_hours'}),on='product_id',validate='one_to_one')
    assert ss.stockout_hours.eq(ss.previous_stockout_hours).all()
    assert np.array_equal(ss.pair_count*len(d),ss.records)
    assert np.allclose(ss.estimated_demand,ss.observed_sales+ss.estimated_increment)
    ss=ss.sort_values('estimated_increment',ascending=False)
    audit=pd.DataFrame({'指标':['SKU数量','训练组合数','训练记录数','评估记录数','训练开始','训练结束','遮蔽参考结束','遮蔽验证开始','评估开始','评估结束','真实缺货小时','参考支持缺货小时','无参考缺货小时','遮蔽候选商品日','遮蔽有效商品日','评估可用商品日','训练缺货小时跨阶段核对','销量口径','预测方式'],
    '数值':[len(SKUS),len(p),len(p)*len(d),len(f),str(d[0].date()),str(d[-1].date()),str(d[-15].date()),str(d[-14].date()),str(ed[0].date()),str(ed[-1].date()),int(z.sum()),int(ps.supported_stockout_hours.sum()),int(ps.unresolved_stockout_hours.sum()),mask_candidates,len(md),int(f.eligible.sum()),'通过','06:00–22:00归一化销量；与之前24小时日销量不可直接相比','固定起点7天预测，仅全16小时未缺货日计算误差']})
    tables={'核验':audit,'SKU需求修正':ss,'门店SKU需求修正':ps,'遮蔽实验指标':mm,'遮蔽实验明细':md,'预测指标':fm,'预测明细':f,'评估覆盖率':coverage}
    with pd.ExcelWriter(OUT/'demand_forecast_analysis.xlsx',engine='openpyxl') as writer:
        for name,t in tables.items(): t.to_excel(writer,sheet_name=name,index=False)
    for name,t in {'demand_sku':ss,'demand_store_sku':ps,'mask_metrics':mm,'forecast_metrics':fm,'forecast_detail':f,'forecast_coverage':coverage}.items():
        t.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(audit.to_string(index=False)); print(mm[mm.product_id=='ALL'].to_string(index=False)); print(fm[fm.product_id=='ALL'].to_string(index=False))
    print('完成:',OUT/'demand_forecast_analysis.xlsx')

if __name__=='__main__': 
    main()

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
HOURS = 16
ABC_A, ABC_B = 0.80, 0.95
XYZ_X, XYZ_Y = 0.50, 1.00
PARETO = 0.80

def classify_abc(t):
    t = t.sort_values(['total_sales', 'product_id'], ascending=[False, True]).reset_index(drop=True).copy()
    total = t['total_sales'].sum()
    if total <= 0:
        raise ValueError('总销量必须大于0')
    t['sales_rank'] = np.arange(1, len(t) + 1)
    t['sales_share'] = t['total_sales'] / total
    t['cum_sales_share'] = t['sales_share'].cumsum()
    before = t['cum_sales_share'].shift(fill_value=0)
    # 跨过80%或95%的商品归入前一类别
    t['abc'] = np.select([before < ABC_A, before < ABC_B], ['A', 'B'], default='C')
    return t


def classify(daily):
    t = daily.groupby('product_id', as_index=False).agg(
        total_sales=('daily_sales', 'sum'),
        date_count=('dt', 'nunique'),
        avg_daily_sales=('daily_sales', 'mean'),
        std_daily_sales=('daily_sales', lambda x: x.std(ddof=0)),
        records=('records', 'sum'),
        stockout_hours=('stockout_hours', 'sum'),
        stockout_days=('stockout_days', 'sum'),
        full_stockout_days=('full_stockout_days', 'sum'),
    )
    t['cv'] = t['std_daily_sales'] / t['avg_daily_sales'].where(t['avg_daily_sales'] > 0)
    t['xyz'] = np.select([t['cv'].le(XYZ_X), t['cv'].le(XYZ_Y), t['cv'].gt(XYZ_Y)], ['X','Y','Z'], default='U')
    t['stockout_rate'] = t['stockout_hours'] / (t['records'] * HOURS)
    t['stockout_day_rate'] = t['stockout_days'] / t['records']
    t = classify_abc(t)
    t = t.sort_values(['stockout_hours', 'product_id'], ascending=[False, True]).reset_index(drop=True)
    t['stockout_rank'] = np.arange(1, len(t)+1)
    total = t['stockout_hours'].sum()
    if total > 0:
        t['stockout_share'] = t['stockout_hours'] / total
        t['cum_stockout_share'] = t['stockout_share'].cumsum()
        t['pareto_focus'] = t['cum_stockout_share'].shift(fill_value=0).lt(PARETO).astype(int)
    else:
        t['stockout_share'] = t['cum_stockout_share'] = 0.0
        t['pareto_focus'] = 0
    t['abc_xyz'] = t['abc'] + t['xyz']
    t['review_group'] = np.select(
        [t['abc'].eq('A') & t['pareto_focus'].eq(1), t['pareto_focus'].eq(1), t['abc'].eq('A')],
        ['A类且重点缺货', '其他重点缺货', 'A类非重点缺货'], default='常规监测')
    return t


def summarize(t, keys):
    s = t.groupby(keys, as_index=False).agg(
        sku_count=('product_id', 'size'), total_sales=('total_sales', 'sum'),
        records=('records','sum'), stockout_hours=('stockout_hours','sum'),
        focus_count=('pareto_focus','sum'))
    s['sku_share'] = s['sku_count'] / len(t)
    s['sales_share'] = s['total_sales'] / t['total_sales'].sum()
    total_oos = t['stockout_hours'].sum()
    s['stockout_share'] = s['stockout_hours'] / total_oos if total_oos else 0.0
    s['stockout_rate'] = s['stockout_hours'] / (s['records']*HOURS)
    return s


def main():
    import pyarrow.parquet as pq
    OUT.mkdir(exist_ok=True)
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    parts = []
    n = 0
    for batch in pf.iter_batches(batch_size=100000, columns=['product_id','dt','sale_amount','stock_hour6_22_cnt']):
        d = batch.to_pandas()
        d['dt'] = pd.to_datetime(d['dt'], errors='raise').dt.normalize()
        if d.isna().any().any():
            raise ValueError('分析字段有缺失，请先检查数据')
        if (~np.isfinite(d['sale_amount'])).any() or d['sale_amount'].lt(0).any():
            raise ValueError('销量异常')
        if (~d['stock_hour6_22_cnt'].between(0,HOURS)).any() or (d['stock_hour6_22_cnt'] % 1 != 0).any():
            raise ValueError('缺货小时异常')
        d['stockout_day'] = d['stock_hour6_22_cnt'].gt(0).astype(int)
        d['full_stockout_day'] = d['stock_hour6_22_cnt'].eq(HOURS).astype(int)
        parts.append(d.groupby(['product_id','dt'],as_index=False).agg(
            daily_sales=('sale_amount','sum'),records=('sale_amount','size'),
            stockout_hours=('stock_hour6_22_cnt','sum'),stockout_days=('stockout_day','sum'),
            full_stockout_days=('full_stockout_day','sum')))
        n += len(d)
        print(f'已处理 {n:,} / {pf.metadata.num_rows:,}')
    daily = pd.concat(parts,ignore_index=True).groupby(['product_id','dt'],as_index=False).sum()
    date_count = daily['dt'].nunique()
    if (daily.groupby('product_id')['dt'].nunique() != date_count).any():
        raise ValueError('部分SKU日期缺失，需明确缺失与零销量口径后再分类')
    assert daily['records'].sum() == n == pf.metadata.num_rows
    t = classify(daily)
    assert t['records'].sum() == n
    assert t['stockout_hours'].sum() == daily['stockout_hours'].sum()
    assert np.isclose(t['total_sales'].sum(), daily['daily_sales'].sum())
    # 用上阶段的实际SKU结果独立核验（若存在）
    previous = OUT / 'stockout_diagnosis.xlsx'
    check = '未找到上一阶段Excel，未执行跨阶段核对'
    if previous.exists():
        p = pd.read_excel(previous, sheet_name='SKU帕累托')
        m = t.merge(p[['product_id','all_records','all_sales','all_stockout_hours']], on='product_id', how='outer', validate='one_to_one', indicator=True)
        assert m['_merge'].eq('both').all()
        assert m['records'].eq(m['all_records']).all()
        assert m['stockout_hours'].eq(m['all_stockout_hours']).all()
        assert np.allclose(m['total_sales'],m['all_sales'],rtol=1e-7,atol=1e-5)
        check = '通过：逐SKU记录数、销量及缺货小时与上一阶段一致'
    abc = summarize(t,['abc'])
    xyz = summarize(t,['xyz'])
    matrix = summarize(t,['abc','xyz','abc_xyz'])
    review = summarize(t,['review_group'])
    focus = t[t['pareto_focus'].eq(1)].copy()
    audit = pd.DataFrame({'指标':['记录数','SKU数量','日期数','SKU日汇总行数','归一化总销量','缺货小时数','整体缺货率','重点缺货SKU数量','重点缺货贡献率','A类且重点缺货SKU数','跨阶段核对','ABC阈值','XYZ阈值','XYZ口径'],
                          '数值':[n,len(t),date_count,len(daily),t['total_sales'].sum(),t['stockout_hours'].sum(),t['stockout_hours'].sum()/(n*HOURS),len(focus),focus['stockout_share'].sum(),int((focus['abc']=='A').sum()),check,'80% / 95%，跨界SKU归前类','0.5 / 1.0；均值为0归U','跨门店汇总日观测销量CV，ddof=0']})
    tables = {'核验':audit,'SKU分类':t,'ABC汇总':abc,'XYZ汇总':xyz,'九宫格汇总':matrix,'管理分组汇总':review,'重点复核':focus,'SKU日序列':daily}
    with pd.ExcelWriter(OUT / 'abc_xyz_analysis.xlsx',engine='openpyxl') as writer:
        for name, frame in tables.items():
            frame.to_excel(writer,sheet_name=name,index=False)
    for name, frame in {'abc_xyz_sku':t,'abc_xyz_matrix':matrix,'abc_xyz_focus':focus,'sku_daily_sales':daily}.items():
        frame.to_csv(OUT / f'{name}.csv',index=False,encoding='utf-8-sig')
    print(audit.to_string(index=False))
    print(abc.to_string(index=False))
    print('完成：', OUT / 'abc_xyz_analysis.xlsx')

if __name__ == '__main__':
    main()

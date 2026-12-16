"""Step 08: build review queues from the actual Step 06/07 workbooks.
No inventory or purchasing parameters are imputed. Run from any directory.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

METHODS = ['M1_last7', 'M2_same_weekday', 'M3_corrected_weekday']
KEY = ['city_id', 'store_id', 'product_id']


def check(condition, message):
    if not bool(condition):
        raise ValueError(message)


def with_row(df, name):
    return df.assign(**{name: np.arange(2, len(df) + 2)})


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    abc_file = output / 'abc_xyz_analysis.xlsx'
    demand_file = output / 'demand_forecast_analysis.xlsx'
    abc = with_row(pd.read_excel(abc_file, sheet_name='SKU分类'), 'abc_excel_row')
    sku = with_row(pd.read_excel(demand_file, sheet_name='SKU需求修正'), 'demand_excel_row')
    pair = with_row(pd.read_excel(demand_file, sheet_name='门店SKU需求修正'), 'pair_excel_row')
    metrics = with_row(pd.read_excel(demand_file, sheet_name='预测指标'), 'metric_excel_row')
    detail = pd.read_excel(demand_file, sheet_name='预测明细')
    coverage = with_row(pd.read_excel(demand_file, sheet_name='评估覆盖率'), 'coverage_excel_row')
    detail['dt'] = pd.to_datetime(detail['dt'])
    check(abc.product_id.is_unique and sku.product_id.is_unique, 'SKU重复')
    check(not pair.duplicated(KEY).any(), '门店SKU重复')
    check(not detail.duplicated(KEY + ['dt']).any(), '预测明细重复')
    check(set(sku.product_id) == set(pair.product_id) == set(detail.product_id), '预测SKU集合不一致')
    check(set(sku.product_id).issubset(set(abc.product_id)), '分类缺失')
    check(set(map(tuple, pair[KEY].to_numpy())) == set(map(tuple, detail[KEY].drop_duplicates().to_numpy())), '预测组合不一致')
    check((detail.groupby(KEY).dt.nunique() == 7).all() and detail.dt.nunique() == 7, '预测日期覆盖不是7天')
    check(np.isfinite(detail[METHODS].to_numpy()).all() and (detail[METHODS] >= 0).all().all(), '预测值无效')
    check(np.allclose(pair.estimated_demand - pair.observed_sales, pair.estimated_increment), '需求增量不一致')
    check((pair.stockout_hours == pair[['level1_hours','level2_hours','level3_hours','level4_hours','unresolved_stockout_hours']].sum(axis=1)).all(), '参考等级计数不一致')
    sums = ['observed_sales','estimated_demand','estimated_increment','stockout_hours','observed_hours']
    check(np.allclose(pair.groupby('product_id')[sums].sum().sort_index(), sku.set_index('product_id')[sums].sort_index()), '门店与SKU汇总不一致')
    cmp = sku.merge(abc[['product_id','stockout_hours','records']], on='product_id', suffixes=('_demand','_abc'))
    check((cmp.stockout_hours_demand == cmp.stockout_hours_abc).all() and (cmp.records_demand == cmp.records_abc).all(), '跨阶段口径不一致')
    # 865种商品：沿用历史分类，不用评估集选择优先级。
    actions = {'A类且重点缺货':'优先复核需求计划及库存可用性', '其他重点缺货':'核查在售状态与潜在需求低估', 'A类非重点缺货':'维持供应保障并监测缺货', '常规监测':'常规监测及局部异常排查'}
    order = {'A类且重点缺货':1, '其他重点缺货':2, 'A类非重点缺货':3, '常规监测':4}
    check(set(abc.review_group).issubset(actions), '未知管理分组')
    abc['review_tier'] = abc.review_group.map(order)
    abc['action'] = abc.review_group.map(actions)
    abc['forecast_studied'] = abc.product_id.isin(sku.product_id).astype(int)
    abc = abc.sort_values(['review_tier','stockout_hours','product_id'], ascending=[True,False,True]).reset_index(drop=True)
    abc['rank_in_group'] = abc.groupby('review_group').cumcount() + 1
    group = abc.groupby(['review_tier','review_group'],as_index=False).agg(sku_count=('product_id','size'),total_sales=('total_sales','sum'),records=('records','sum'),stockout_hours=('stockout_hours','sum'),forecast_studied=('forecast_studied','sum'))
    group['sales_share'] = group.total_sales / group.total_sales.sum()
    group['stockout_share'] = group.stockout_hours / group.stockout_hours.sum()
    group['stockout_rate'] = group.stockout_hours / (group.records * 16)
    # 每种SKU三种模型的测试结果，仅供回顾，不选为已验证的上线模型。
    m = metrics.loc[metrics.product_id.astype(str) != 'ALL'].copy()
    m['product_id'] = pd.to_numeric(m.product_id).astype(int)
    check(not m.duplicated(['product_id','method']).any(), '模型评价重复')
    check(set(m.method) == set(METHODS), '模型方法不匹配')
    check(set(m.product_id) == set(sku.product_id) and (m.groupby('product_id').method.nunique()==3).all(), 'SKU模型评价缺失')
    # 用明细重算误差，核验每个SKU的评价指标。
    elig = detail.loc[detail.eligible == 1].copy()
    for method in METHODS:
        for product_id, d in elig.groupby('product_id'):
            r = m.loc[(m.product_id == product_id) & (m.method == method)].iloc[0]
            e = d[method] - d.actual
            check(int(r.n)==len(d) and np.isclose(r.actual_sum,d.actual.sum()) and np.isclose(r.abs_error_sum,e.abs().sum()) and np.isclose(r.signed_error_sum,e.sum()), '预测指标核验失败')
    # 统一M1作为候选基准；M2/M3是对照情景，不是置信上下限。
    wide = m.pivot(index='product_id',columns='method',values=['WAPE','Bias','metric_excel_row'])
    wide.columns = [f'{a}_{b}' for a,b in wide.columns]
    best = m.dropna(subset=['WAPE']).sort_values(['WAPE','method']).drop_duplicates('product_id')[['product_id','method','WAPE']].rename(columns={'method':'test_best_method','WAPE':'test_best_WAPE'})
    sku_plan = sku.merge(abc[['product_id','review_group','review_tier','abc_excel_row']],on='product_id',validate='one_to_one').merge(coverage,on='product_id',validate='one_to_one').merge(wide.reset_index(),on='product_id',validate='one_to_one').merge(best,on='product_id',how='left',validate='one_to_one')
    sku_plan['baseline_method'] = METHODS[0]
    sku_plan['M3_vs_M2_WAPE_change_pp'] = 100*(sku_plan.WAPE_M3_corrected_weekday-sku_plan.WAPE_M2_same_weekday)
    sku_plan['cross_store_share'] = (sku_plan.level3_hours+sku_plan.level4_hours)/sku_plan.stockout_hours.replace(0,np.nan)
    sku_plan['action'] = sku_plan.review_group.map(actions)
    sku_plan['increment_rank'] = sku_plan.estimated_increment.rank(method='first',ascending=False).astype(int)
    sku_plan = sku_plan.sort_values('increment_rank')
    # 门店SKU：三个彼此独立的排查队列，避免任意加权风险分数。
    week = detail.groupby(KEY,as_index=False)[METHODS].sum().rename(columns={x:'week_'+x for x in METHODS})
    n = detail.groupby(KEY,as_index=False).agg(eval_days=('dt','size'),eligible_eval_days=('eligible','sum'))
    pair = pair.merge(abc[['product_id','abc_xyz','review_group','review_tier']],on='product_id',validate='many_to_one').merge(week,on=KEY,validate='one_to_one').merge(n,on=KEY,validate='one_to_one')
    pair['history_days'] = pair.observed_hours/16
    pair['observed_daily'] = pair.observed_sales/pair.history_days
    pair['estimated_daily'] = pair.estimated_demand/pair.history_days
    pair['cross_store_share'] = (pair.level3_hours+pair.level4_hours)/pair.stockout_hours.replace(0,np.nan)
    pair['cross_store_used'] = ((pair.level3_hours+pair.level4_hours)>0).astype(int)
    pair['no_full_available_day'] = (pair.fully_available_days==0).astype(int)
    pair['reference_review'] = ((pair.cross_store_used==1)|(pair.no_full_available_day==1)|(pair.unresolved_stockout_hours>0)).astype(int)
    pair['week_M3_minus_M2'] = pair.week_M3_corrected_weekday-pair.week_M2_same_weekday
    pair['eval_coverage'] = pair.eligible_eval_days/pair.eval_days
    pair['action'] = np.where(pair.reference_review==1,'优先核实在售及参考适用性；不直接提高采购量', '结合需求计划及库存位置复核')
    pair = pair.sort_values(['estimated_increment','city_id','store_id','product_id'],ascending=[False,True,True,True]).reset_index(drop=True)
    pair['increment_rank'] = pair.index+1
    pair['stockout_rank'] = pair.stockout_hours.rank(method='min',ascending=False).astype(int)
    impact = pair.head(100).copy()
    severity = pair.sort_values(['stockout_hours','city_id','store_id','product_id'],ascending=[False,True,True,True]).head(100).copy()
    uncertain = pair.loc[pair.reference_review==1].copy()
    # 只按需求增量排名，Top100是展示预算，不是企业标准。
    summary = pd.DataFrame([
        ('SKU数量',len(abc)),('历史商品日',int(abc.records.sum())),('历史缺货小时',int(abc.stockout_hours.sum())),
        ('重点需求研究SKU',len(sku_plan)),('门店SKU组合',len(pair)),('预测明细记录数',len(detail)),
        ('有效预测评价记录数',len(elig)),('需求修正增量总计',pair.estimated_increment.sum()),
        ('增量前100贡献率',impact.estimated_increment.sum()/pair.estimated_increment.sum() if pair.estimated_increment.sum()>0 else np.nan),
        ('缺货前100贡献率（研究组合内）',severity.stockout_hours.sum()/pair.stockout_hours.sum() if pair.stockout_hours.sum()>0 else np.nan),
        ('无全程有货历史日组合',int(pair.no_full_available_day.sum())),('跨门店参考组合',int(pair.cross_store_used.sum())),('需核实参考组合（并集）',len(uncertain)),
        ('历史需求与分类核验','通过'),('预测明细与指标核验','通过'),('实际订货量','缺少库存/提前期/单位换算，未计算')], columns=['指标','数值'])
    rules = pd.DataFrame([
        ('SKU管理分层','ABC×缺货帕累托；分组顺序为项目复核流程，不是行业规定'),
        ('增量队列','estimated_increment 降序；前100仅用于展示，非下单依据'),
        ('严重缺货队列','stockout_hours 降序；固定90天口径下与缺货率排序等价'),
        ('参考复核队列','跨门店参考>0 或全程有货天数=0 或无参考缺货小时>0'),
        ('预测基准','统一M1；测试集最优模型仅探索，不是独立验证后的部署选择'),
        ('预测情景','固定历史起点2024-06-25，汇总6/26至7/2全部7天预测；不使用实际销量制定历史优先级'),
        ('库存决策','需真实库存位置、采购提前期、商品单位、服务目标、保质期及成本；不填造这些字段'),
        ('销量口径','分类使用24小时；需求修正和预测使用06:00–22:00归一化销量'),
        ('可追溯字段','abc_excel_row / demand_excel_row / pair_excel_row / metric_excel_row_* 为原工作表Excel行号')],columns=['规则','说明'])
    sheets = {'核验':summary,'管理规则':rules,'管理分组':group,'SKU管理清单':abc,'重点SKU需求计划':sku_plan,'门店SKU计划':pair,'增量前100':impact,'缺货前100':severity,'参考复核':uncertain}
    path=output/'replenishment_plan.xlsx'
    with pd.ExcelWriter(path,engine='openpyxl') as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer,sheet_name=name,index=False)
            ws=writer.sheets[name]
            ws.freeze_panes='A2'; ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                header=str(col[0].value)
                col[0].font=__import__('openpyxl').styles.Font(bold=True,color='FFFFFF')
                col[0].fill=__import__('openpyxl').styles.PatternFill('solid',fgColor='24465C')
                ws.column_dimensions[col[0].column_letter].width=min(55,max(13,len(header)+3))
                if any(x in header for x in ['_share','_rate','WAPE','Bias','coverage','uplift']) and 'change_pp' not in header:
                    for c in col[1:]: c.number_format='0.00%'
    for name, frame in [('replenishment_sku',abc),('replenishment_group',group),('replenishment_focus_sku',sku_plan),('replenishment_store_sku',pair),('replenishment_impact_top100',impact),('replenishment_severity_top100',severity),('replenishment_reference_review',uncertain)]:
        frame.to_csv(output/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False)); print('工作表：',pd.ExcelFile(path).sheet_names); print('已保存：',path)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--outputs',type=Path,default=Path(__file__).resolve().parents[1]/'outputs')
    main(parser.parse_args().outputs)

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
INCIDENT = pd.Timestamp('2024-04-08')
HOURS = 16
DIMS = {
    'city': ['city_id'],
    'store': ['city_id', 'store_id'],
    'category': ['first_category_id'],
    'sku': ['product_id'],
    'store_sku': ['city_id', 'store_id', 'product_id']
}
COLS = list(dict.fromkeys(['dt', 'sale_amount', 'stock_hour6_22_cnt', 'hours_stock_status', 'hours_sale'] + [c for keys in DIMS.values() for c in keys]))
METRICS = ['records', 'sales', 'stockout_hours', 'stockout_days', 'full_stockout_days']
parts = {name: [] for name in DIMS}
hour_parts = []
total_rows = 0
hour_check = 0
pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')

# 1. Read batches; mutually exclusive time groups
for batch in pf.iter_batches(batch_size=100000, columns=COLS):
    df = batch.to_pandas()
    df['dt'] = pd.to_datetime(df['dt'], errors='raise')
    df['weekday'] = df['dt'].dt.dayofweek
    df['period'] = np.select(
        [df['dt'].eq(INCIDENT), df['weekday'].eq(0), df['weekday'].ge(5)],
        ['incident', 'other_monday', 'weekend'], default='other_weekday'
    )
    df['stockout_flag'] = df['stock_hour6_22_cnt'].gt(0).astype('int8')
    df['full_flag'] = df['stock_hour6_22_cnt'].eq(HOURS).astype('int8')
    for name, keys in DIMS.items():
        g = df.groupby(keys + ['period'], dropna=False, observed=True).agg(
            records=('sale_amount', 'size'),
            sales=('sale_amount', 'sum'),
            stockout_hours=('stock_hour6_22_cnt', 'sum'),
            stockout_days=('stockout_flag', 'sum'),
            full_stockout_days=('full_flag', 'sum')
        ).reset_index()
        parts[name].append(g)

    # 2. Hourly stockout pattern (only 06:00 to 22:00)
    status = np.stack(df['hours_stock_status'].to_numpy())
    sales = np.stack(df['hours_sale'].to_numpy()).astype('float64')
    if status.shape[1] != 24 or sales.shape[1] != 24:
        raise ValueError('Hourly array length is not 24')
    if not np.isin(status, [0, 1]).all() or not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError('Invalid hourly status or sales; inspect source data')
    if not (status[:, 6:22].sum(axis=1) == df['stock_hour6_22_cnt'].to_numpy()).all():
        raise ValueError('Daily and hourly stockout counts disagree')
    hour_check += int(status[:, 6:22].sum())
    weekdays = df['weekday'].to_numpy()
    for day in np.unique(weekdays):
        mask = weekdays == day
        n = int(mask.sum())
        oos = status[mask, 6:22].sum(axis=0, dtype='int64')
        vol = sales[mask, 6:22].sum(axis=0)
        hour_parts.append(pd.DataFrame({'weekday': day, 'hour': np.arange(6, 22), 'observations': n, 'stockout_hours': oos, 'observed_sales': vol}))
    total_rows += len(df)
    print(f'Processed {total_rows:,} / {pf.metadata.num_rows:,}')

# 3. Derive rates from additive numerators/denominators, not averages of rates

def safe_div(a, b):
    return a / b.where(b != 0)


def period_sum(g, keys, periods, prefix):
    s = g[g['period'].isin(periods)].groupby(keys, dropna=False)[METRICS].sum()
    s.columns = [prefix + '_' + c for c in s.columns]
    return s


def add_rates(t, prefix):
    p = prefix + '_'
    t[p+'observed_hours'] = t[p+'records'] * HOURS
    t[p+'stockout_rate'] = safe_div(t[p+'stockout_hours'], t[p+'observed_hours'])
    t[p+'avg_daily_sales'] = safe_div(t[p+'sales'], t[p+'records'])
    t[p+'stockout_day_rate'] = safe_div(t[p+'stockout_days'], t[p+'records'])


def analyze(name, keys):
    g = pd.concat(parts[name], ignore_index=True).groupby(keys+['period'], dropna=False)[METRICS].sum().reset_index()
    all_periods = ['incident', 'other_monday', 'other_weekday', 'weekend']
    period_map = {
        'all': all_periods,
        'incident': ['incident'],
        'baseline': ['other_monday', 'other_weekday', 'weekend'],
        'monday': ['other_monday'],
        'weekday': ['incident', 'other_monday', 'other_weekday'],
        'weekend': ['weekend'],
        'weekday_excl_incident': ['other_monday', 'other_weekday']
    }
    t = pd.concat([period_sum(g, keys, periods, p) for p, periods in period_map.items()], axis=1).fillna(0).reset_index()
    for p in period_map:
        add_rates(t, p)
    t['stockout_share'] = t['all_stockout_hours'] / t['all_stockout_hours'].sum()
    t['incident_delta_pp'] = 100 * (t['incident_stockout_rate'] - t['baseline_stockout_rate'])
    t['incident_monday_delta_pp'] = 100 * (t['incident_stockout_rate'] - t['monday_stockout_rate'])
    t['incident_expected_hours'] = t['baseline_stockout_rate'] * t['incident_observed_hours']
    t['incident_excess_hours'] = t['incident_stockout_hours'] - t['incident_expected_hours']
    t['incident_monday_excess_hours'] = t['incident_stockout_hours'] - t['monday_stockout_rate'] * t['incident_observed_hours']
    t['weekend_delta_pp'] = 100 * (t['weekend_stockout_rate'] - t['weekday_stockout_rate'])
    t['weekend_delta_excl_incident_pp'] = 100 * (t['weekend_stockout_rate'] - t['weekday_excl_incident_stockout_rate'])
    t['weekend_sales_growth'] = safe_div(t['weekend_avg_daily_sales'], t['weekday_avg_daily_sales']) - 1
    t['weekend_excess_hours'] = t['weekend_stockout_hours'] - t['weekday_stockout_rate'] * t['weekend_observed_hours']
    for col in ['incident_excess_hours','incident_monday_excess_hours','weekend_excess_hours']:
        net = t[col].sum()
        t[col+'_share'] = t[col] / net if abs(net) > 1e-9 else np.nan
    return t

results = {name: analyze(name, keys) for name, keys in DIMS.items()}
# 4. Cross-check each dimension against the original data totals
for name, t in results.items():
    assert t['all_records'].sum() == total_rows, name
    assert t['all_stockout_hours'].sum() == hour_check, name

hourly = pd.concat(hour_parts, ignore_index=True).groupby(['weekday','hour'], as_index=False)[['observations','stockout_hours','observed_sales']].sum()
hourly['stockout_rate'] = safe_div(hourly['stockout_hours'],hourly['observations'])
hourly['avg_hourly_sales'] = safe_div(hourly['observed_sales'],hourly['observations'])
assert hourly['stockout_hours'].sum() == hour_check
assert hourly['observations'].sum() == total_rows * HOURS
hourly['day_type'] = np.where(hourly['weekday'] >= 5, 'weekend', 'weekday')
by_hour = hourly.groupby('hour',as_index=False)[['observations','stockout_hours','observed_sales']].sum()
by_hour['stockout_rate'] = safe_div(by_hour['stockout_hours'], by_hour['observations'])
by_hour['avg_hourly_sales'] = safe_div(by_hour['observed_sales'], by_hour['observations'])
hour_compare = hourly.groupby(['day_type','hour'],as_index=False)[['observations','stockout_hours','observed_sales']].sum()
hour_compare['stockout_rate'] = safe_div(hour_compare['stockout_hours'],hour_compare['observations'])
hour_compare['avg_hourly_sales'] = safe_div(hour_compare['observed_sales'],hour_compare['observations'])
heatmap = hourly.pivot(index='hour', columns='weekday', values='stockout_rate').rename(columns=dict(enumerate(['Mon','Tue','Wed','Thu','Fri','Sat','Sun']))).reset_index()

# 5. Rank overall stockout contribution, separately from incident and weekend excess
sku = results['sku'].sort_values('all_stockout_hours',ascending=False).copy()
sku['rank'] = np.arange(1,len(sku)+1)
sku['cumulative_stockout_share'] = sku['stockout_share'].cumsum()
results['sku'] = sku
for name,t in results.items():
    t.to_csv(OUT / f'diagnosis_{name}.csv',index=False,encoding='utf-8-sig')
for name,t in {'hourly':by_hour,'weekday_hour':hourly,'hour_compare':hour_compare,'heatmap':heatmap}.items():
    t.to_csv(OUT / f'diagnosis_{name}.csv',index=False,encoding='utf-8-sig')

base_cols = ['all_records','all_sales','all_stockout_hours','all_stockout_rate','all_full_stockout_days','stockout_share']
inc_cols = ['incident_records','incident_stockout_hours','incident_stockout_rate','baseline_stockout_rate','monday_stockout_rate','incident_delta_pp','incident_monday_delta_pp','incident_expected_hours','incident_excess_hours','incident_excess_hours_share','incident_monday_excess_hours']
wk_cols = ['weekday_records','weekend_records','weekday_avg_daily_sales','weekend_avg_daily_sales','weekday_stockout_rate','weekend_stockout_rate','weekend_sales_growth','weekend_delta_pp','weekend_delta_excl_incident_pp','weekend_excess_hours','weekend_excess_hours_share']
audit = pd.DataFrame({'metric':['rows','observed_hours','stockout_hours','stockout_rate','incident_date','baseline','weekday_definition'], 'value':[total_rows,total_rows*HOURS,hour_check,hour_check/(total_rows*HOURS),str(INCIDENT.date()),'All dates except incident; other Mondays as robustness check','Monday-Friday; no adjustment for public holidays']})
with pd.ExcelWriter(OUT/'stockout_diagnosis.xlsx',engine='openpyxl') as writer:
    audit.to_excel(writer,sheet_name='核验',index=False)
    by_hour.to_excel(writer,sheet_name='小时总体',index=False)
    hour_compare.to_excel(writer,sheet_name='平日周末小时',index=False)
    heatmap.to_excel(writer,sheet_name='星期小时热力图',index=False)
    for name, cn in [('city','城市'),('store','门店'),('category','品类'),('sku','商品')]:
        t=results[name]
        keys=DIMS[name]
        t.sort_values('incident_excess_hours',ascending=False)[keys+inc_cols].to_excel(writer,sheet_name=f'异常_{cn}',index=False)
        t.sort_values('weekend_excess_hours',ascending=False)[keys+wk_cols].to_excel(writer,sheet_name=f'周末_{cn}',index=False)


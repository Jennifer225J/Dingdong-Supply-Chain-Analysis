
from pathlib import Path
import pandas as pd

# 1. 设置文件路径
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

# 2. 读取历史业务数据
columns = [
    "dt",
    "sale_amount",
    "stock_hour6_22_cnt"
]

df = pd.read_parquet(
    DATA / "train.parquet",
    columns=columns
)

print("成功读取数据：", len(df))

# 3. 创建业务分析字段
df["dt"] = pd.to_datetime(df["dt"])

df["weekday"] = df["dt"].dt.dayofweek

df["stockout_flag"] = (
    df["stock_hour6_22_cnt"] > 0
).astype(int)

df["full_stockout_flag"] = (
    df["stock_hour6_22_cnt"] == 16
).astype(int)

# 4. 计算总体经营KPI
total_records = len(df)
total_hours = total_records * 16

stockout_hours = df[
    "stock_hour6_22_cnt"
].sum()

stockout_days = df[
    "stockout_flag"
].sum()

full_stockout_days = df[
    "full_stockout_flag"
].sum()

overview = pd.DataFrame({
    "指标": [
        "商品日记录数",
        "累计观察小时数",
        "累计缺货小时数",
        "营业时段缺货率(%)",
        "商品可用率(%)",
        "缺货商品日数",
        "缺货商品日占比(%)",
        "平均缺货时长(h)",
        "全程缺货商品日数",
        "全程缺货比例(%)"
    ],
    "数值": [
        total_records,
        total_hours,
        stockout_hours,
        stockout_hours / total_hours * 100,
        (1 - stockout_hours / total_hours) * 100,
        stockout_days,
        stockout_days / total_records * 100,
        stockout_hours / stockout_days
        if stockout_days else 0,
        full_stockout_days,
        full_stockout_days / total_records * 100
    ]
})

overview["数值"] = overview["数值"].round(4)

# 5. 定义分组统计函数
def summarize(data, group_col):

    result = data.groupby(
        group_col
    ).agg(
        records=("sale_amount", "size"),
        total_sales=("sale_amount", "sum"),
        stockout_hours=("stock_hour6_22_cnt", "sum"),
        stockout_days=("stockout_flag", "sum"),
        full_stockout_days=("full_stockout_flag", "sum")
    ).reset_index()

    result["observed_hours"] = (
        result["records"] * 16
    )

    result["stockout_rate"] = (
        result["stockout_hours"]
        / result["observed_hours"]
    )

    result["availability_rate"] = (
        1 - result["stockout_rate"]
    )

    result["stockout_day_rate"] = (
        result["stockout_days"]
        / result["records"]
    )

    result["avg_daily_sales"] = (
        result["total_sales"]
        / result["records"]
    )

    return result

# 6. 每日经营趋势
daily = summarize(df, "dt")

daily = daily.sort_values("dt")

# 7. 星期维度分析
weekday = summarize(df, "weekday")

weekday_names = {
    0: "星期一",
    1: "星期二",
    2: "星期三",
    3: "星期四",
    4: "星期五",
    5: "星期六",
    6: "星期日"
}

weekday["weekday_name"] = (
    weekday["weekday"].map(weekday_names)
)

# 8. 缺货时长分布
distribution = (
    df["stock_hour6_22_cnt"]
    .value_counts()
    .sort_index()
    .rename_axis("stockout_hours")
    .reset_index(name="records")
)

distribution["record_share"] = (
    distribution["records"] / total_records
)

# 9. 识别缺货率最高的10天
top10 = daily.nlargest(
    10, "stockout_rate"
)

# 10. 输出分析结果
overview.to_csv(
    OUTPUT / "stockout_overview.csv",
    index=False,
    encoding="utf-8-sig"
)

daily.to_csv(
    OUTPUT / "daily_performance.csv",
    index=False,
    encoding="utf-8-sig"
)

weekday.to_csv(
    OUTPUT / "weekday_performance.csv",
    index=False,
    encoding="utf-8-sig"
)

distribution.to_csv(
    OUTPUT / "stockout_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

# 11. 生成Excel分析报告
with pd.ExcelWriter(
    OUTPUT / "stockout_analysis.xlsx",
    engine="openpyxl"
) as writer:

    overview.to_excel(
        writer, sheet_name="经营概况", index=False
    )

    daily.to_excel(
        writer, sheet_name="每日趋势", index=False
    )

    weekday.to_excel(
        writer, sheet_name="星期分析", index=False
    )

    distribution.to_excel(
        writer, sheet_name="缺货时长分布", index=False
    )

    top10.to_excel(
        writer, sheet_name="缺货最高10天", index=False
    )

# 12. 打印核心分析结果
print("\n===== 总体经营概况 =====")
print(overview.to_string(index=False))

print("\n===== 星期维度分析 =====")
print(
    weekday[
        [
            "weekday_name",
            "stockout_rate",
            "stockout_day_rate",
            "avg_daily_sales"
        ]
    ].to_string(index=False)
)

print("\n===== 缺货率最高的10天 =====")
print(
    top10[
        ["dt", "stockout_rate", "stockout_day_rate"]
    ].to_string(index=False)
)

print("\n分析完成，结果已保存至 outputs")

from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

reports = []
null_reports = []

key_cols = [
    "city_id", "store_id",
    "product_id", "dt"
]

for filename in ["train.parquet", "eval.parquet"]:

    print("\n正在检查：", filename)

    pf = pq.ParquetFile(DATA / filename)

    total_rows = 0
    negative_sales = 0
    invalid_sales = 0
    invalid_stockout = 0
    invalid_hourly = 0
    inconsistent_stockout = 0
    invalid_dates = 0

    key_batches = []

    null_counts = {
        col: 0 for col in pf.schema_arrow.names
    }

    # 每次读取10万条，降低内存占用
    for batch in pf.iter_batches(batch_size=100000):

        df = batch.to_pandas()
        total_rows += len(df)

        # 1. 检查缺失值
        for col in df.columns:
            null_counts[col] += int(df[col].isna().sum())

        # 2. 收集业务主键
        keys = df[key_cols].copy()

        keys["dt"] = pd.to_datetime(
            keys["dt"], errors="coerce"
        )

        invalid_dates += keys["dt"].isna().sum()
        key_batches.append(keys)

        # 3. 检查销量异常
        sales = pd.to_numeric(
            df["sale_amount"], errors="coerce"
        )

        negative_sales += (sales < 0).sum()
        invalid_sales += (~np.isfinite(sales)).sum()

        # 4. 检查缺货小时数
        stockout = pd.to_numeric(
            df["stock_hour6_22_cnt"],
            errors="coerce"
        )

        invalid_stockout += (
            stockout.isna()
            | (stockout < 0)
            | (stockout > 16)
            | (stockout % 1 != 0)
        ).sum()

        # 5. 检查24小时库存状态
        status = df["hours_stock_status"]

        valid_length = status.map(
            lambda x: isinstance(
                x, (list, tuple, np.ndarray)
            ) and len(x) == 24
        )

        invalid_hourly += (~valid_length).sum()

        if valid_length.any():

            hourly = np.stack(
                status[valid_length].to_numpy()
            ).astype(float)

            valid_status = np.isin(
                hourly, [0, 1]
            ).all(axis=1)

            invalid_hourly += (~valid_status).sum()

            # 统计06:00—22:00缺货小时
            calculated = hourly[:, 6:22].sum(axis=1)

            reported = stockout[
                valid_length
            ].to_numpy(dtype=float)

            inconsistent_stockout += (
                valid_status
                & np.isfinite(reported)
                & (calculated != reported)
            ).sum()

        print(
            f"已检查 {total_rows:,} / "
            f"{pf.metadata.num_rows:,} 条"
        )

    # 6. 检查重复业务主键
    keys = pd.concat(
        key_batches, ignore_index=True
    )

    del key_batches

    missing_keys = keys.isna().any(axis=1).sum()
    valid_keys = keys.dropna()

    duplicate_rows = valid_keys.duplicated(
        subset=key_cols
    ).sum()

    # 7. 检查数据覆盖范围
    city_count = keys["city_id"].nunique()

    store_count = keys[
        ["city_id", "store_id"]
    ].drop_duplicates().shape[0]

    product_count = keys["product_id"].nunique()

    pair_cols = [
        "city_id", "store_id", "product_id"
    ]

    pair_days = valid_keys.groupby(
        pair_cols
    )["dt"].nunique()

    pair_count = len(pair_days)

    date_count = keys["dt"].nunique()

    incomplete_pairs = (
        pair_days != date_count
    ).sum()

    # 8. 生成数据质量报告
    report = {
        "文件名称": filename,
        "总记录数": total_rows,
        "字段数量": len(pf.schema_arrow.names),
        "城市数量": city_count,
        "门店数量": store_count,
        "商品数量": product_count,
        "门店商品组合数": pair_count,
        "开始日期": keys["dt"].min(),
        "结束日期": keys["dt"].max(),
        "日期数量": date_count,
        "缺失值总数": sum(null_counts.values()),
        "主键缺失记录": missing_keys,
        "重复业务主键数": duplicate_rows,
        "异常日期数": invalid_dates,
        "负数销量记录": negative_sales,
        "无效销量记录": invalid_sales,
        "异常缺货小时记录": invalid_stockout,
        "异常小时状态记录": invalid_hourly,
        "缺货状态不一致记录": inconsistent_stockout,
        "日期覆盖不完整组合": incomplete_pairs
    }

    reports.append(report)

    for col, count in null_counts.items():
        null_reports.append({
            "文件名称": filename,
            "字段": col,
            "缺失值数量": count,
            "缺失率": count / total_rows
        })

    print("\n数据质量检查结果：")

    for name, value in report.items():
        print(f"{name}：{value}")

    del keys, valid_keys, pair_days

# 9. 导出Excel报告
report_df = pd.DataFrame(reports)
null_df = pd.DataFrame(null_reports)

output_path = OUTPUT / "data_quality_report.xlsx"

with pd.ExcelWriter(
    output_path, engine="openpyxl"
) as writer:

    report_df.to_excel(
        writer,
        sheet_name="数据质量汇总",
        index=False
    )

    null_df.to_excel(
        writer,
        sheet_name="字段缺失检查",
        index=False
    )

print("\n全部数据检查完成！")
print("报告保存位置：", output_path)
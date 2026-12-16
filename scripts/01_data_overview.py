
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

OUTPUT.mkdir(exist_ok=True)

for filename in ["train.parquet", "eval.parquet"]:

    file_path = DATA / filename
    pf = pq.ParquetFile(file_path)

    print("\n" + "=" * 60)
    print("文件名称：", filename)
    print("文件大小(MB)：", round(
        file_path.stat().st_size / 1024**2, 2))
    print("记录总数：", pf.metadata.num_rows)
    print("字段数量：", len(pf.schema_arrow.names))

    print("\n数据字段：")
    for field in pf.schema_arrow:
        print(field.name, ":", field.type)

    batch = next(pf.iter_batches(batch_size=100))
    sample = batch.to_pandas()

    print("\n第一条真实数据：")
    for column, value in sample.iloc[0].items():
        print(f"{column}: {value}")

    output_file = OUTPUT / (
        Path(filename).stem + "_sample.xlsx"
    )

    sample.to_excel(output_file, index=False)

    print("\n样本已保存：", output_file)

print("\n数据读取完成！")
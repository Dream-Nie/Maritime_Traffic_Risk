import pandas as pd
import os

# 定义文件路径
source_file = './Output/merged_AIS_1.csv'
target_file = './Output/AIS_baseinf.csv'

try:
    # 确保目标文件夹存在
    os.makedirs(os.path.dirname(target_file), exist_ok=True)

    # 读取源文件
    df = pd.read_csv(source_file)

    # 一行代码完成新列的生成和格式转换
    df['acqtime_ymdhm'] = pd.to_datetime(df['acqtime'], unit='s').dt.strftime('%Y/%m/%d %H:%M')

    # 保存到目标文件 (index=False 避免写入行号)
    df.to_csv(target_file, index=False, encoding='utf-8-sig')

    print(f"处理完成，文件已保存至: {target_file}")
    # 打印新旧两列的头部数据以供预览
    print("\n数据预览:")
    print(df[['acqtime', 'acqtime_ymdhm']].head())

except FileNotFoundError:
    print(f"错误: 源文件未找到，请检查路径 '{source_file}'")
except Exception as e:
    print(f"发生了一个错误: {e}")
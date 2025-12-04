import pandas as pd
import json
import numpy as np

def quick_convert(parquet_path, output_path):
    """
    快速转换 parquet 到训练格式
    """
    print("🚀 快速转换中...")
    
    df = pd.read_parquet(parquet_path)
    print(f"读取 {len(df)} 行数据")
    
    all_records = []
    
    for i, row in df.iterrows():
        record_data = row['records']
        
        # 转换 numpy 数组为 Python 对象
        if hasattr(record_data, 'tolist'):
            python_data = record_data.tolist()
        else:
            python_data = record_data
        
        # 处理每个记录
        if isinstance(python_data, list):
            for item in python_data:
                if isinstance(item, dict) and 'conversation' in item:
                    # 确保 conversation 也是 Python 列表
                    if hasattr(item['conversation'], 'tolist'):
                        item['conversation'] = item['conversation'].tolist()
                    
                    all_records.append([item])
        
        if (i + 1) % 1000 == 0:
            print(f"处理进度: {i+1}/{len(df)}")
    
    # 保存
    final_data = {"records": all_records}
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 完成! 转换了 {len(all_records)} 个记录")
    return output_path

if __name__ == "__main__":
    input_file = "/bigtemp/fzv6en/xwl/paprika/Preference_Dataset/data/train-00000-of-00001.parquet"
    output_file = "/bigtemp/fzv6en/xwl/paprika/Preference_Dataset/data/train_fixed.json"
    
    quick_convert(input_file, output_file)
    
    # 验证结果
    with open(output_file, 'r') as f:
        data = json.load(f)
    
    print(f"验证: 文件包含 {len(data['records'])} 个记录")
    if len(data['records']) > 0:
        sample = data['records'][0][0]
        print(f"样本字段: {list(sample.keys())}")
        print(f"样本场景: {sample.get('env_game_scenario', 'N/A')}")
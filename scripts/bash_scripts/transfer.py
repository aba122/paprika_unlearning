import pandas as pd
import json
from pathlib import Path

def inspect_parquet_file(parquet_path):
    """
    深入检查 parquet 文件的实际结构
    """
    print(f"🔍 检查文件: {parquet_path}")
    print("=" * 60)
    
    df = pd.read_parquet(parquet_path)
    
    print(f"数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    print(f"数据类型:\n{df.dtypes}")
    
    print(f"\n第一行数据类型: {type(df.iloc[0]['records'])}")
    print(f"第一行数据预览 (前200字符):")
    first_record = df.iloc[0]['records']
    print(str(first_record)[:200])
    
    # 如果是字符串，尝试解析 JSON
    if isinstance(first_record, str):
        try:
            parsed = json.loads(first_record)
            print(f"\n✅ 成功解析为 JSON!")
            print(f"解析后类型: {type(parsed)}")
            
            if isinstance(parsed, list) and len(parsed) > 0:
                print(f"数组长度: {len(parsed)}")
                print(f"第一个元素类型: {type(parsed[0])}")
                if isinstance(parsed[0], dict):
                    print(f"第一个元素的键: {list(parsed[0].keys())}")
                    
            elif isinstance(parsed, dict):
                print(f"字典的键: {list(parsed.keys())}")
                
        except json.JSONDecodeError as e:
            print(f"❌ JSON 解析失败: {e}")
    
    # 检查前几行
    print(f"\n前3行 records 字段的类型:")
    for i in range(min(3, len(df))):
        record = df.iloc[i]['records']
        print(f"  行 {i}: {type(record)} - {str(record)[:100]}...")
    
    return df

def convert_parquet_with_records_column(parquet_path, output_json_path):
    """
    处理只有 records 列的 parquet 文件
    """
    print(f"\n🔧 开始转换...")
    
    df = pd.read_parquet(parquet_path)
    
    # 收集所有数据
    all_records = []
    
    for i, row in df.iterrows():
        record_data = row['records']
        
        print(f"处理第 {i+1}/{len(df)} 行... (类型: {type(record_data)})")
        
        # 处理 numpy.ndarray
        if hasattr(record_data, 'tolist'):
            # 转换为 Python 列表
            try:
                python_data = record_data.tolist()
                print(f"  转换为列表，长度: {len(python_data)}")
            except:
                print(f"  ⚠️  numpy 数组转换失败，跳过")
                continue
        elif isinstance(record_data, str):
            try:
                python_data = json.loads(record_data)
            except json.JSONDecodeError:
                print(f"  ⚠️  JSON解析失败，跳过")
                continue
        else:
            python_data = record_data
        
        # 处理转换后的数据
        if isinstance(python_data, list):
            # 检查列表中的每个元素
            for item in python_data:
                if isinstance(item, dict):
                    # 检查是否包含必要字段
                    required_fields = ['conversation', 'env_game_scenario', 'goal_reached', 'judge_label', 'num_turns']
                    if all(field in item for field in required_fields):
                        # 转换 conversation 如果它是 numpy 数组
                        if hasattr(item['conversation'], 'tolist'):
                            item['conversation'] = item['conversation'].tolist()
                        
                        all_records.append([item])  # 包装在数组中
                        print(f"  ✅ 添加记录，场景: {item['env_game_scenario']}")
                    else:
                        missing_fields = [f for f in required_fields if f not in item]
                        print(f"  ⚠️  缺少字段: {missing_fields}")
        
        # 每处理100行显示一次进度
        if (i + 1) % 100 == 0:
            print(f"已处理 {i+1} 行，收集到 {len(all_records)} 个有效记录")
    
    # 创建最终格式
    final_data = {
        "records": all_records
    }
    
    print(f"\n💾 保存到文件...")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 转换完成!")
    print(f"   - 原始行数: {len(df)}")
    print(f"   - 转换后记录数: {len(final_data['records'])}")
    
    # 验证第一个记录
    if len(final_data['records']) > 0:
        first_record = final_data['records'][0]
        if len(first_record) > 0:
            first_trial = first_record[0]
            print(f"   - 第一个记录的键: {list(first_trial.keys())}")
            if 'conversation' in first_trial:
                print(f"   - 第一个对话长度: {len(first_trial['conversation'])}")
                print(f"   - 第一个对话示例: {first_trial['conversation'][0]}")
    
    return output_json_path

def main():
    """
    主函数
    """
    # 自动检测文件路径
    data_dir = "/bigtemp/fzv6en/xwl/paprika/SFT_Dataset/data"
    parquet_path = f"{data_dir}/train-00000-of-00001.parquet"
    output_path = f"{data_dir}/train_fixed.json"
    
    # 如果在当前目录找不到，尝试相对路径
    if not Path(parquet_path).exists():
        parquet_path = "train-00000-of-00001.parquet"
        output_path = "train_fixed.json"
    
    # 1. 检查文件结构
    df = inspect_parquet_file(parquet_path)
    
    # 2. 尝试转换
    try:
        result_path = convert_parquet_with_records_column(parquet_path, output_path)
        
        # 3. 验证结果
        print(f"\n🔍 验证转换结果...")
        with open(result_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'records' in data and len(data['records']) > 0:
            sample_record = data['records'][0]
            if len(sample_record) > 0:
                sample_trial = sample_record[0]
                required_fields = ['conversation', 'env_game_scenario', 'goal_reached', 'judge_label', 'num_turns']
                
                print("必要字段检查:")
                for field in required_fields:
                    if field in sample_trial:
                        print(f"  ✅ {field}")
                    else:
                        print(f"  ❌ 缺少 {field}")
                
                print(f"\n✅ 转换后的文件可以用于训练!")
                print(f"保存位置: {result_path}")
        
    except Exception as e:
        print(f"❌ 转换失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
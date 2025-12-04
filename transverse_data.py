#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Goal Reached 反转工具
遍历指定文件夹下的所有子文件夹中的JSON文件，
将goal_reached字段的值进行反转，并保存到新的文件夹结构中
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Any, List


def invert_goal_reached(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    反转单个record中的goal_reached字段
    
    Args:
        record: 包含goal_reached字段的记录字典
    
    Returns:
        修改后的记录字典
    """
    if 'goal_reached' in record:
        record['goal_reached'] = not record['goal_reached']
    return record


def process_json_file(input_path: str, output_path: str) -> int:
    """
    处理单个JSON文件，反转其中所有的goal_reached字段
    
    Args:
        input_path: 输入JSON文件路径
        output_path: 输出JSON文件路径
    
    Returns:
        处理的记录数
    """
    try:
        # 读取JSON文件
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        processed_count = 0
        
        # 检查并处理数据结构
        if isinstance(data, dict) and 'records' in data:
            # 新格式：{"records": [[{...}], [{...}], ...]}
            for record_array in data['records']:
                if isinstance(record_array, list):
                    for record in record_array:
                        if isinstance(record, dict):
                            invert_goal_reached(record)
                            processed_count += 1
        
        elif isinstance(data, list):
            # 旧格式：[{"records": [{...}, {...}]}, ...]
            for group in data:
                if isinstance(group, dict) and 'records' in group:
                    for record in group['records']:
                        if isinstance(record, dict):
                            invert_goal_reached(record)
                            processed_count += 1
        
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存修改后的JSON文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        return processed_count
        
    except Exception as e:
        print(f"  ⚠️ 处理文件失败 {input_path}: {e}")
        return 0


def invert_goal_reached_in_folder(
    input_folder: str = 'splited_json',
    output_folder: str = 'unlearning_splited_json'
):
    """
    遍历输入文件夹下的所有子文件夹和JSON文件，
    反转goal_reached字段并保存到新的文件夹结构中
    
    Args:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径
    """
    
    # 检查输入文件夹是否存在
    if not os.path.exists(input_folder):
        print(f"❌ 错误：输入文件夹 '{input_folder}' 不存在")
        return
    
    print(f"📂 开始处理文件夹: {input_folder}")
    print(f"📂 输出到文件夹: {output_folder}\n")
    
    # 统计信息
    total_files = 0
    total_records = 0
    processed_folders = []
    
    # 使用Path对象遍历文件夹
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    
    # 如果输出文件夹已存在，询问是否覆盖
    if output_path.exists():
        response = input(f"⚠️  输出文件夹 '{output_folder}' 已存在，是否覆盖？(y/n): ")
        if response.lower() != 'y':
            print("操作已取消")
            return
        # 删除现有的输出文件夹
        shutil.rmtree(output_path)
    
    # 创建输出文件夹
    output_path.mkdir(exist_ok=True)
    
    # 遍历输入文件夹
    for item in input_path.iterdir():
        if item.is_dir():
            # 处理子文件夹
            subfolder_name = item.name
            subfolder_output = output_path / subfolder_name
            subfolder_output.mkdir(exist_ok=True)
            
            print(f"📁 处理子文件夹: {subfolder_name}")
            folder_files = 0
            folder_records = 0
            
            # 遍历子文件夹中的JSON文件
            for json_file in item.glob('*.json'):
                relative_path = json_file.relative_to(input_path)
                output_file = output_path / relative_path
                
                # 处理JSON文件
                records_processed = process_json_file(str(json_file), str(output_file))
                
                if records_processed > 0:
                    print(f"  ✓ {json_file.name}: 处理了 {records_processed} 条记录")
                    folder_files += 1
                    folder_records += records_processed
                else:
                    print(f"  ⚠️ {json_file.name}: 未找到记录或处理失败")
            
            if folder_files > 0:
                processed_folders.append(subfolder_name)
                print(f"  📊 子文件夹小计: {folder_files} 个文件, {folder_records} 条记录\n")
            
            total_files += folder_files
            total_records += folder_records
            
        elif item.suffix == '.json':
            # 处理根目录下的JSON文件
            output_file = output_path / item.name
            
            print(f"📄 处理文件: {item.name}")
            records_processed = process_json_file(str(item), str(output_file))
            
            if records_processed > 0:
                print(f"  ✓ 处理了 {records_processed} 条记录\n")
                total_files += 1
                total_records += records_processed
            else:
                print(f"  ⚠️ 未找到记录或处理失败\n")
    
    # 打印总结信息
    print("=" * 50)
    print("🎉 处理完成！")
    print(f"📊 总计处理:")
    print(f"  - 子文件夹: {len(processed_folders)} 个")
    if processed_folders:
        print(f"    包括: {', '.join(processed_folders)}")
    print(f"  - JSON文件: {total_files} 个")
    print(f"  - 记录数: {total_records} 条")
    print(f"  - 输出位置: {output_folder}/")
    
    # 验证输出
    verify_output(output_folder)


def verify_output(output_folder: str):
    """
    验证输出文件夹的结构和内容
    
    Args:
        output_folder: 输出文件夹路径
    """
    print("\n🔍 验证输出结果...")
    
    output_path = Path(output_folder)
    
    # 随机选择一个文件进行验证
    json_files = list(output_path.rglob('*.json'))
    
    if json_files:
        sample_file = json_files[0]
        print(f"  抽样检查: {sample_file.relative_to(output_path)}")
        
        with open(sample_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 检查goal_reached字段
        goal_reached_values = []
        
        if isinstance(data, dict) and 'records' in data:
            for record_array in data['records'][:3]:  # 只检查前3条
                if isinstance(record_array, list):
                    for record in record_array:
                        if 'goal_reached' in record:
                            goal_reached_values.append(record['goal_reached'])
        
        if goal_reached_values:
            print(f"  前{len(goal_reached_values)}条记录的goal_reached值: {goal_reached_values}")
        else:
            print("  未找到goal_reached字段")


def main():
    """主函数"""
    import argparse
    
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(
        description='反转JSON文件中的goal_reached字段'
    )
    parser.add_argument(
        '-i', '--input',
        default='splited_json',
        help='输入文件夹路径 (默认: splited_json)'
    )
    parser.add_argument(
        '-o', '--output',
        default='unlearning_splited_json',
        help='输出文件夹路径 (默认: unlearning_splited_json)'
    )
    
    args = parser.parse_args()
    
    # 执行处理
    invert_goal_reached_in_folder(args.input, args.output)


if __name__ == "__main__":
    main()
"""
导出+链接信息填写 标准化脚本

用法: python "导出-读取链接表导出.py" <草稿序号> [--未发]

读取 6-6链接表(最终).xlsx -> 创建文件夹 -> 填写链接信息 -> 导出视频

示例:
  python "导出-读取链接表导出.py" 34
  python "导出-读取链接表导出.py" 34 --已发   #导出到已发素材
"""
import json, os, sys, subprocess, openpyxl
from pathlib import Path

# === 路径配置 ===
LINK_TABLE = r'C:\Users\JT\Desktop\6-6链接表(最终).xlsx'
BASE_DIR = r'D:\视频集中地\6-6视频素材'
EXPORT_DIR_UNSENT = BASE_DIR + r'\未发素材'
EXPORT_DIR_SENT = BASE_DIR + r'\已发素材'
AUTO_EXPORTER = str(Path(__file__).with_name('auto_exporter.py'))

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    
    seq = sys.argv[1]  # 序号，如 "34"
    is_sent = '--已发' in sys.argv
    
    # 1. 读取链接表
    print(f'读取链接表: {LINK_TABLE}')
    wb = openpyxl.load_workbook(LINK_TABLE, data_only=True)
    ws = wb.active
    
    target_seq = int(seq)
    row_data = None
    for row in ws.iter_rows(min_row=2, max_row=50, max_col=9, values_only=True):
        if row[0] == target_seq:
            row_data = row
            break
    
    if not row_data:
        print(f'错误: 未找到序号 {seq}')
        return
    
    product_name_d = str(row_data[3] or '') if len(row_data) > 3 else ''
    douyin_id = str(row_data[4] or '') if len(row_data) > 4 else ''
    douyin_link = str(row_data[5] or '') if len(row_data) > 5 else ''
    kuaishou_id = str(row_data[6] or '') if len(row_data) > 6 else ''
    shipinhao_link = str(row_data[7] or '') if len(row_data) > 7 else ''
    
    # Fix Windows filename: / -> ·
    folder_name = product_name_d.replace('/', '·').replace('\\', '·')
    
    export_dir = EXPORT_DIR_SENT if is_sent else EXPORT_DIR_UNSENT
    target_dir = os.path.join(export_dir, folder_name)
    os.makedirs(target_dir, exist_ok=True)
    
    print(f'商品: {product_name_d}')
    print(f'文件夹: {target_dir}')
    
    # 2. 写链接信息.txt
    info_path = os.path.join(target_dir, f'链接信息_{seq}.txt')
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write(f'抖音ID: {douyin_id}\n')
        f.write(f'抖音链接: {douyin_link}\n')
        f.write(f'快手ID: {kuaishou_id}\n')
        f.write(f'视频号链接: {shipinhao_link}\n')
    print(f'链接信息已写入: {info_path}')
    
    # 3. 导出视频
    output_path = os.path.join(target_dir, f'{folder_name}_{seq}.mp4')
    print(f'导出视频到: {output_path}')
    
    result = subprocess.run(
        [sys.executable, AUTO_EXPORTER, seq, output_path, '--res', '1080', '--fps', '60'],
        capture_output=True, text=True
    )
    
    if result.returncode == 0:
        print(f'导出成功! {output_path}')
    else:
        print(f'导出失败: {result.stderr}')
    
    # 4. 检查并清理多余文件
    files = [f for f in os.listdir(target_dir) if f.endswith('.mp4')]
    if len(files) > 1:
        print(f'警告: 目录中有 {len(files)} 个mp4文件，请手动清理多余文件')
    for f_name in files:
        f_path = os.path.join(target_dir, f_name)
        size_mb = os.path.getsize(f_path) / (1024 * 1024)
        # Keep the exported file, flag potential source files
        if size_mb > 100:
            print(f'  大文件(可能是源素材): {f_name} ({size_mb:.0f}MB)')

if __name__ == '__main__':
    main()

# -*- coding: utf-8 -*-

"""
照片和POS数据整合脚本
功能：
1. 将多个文件夹中的照片按顺序重命名并复制到统一文件夹
2. 合并多个POS数据文件
3. 生成image_view_type.txt文件（根据文件夹名称分配视角类型）
"""

import os
import shutil
import pandas as pd
import glob
from pathlib import Path


class ImagePosIntegrator:
    def __init__(self, image_dir, pos_dir, output_dir):
        """
        初始化整合器

        Parameters:
        image_dir: 影像目录，包含cam1-cam5子文件夹
        pos_dir: POS数据目录，包含cam1_pos.txt等文件
        output_dir: 输出目录
        """
        self.image_dir = Path(image_dir)
        self.pos_dir = Path(pos_dir)
        self.output_dir = Path(output_dir)
        self.image_extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.tif', '.tiff', '.TIF', '.TIFF']

        # 视角类型映射（根据你的设置：cam5=正射，cam1-4=倾斜）
        self.view_type_mapping = {
            'cam5': 0,  # 正射拍摄（垂直）
            'cam1': 1,  # 倾斜拍摄方向1
            'cam2': 2,  # 倾斜拍摄方向2
            'cam3': 3,  # 倾斜拍摄方向3
            'cam4': 4,  # 倾斜拍摄方向4
            'nadir': 0,  # 垂直拍摄
            'orthophoto': 0,  # 正射
            'vertical': 0,  # 垂直
            'oblique1': 1,  # 倾斜拍摄方向1
            'oblique2': 2,  # 倾斜拍摄方向2
            'oblique3': 3,  # 倾斜拍摄方向3
            'oblique4': 4,  # 倾斜拍摄方向4
        }

    def match_images_with_pos(self, images, pos_data):
        """智能匹配图片文件和POS数据"""
        if pos_data is None:
            return [(img, None) for img in images]

        matched_pairs = []

        print(f"    开始按文件名ID匹配...")

        # 优先策略：按文件名中的数字匹配POS数据的ID
        filename_matched = self.try_match_by_filename(images, pos_data)
        if filename_matched:
            print(f"    文件名ID匹配成功")
            return filename_matched

        # 如果文件名匹配失败，且数量相等，按顺序匹配
        if len(pos_data) == len(images):
            print(f"    数量相等({len(images)})，按顺序匹配")
            for i, img in enumerate(images):
                matched_pairs.append((img, pos_data.iloc[i]))
        else:
            print(f"    注意: 图片数量({len(images)})与POS数据行数({len(pos_data)})不匹配")

            # 取较小数量，按顺序匹配
            min_count = min(len(images), len(pos_data))
            for i in range(min_count):
                matched_pairs.append((images[i], pos_data.iloc[i]))

            # 剩余的图片没有POS数据
            for i in range(min_count, len(images)):
                matched_pairs.append((images[i], None))

        return matched_pairs

    def try_match_by_filename(self, images, pos_data):
        """尝试通过文件名中的数字匹配图片和POS数据的ID"""
        import re

        try:
            print(f"    提取图片文件名中的数字...")

            # 提取图片文件名中的数字
            img_id_mapping = {}  # {image_object: extracted_id}
            failed_extractions = []

            for img in images:
                # 提取文件名中的数字（如DSC00003 -> 3）
                numbers = re.findall(r'\d+', img.stem)
                if numbers:
                    # 取最后一个数字，并转换为整数（会自动去除前导零）
                    img_id = int(numbers[-1])
                    img_id_mapping[img] = img_id
                else:
                    failed_extractions.append(img.name)

            if failed_extractions:
                print(f"    警告: 以下文件无法提取数字ID: {failed_extractions[:5]}")
                if len(failed_extractions) > 5:
                    print(f"    ... 还有 {len(failed_extractions) - 5} 个文件")
                return None  # 如果有文件提取不了ID，放弃文件名匹配

            print(f"    成功提取 {len(img_id_mapping)} 个图片ID")

            # 获取POS数据的ID列表
            if len(pos_data.columns) == 0:
                print(f"    错误: POS数据没有列")
                return None

            pos_ids = pos_data.iloc[:, 0].tolist()  # 第一列作为ID
            print(f"    POS数据包含 {len(pos_ids)} 个ID")

            # 显示一些样本进行验证
            sample_img_ids = list(img_id_mapping.values())[:5]
            sample_pos_ids = pos_ids[:5]
            print(f"    图片ID样本: {sample_img_ids}")
            print(f"    POS ID样本: {sample_pos_ids}")

            # 进行匹配
            matched_pairs = []
            matched_count = 0
            unmatched_images = []

            for img, img_id in img_id_mapping.items():
                # 在POS数据中查找匹配的ID
                pos_row = None
                for j, pos_id in enumerate(pos_ids):
                    try:
                        if int(float(pos_id)) == img_id:  # 转换为int进行比较
                            pos_row = pos_data.iloc[j]
                            matched_count += 1
                            break
                    except (ValueError, TypeError):
                        continue  # 跳过无法转换的POS ID

                if pos_row is None:
                    unmatched_images.append(f"{img.name}(ID:{img_id})")

                matched_pairs.append((img, pos_row))

            print(f"    匹配结果: {matched_count}/{len(images)} 张图片找到POS数据")

            if unmatched_images:
                print(f"    未匹配的图片: {unmatched_images[:5]}")
                if len(unmatched_images) > 5:
                    print(f"    ... 还有 {len(unmatched_images) - 5} 张未匹配")

            return matched_pairs

        except Exception as e:
            print(f"    按文件名匹配失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def scan_folders(self):
        """扫描影像目录，获取所有包含照片的相机文件夹"""
        folders = []
        for folder in self.image_dir.iterdir():
            if folder.is_dir():
                # 检查文件夹中是否有图片文件
                has_images = False
                try:
                    for f in folder.iterdir():
                        if f.is_file():
                            if any(f.suffix.lower() == ext.lower() for ext in self.image_extensions):
                                has_images = True
                                break
                except (PermissionError, OSError) as e:
                    print(f"无法访问文件夹 {folder}: {e}")
                    continue

                if has_images:
                    folders.append(folder)

        # 按文件夹名称排序
        folders.sort(key=lambda x: x.name)
        return folders

    def get_images_in_folder(self, folder):
        """获取文件夹中的所有图片文件"""
        images = []

        # 获取所有可能的图片文件
        all_files = []
        for file in folder.iterdir():
            if file.is_file() and any(file.suffix.lower() == ext.lower() for ext in self.image_extensions):
                all_files.append(file)

        # 按文件路径去重（避免重复扫描）
        unique_files = {}
        for file in all_files:
            # 使用完整路径作为key确保唯一性
            key = str(file.resolve())
            if key not in unique_files:
                unique_files[key] = file

        images = list(unique_files.values())

        # 打印调试信息
        print(f"    实际文件数量: {len(images)}")
        if len(all_files) != len(images):
            print(f"    发现重复扫描: {len(all_files)} -> {len(images)}")

        # 统计各种扩展名的数量
        ext_count = {}
        for img in images:
            ext = img.suffix.lower()
            ext_count[ext] = ext_count.get(ext, 0) + 1

        if ext_count:
            print(f"    文件格式分布: {ext_count}")

        # 按文件名排序
        images.sort(key=lambda x: x.name)
        return images

    def find_pos_file(self, cam_folder_name):
        """在POS目录中查找对应相机的POS数据文件"""
        # 根据相机文件夹名称构造POS文件名
        pos_filename = f"{cam_folder_name}_pos.txt"
        pos_file_path = self.pos_dir / pos_filename

        if pos_file_path.exists():
            return pos_file_path

        # 如果标准命名不存在，尝试其他可能的命名
        alternative_names = [
            f"{cam_folder_name.upper()}_pos.txt",
            f"{cam_folder_name}_POS.txt",
            f"{cam_folder_name.upper()}_POS.txt",
            f"{cam_folder_name}.txt",
        ]

        for alt_name in alternative_names:
            alt_path = self.pos_dir / alt_name
            if alt_path.exists():
                return alt_path

        return None

    def determine_view_type(self, folder_name):
        """根据文件夹名称确定视角类型"""
        folder_name_lower = folder_name.lower()

        # 直接匹配
        if folder_name_lower in self.view_type_mapping:
            return self.view_type_mapping[folder_name_lower]

        # 部分匹配
        for key, value in self.view_type_mapping.items():
            if key in folder_name_lower:
                return value

        # 默认规则：包含nadir/垂直相关词汇为0，其他为递增数字
        if any(word in folder_name_lower for word in ['nadir', 'vertical', '垂直', 'down']):
            return 0
        elif any(word in folder_name_lower for word in ['oblique', 'tilt', '倾斜', 'angle']):
            # 提取数字作为倾斜方向
            import re
            numbers = re.findall(r'\d+', folder_name)
            if numbers:
                return int(numbers[-1]) % 5  # 取最后一个数字，模5避免过大
            else:
                return 1  # 默认倾斜方向1

        # 完全未知的情况，根据文件夹顺序分配
        return 0  # 默认为垂直

    def read_pos_file(self, pos_file):
        """读取POS文件"""
        if not pos_file or not pos_file.exists():
            return None

        try:
            # 尝试读取，跳过注释行
            with open(pos_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            # 过滤掉注释行
            data_lines = [line for line in lines if not line.strip().startswith('#')]

            if not data_lines:
                return None

            # 写入临时文件用于pandas读取
            temp_file = pos_file.with_suffix('.temp')
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.writelines(data_lines)

            # 读取数据
            df = pd.read_csv(temp_file, sep=r'\s+', header=None)

            # 删除临时文件
            temp_file.unlink()

            # 确保有足够的列（至少7列：ID, LON, LAT, HEIGHT, Omega, Phi, Kappa）
            if df.shape[1] < 7:
                print(f"警告: {pos_file} 列数不足，跳过")
                return None

            return df

        except Exception as e:
            print(f"读取POS文件 {pos_file} 时出错: {e}")
            return None

    def integrate_data(self):
        """主要整合功能"""
        print("开始整合数据...")

        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        images_output_dir = self.output_dir / "images"
        images_output_dir.mkdir(exist_ok=True)

        # 扫描文件夹
        folders = self.scan_folders()
        print(f"找到 {len(folders)} 个包含图片的文件夹")

        # 用于存储整合后的数据
        integrated_pos_data = []
        image_view_types = []
        global_image_id = 1

        # 处理每个文件夹
        for folder in folders:
            print(f"\n处理文件夹: {folder.name}")

            # 获取图片文件
            images = self.get_images_in_folder(folder)
            print(f"  找到 {len(images)} 张图片")

            if not images:
                continue

            # 查找POS文件
            pos_file = self.find_pos_file(folder.name)
            if pos_file:
                print(f"  找到POS文件: {pos_file.name}")
                pos_data = self.read_pos_file(pos_file)
            else:
                print(f"  警告: 未找到POS文件 {folder.name}_pos.txt")
                pos_data = None

            # 确定视角类型
            view_type = self.determine_view_type(folder.name)
            print(f"  视角类型: {view_type}")

            # 智能匹配图片和POS数据
            matched_pairs = self.match_images_with_pos(images, pos_data)

            # 处理每一对匹配的数据
            for image_file, pos_row in matched_pairs:
                # 生成新的文件名
                new_image_name = f"{global_image_id:06d}.jpg"  # 6位数字，如000001.jpg
                new_image_path = images_output_dir / new_image_name

                # 复制并重命名图片
                shutil.copy2(image_file, new_image_path)

                # 记录视角类型
                image_view_types.append((global_image_id, view_type))

                # 处理POS数据
                if pos_row is not None:
                    # 更新ID为新的全局ID
                    pos_values = pos_row.values.copy()
                    pos_values[0] = global_image_id  # 第一列是ID
                    integrated_pos_data.append(pos_values)
                else:
                    print(f"    警告: 图片 {image_file.name} 没有对应的POS数据")

                global_image_id += 1

        # 保存整合后的POS数据
        if integrated_pos_data:
            pos_output_file = self.output_dir / "posrecord.txt"

            # 写入文件头
            with open(pos_output_file, 'w', encoding='utf-8') as f:
                f.write("#Q1 : 100.00%\n")
                f.write("#ID\tLONGITUDE\tLATITUDE\tHEIGHT\tOmega\tPhi\tKappa\tQuality\tSolve type\tGPS TIME\n")

                # 写入数据
                for row in integrated_pos_data:
                    # 确保数据格式正确
                    line = f"{int(row[0])}\t"  # ID
                    for j in range(1, min(len(row), 10)):  # 最多10列
                        if j <= 6:  # 数值列
                            line += f"{row[j]:.10f}\t"
                        else:  # 其他列
                            line += f"{row[j]}\t"
                    line = line.rstrip('\t') + '\n'
                    f.write(line)

            print(f"\n整合的POS数据已保存到: {pos_output_file}")

        # 保存视角类型文件
        view_type_file = self.output_dir / "image_view_type.txt"
        with open(view_type_file, 'w', encoding='utf-8') as f:
            for img_id, view_type in image_view_types:
                f.write(f"{img_id}\t{view_type}\n")

        print(f"视角类型文件已保存到: {view_type_file}")

        # 输出统计信息
        print(f"\n=== 整合完成 ===")
        print(f"总共处理图片: {global_image_id - 1} 张")
        print(f"整合POS数据: {len(integrated_pos_data)} 条")
        print(f"缺少POS数据的图片: {(global_image_id - 1) - len(integrated_pos_data)} 张")

        # 统计各视角类型数量
        view_type_count = {}
        for _, view_type in image_view_types:
            view_type_count[view_type] = view_type_count.get(view_type, 0) + 1

        print(f"视角类型分布:")
        for vt, count in sorted(view_type_count.items()):
            vt_name = "正射拍摄" if vt == 0 else f"倾斜方向{vt}"
            print(f"  类型{vt} ({vt_name}): {count} 张")

        # 按相机统计
        print(f"\n按相机分布:")
        folders = self.scan_folders()
        for folder in folders:
            images = self.get_images_in_folder(folder)
            pos_file = self.find_pos_file(folder.name)
            pos_data = self.read_pos_file(pos_file) if pos_file else None
            pos_count = len(pos_data) if pos_data is not None else 0

            view_type = self.determine_view_type(folder.name)
            vt_name = "正射" if view_type == 0 else f"倾斜{view_type}"

            print(f"  {folder.name} ({vt_name}): {len(images)} 张图片, {pos_count} 条POS数据")

        return {
            'total_images': global_image_id - 1,
            'total_pos': len(integrated_pos_data),
            'view_types': view_type_count,
            'output_dir': str(self.output_dir)
        }


def main():
    """主函数"""
    # 配置路径 - 请根据你的实际情况修改
    IMAGE_DIR = r"G:\data\chengzhen\photo"  # 影像目录（包含cam1-cam5文件夹）
    POS_DIR = r"G:\data\chengzhen\POS"  # POS数据目录（包含cam1_pos.txt等文件）
    OUTPUT_DIR = r"G:\data\chengzhen\n\1103"  # 输出目录

    # 创建整合器实例
    integrator = ImagePosIntegrator(IMAGE_DIR, POS_DIR, OUTPUT_DIR)

    # 执行整合
    try:
        results = integrator.integrate_data()
        print(f"\n整合成功完成!")
        print(f"输出目录: {results['output_dir']}")

    except Exception as e:
        print(f"整合过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
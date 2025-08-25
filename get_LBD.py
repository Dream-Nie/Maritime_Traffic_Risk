import requests
import pandas as pd
from bs4 import BeautifulSoup
import time
import re
from typing import Dict, Optional
import json
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
import os


class ShipFinderCrawler:
    def __init__(self, headless=True):
        """
        初始化爬虫
        :param headless: 是否无头模式运行浏览器
        """
        self.base_url = "https://www.shipfinder.com"
        self.driver = None
        self.headless = headless
        self.setup_driver()

    def setup_driver(self):
        """设置Chrome浏览器驱动"""
        chrome_options = Options()
        if self.headless:
            chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument(
            '--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36')
        # 添加更多选项提高稳定性
        chrome_options.add_argument('--disable-blink-features=AutomationControlled')
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)

        try:
            self.driver = webdriver.Chrome(options=chrome_options)
            # 隐藏webdriver特征
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            self.driver.implicitly_wait(10)
            print("Chrome驱动初始化成功")
        except Exception as e:
            print(f"Chrome驱动初始化失败: {e}")
            print("请确保已安装ChromeDriver")
            print("下载地址: https://chromedriver.chromium.org/")
            raise

    def search_ship_by_mmsi(self, mmsi: str) -> bool:
        """
        根据MMSI搜索船舶
        :param mmsi: 船舶MMSI号
        :return: 是否搜索成功
        """
        try:
            # 访问主页
            print(f"访问网站: {self.base_url}")
            self.driver.get(self.base_url)
            time.sleep(3)

            # 等待页面加载完成
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.ID, "txtKey"))
            )

            # 查找搜索框并输入MMSI
            search_box = self.driver.find_element(By.ID, "txtKey")

            # 清空搜索框并输入MMSI
            search_box.clear()
            time.sleep(1)
            search_box.send_keys(mmsi)
            print(f"输入MMSI: {mmsi}")
            time.sleep(2)

            # 点击搜索按钮（更稳定的方式）
            try:
                # 方法1：通过ID点击搜索按钮
                search_btn = WebDriverWait(self.driver, 10).until(
                    EC.element_to_be_clickable((By.ID, "searchBtn"))
                )
                search_btn.click()
                print("点击搜索按钮")
            except TimeoutException:
                try:
                    # 方法2：通过CSS选择器点击
                    search_btn = self.driver.find_element(By.CSS_SELECTOR, "a.search_btn")
                    search_btn.click()
                    print("通过CSS选择器点击搜索按钮")
                except:
                    # 方法3：执行JavaScript点击
                    self.driver.execute_script("searchLayer.showSearchResult();")
                    print("通过JavaScript执行搜索")

            time.sleep(5)

            # 等待搜索结果加载，检查是否找到船舶信息
            try:
                # 等待船舶信息面板出现
                WebDriverWait(self.driver, 15).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, ".ship_info, #si__length, [class*='ship']"))
                )

                # 进一步检查是否有具体的船舶数据
                try:
                    length_element = WebDriverWait(self.driver, 5).until(
                        EC.presence_of_element_located((By.ID, "si__length"))
                    )
                    print(f"✓ 成功找到船舶信息页面")
                    return True
                except TimeoutException:
                    # 如果没有找到具体的尺寸信息，可能船舶存在但信息不全
                    print(f"找到船舶但缺少详细尺寸信息: {mmsi}")
                    return False

            except TimeoutException:
                print(f"未找到MMSI {mmsi}对应的船舶信息")
                return False

        except Exception as e:
            print(f"搜索MMSI {mmsi}时出错: {e}")
            return False

    def extract_ship_dimensions(self) -> Dict[str, Optional[str]]:
        """
        从当前页面提取船舶尺寸信息
        :return: 包含长宽吃水信息的字典
        """
        dimensions = {
            'length_m': None,
            'beam_m': None,
            'draught_m': None
        }

        try:
            # 等待页面完全加载
            time.sleep(2)

            # 提取长度信息
            try:
                length_element = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located((By.ID, "si__length"))
                )
                length_text = length_element.get_attribute("title") or length_element.text
                # 提取数字部分，去掉"米"字
                length_match = re.search(r'(\d+\.?\d*)', length_text)
                if length_match:
                    dimensions['length_m'] = length_match.group(1)
                    print(f"长度: {dimensions['length_m']}米")
            except (TimeoutException, NoSuchElementException):
                print("未找到长度信息")

            # 提取宽度信息
            try:
                width_element = self.driver.find_element(By.ID, "si__width")
                width_text = width_element.get_attribute("title") or width_element.text
                # 提取数字部分，去掉"米"字
                width_match = re.search(r'(\d+\.?\d*)', width_text)
                if width_match:
                    dimensions['beam_m'] = width_match.group(1)
                    print(f"宽度: {dimensions['beam_m']}米")
            except NoSuchElementException:
                print("未找到宽度信息")

            # 提取吃水信息
            try:
                draught_element = self.driver.find_element(By.ID, "si__draught")
                draught_text = draught_element.get_attribute("title") or draught_element.text
                # 提取数字部分，去掉"米"字
                draught_match = re.search(r'(\d+\.?\d*)', draught_text)
                if draught_match:
                    dimensions['draught_m'] = draught_match.group(1)
                    print(f"吃水: {dimensions['draught_m']}米")
            except NoSuchElementException:
                print("未找到吃水信息")

            # 备用方法：如果上述方法失败，尝试查找包含尺寸信息的其他元素
            if not any(dimensions.values()):
                print("尝试备用方法提取尺寸信息...")
                # 查找所有可能的表格行
                try:
                    ship_info_elements = self.driver.find_elements(By.CSS_SELECTOR,
                                                                   "tr, td, .ship_info, [class*='info']")
                    for element in ship_info_elements:
                        text = element.text
                        if '米' in text and any(keyword in text for keyword in
                                                ['长', '宽', '吃水', 'length', 'width', 'beam', 'draft']):
                            print(f"找到可能的尺寸信息: {text}")
                            # 进一步解析文本
                            numbers = re.findall(r'(\d+\.?\d*)', text)
                            if numbers and '长' in text:
                                dimensions['length_m'] = numbers[0]
                            elif numbers and ('宽' in text or 'beam' in text.lower()):
                                dimensions['beam_m'] = numbers[0]
                            elif numbers and ('吃水' in text or 'draft' in text.lower()):
                                dimensions['draught_m'] = numbers[0]
                except Exception as e:
                    print(f"备用方法出错: {e}")

        except Exception as e:
            print(f"提取船舶尺寸信息时出错: {e}")

        return dimensions

    def process_mmsi_list(self, mmsi_list: list) -> pd.DataFrame:
        """
        处理MMSI列表，返回包含船舶尺寸信息的DataFrame
        :param mmsi_list: MMSI列表
        :return: DataFrame包含船舶信息
        """
        results = []

        for i, mmsi in enumerate(mmsi_list):
            print(f"正在处理MMSI ({i + 1}/{len(mmsi_list)}): {mmsi}")

            # 搜索船舶
            if self.search_ship_by_mmsi(str(mmsi)):
                # 提取尺寸信息
                dimensions = self.extract_ship_dimensions()

                result = {
                    'mmsi': mmsi,
                    'length_m': dimensions['length_m'],
                    'beam_m': dimensions['beam_m'],
                    'draught_m': dimensions['draught_m'],
                    'status': 'success'
                }
                print(
                    f"✓ 成功获取 {mmsi} 的信息: 长{dimensions['length_m']}m, 宽{dimensions['beam_m']}m, 吃水{dimensions['draught_m']}m")
            else:
                result = {
                    'mmsi': mmsi,
                    'length_m': None,
                    'beam_m': None,
                    'draught_m': None,
                    'status': 'failed'
                }
                print(f"✗ 未能获取 {mmsi} 的信息")

            results.append(result)

            # 添加延迟，避免请求过于频繁
            if i < len(mmsi_list) - 1:  # 最后一个不需要延迟
                time.sleep(3)

        return pd.DataFrame(results)

    def process_csv_file(self, source_path: str, dest_path: str, mmsi_column: str = 'mmsi'):
        """
        处理CSV文件，添加船舶尺寸信息并保存到新文件
        :param source_path: 源CSV文件路径
        :param dest_path: 目标CSV文件路径
        :param mmsi_column: MMSI列名
        """
        try:
            # 读取源CSV文件
            print(f"读取源文件: {source_path}")
            df = pd.read_csv(source_path)

            if mmsi_column not in df.columns:
                raise ValueError(f"CSV文件中未找到列 '{mmsi_column}'")

            print(f"源文件包含 {len(df)} 行数据")
            print(f"找到 {df[mmsi_column].nunique()} 个唯一MMSI")

            # 获取唯一的MMSI列表（去除空值）
            unique_mmsi = df[mmsi_column].dropna().unique().tolist()

            # 处理MMSI列表
            print("开始获取船舶尺寸信息...")
            dimensions_df = self.process_mmsi_list(unique_mmsi)

            # 合并数据
            print("合并数据...")
            merged_df = df.merge(
                dimensions_df[['mmsi', 'length_m', 'beam_m', 'draught_m']],
                left_on=mmsi_column,
                right_on='mmsi',
                how='left'
            )

            # 如果合并后有重复的mmsi列，删除右侧的
            if 'mmsi' in merged_df.columns and mmsi_column != 'mmsi':
                merged_df = merged_df.drop('mmsi', axis=1)

            # 确保输出目录存在
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)

            # 保存到目标文件
            merged_df.to_csv(dest_path, index=False, encoding='utf-8-sig')

            print(f"\n处理完成！")
            print(f"原始数据: {len(df)} 行")
            print(f"成功获取尺寸信息的船舶: {dimensions_df['status'].value_counts().get('success', 0)} 个")
            print(f"未能获取信息的船舶: {dimensions_df['status'].value_counts().get('failed', 0)} 个")
            print(f"结果已保存到: {dest_path}")

            return merged_df

        except Exception as e:
            print(f"处理CSV文件时出错: {e}")
            raise

    def close(self):
        """关闭浏览器驱动"""
        if self.driver:
            try:
                self.driver.quit()
                print("浏览器已关闭")
            except Exception as e:
                print(f"关闭浏览器时出错: {e}")

    def __enter__(self):
        """支持with语句"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """自动关闭资源"""
        self.close()


# 主程序
def main():
    """主函数"""
    # 文件路径配置
    SOURCE_PATH = "Data/LBD.csv"
    DEST_PATH = "Output/Enrich_myship.csv"
    MMSI_COLUMN = "mmsi"

    # 检查源文件是否存在
    if not os.path.exists(SOURCE_PATH):
        print(f"错误: 源文件 {SOURCE_PATH} 不存在")
        print("请确保文件路径正确")
        return

    try:
        # 使用with语句确保资源正确释放，设置为后台运行
        with ShipFinderCrawler(headless=True) as crawler:  # headless=True后台运行
            crawler.process_csv_file(SOURCE_PATH, DEST_PATH, MMSI_COLUMN)

    except KeyboardInterrupt:
        print("\n用户中断程序")
    except Exception as e:
        print(f"程序执行出错: {e}")


# 单独测试函数（后台运行）
def test_single_mmsi():
    """测试单个MMSI的功能 - 后台运行版本"""
    test_mmsi = "354654000"  # 使用你图片中的MMSI

    try:
        # 设置为后台运行（headless=True）
        with ShipFinderCrawler(headless=True) as crawler:
            print(f"测试MMSI: {test_mmsi}")

            if crawler.search_ship_by_mmsi(test_mmsi):
                dimensions = crawler.extract_ship_dimensions()
                print(f"提取结果: {dimensions}")
                print("测试完成！")
            else:
                print("搜索失败")

    except Exception as e:
        print(f"测试出错: {e}")


def test_search_process():
    """详细测试搜索过程 - 后台运行版本"""
    test_mmsi = "354654000"

    try:
        # 改为后台运行，避免等待用户输入
        crawler = ShipFinderCrawler(headless=True)  # 设置为True，后台运行

        print("1. 访问网站...")
        crawler.driver.get(crawler.base_url)
        time.sleep(3)

        print("2. 查找搜索框...")
        search_box = crawler.driver.find_element(By.ID, "txtKey")
        print("找到搜索框")

        print("3. 输入MMSI...")
        search_box.clear()
        search_box.send_keys(test_mmsi)
        print(f"输入完成: {test_mmsi}")

        print("4. 点击搜索按钮...")
        search_btn = crawler.driver.find_element(By.ID, "searchBtn")
        search_btn.click()
        print("搜索按钮已点击")

        print("5. 等待结果...")
        time.sleep(8)

        print("6. 查找船舶信息...")
        try:
            length_elem = crawler.driver.find_element(By.ID, "si__length")
            print(f"找到长度信息: {length_elem.text}")
        except:
            print("未找到长度信息")

        try:
            width_elem = crawler.driver.find_element(By.ID, "si__width")
            print(f"找到宽度信息: {width_elem.text}")
        except:
            print("未找到宽度信息")

        try:
            draught_elem = crawler.driver.find_element(By.ID, "si__draught")
            print(f"找到吃水信息: {draught_elem.text}")
        except:
            print("未找到吃水信息")

        # 移除用户输入等待，直接关闭浏览器
        print("测试完成，正在关闭浏览器...")
        crawler.close()

    except Exception as e:
        print(f"测试过程出错: {e}")
        import traceback
        traceback.print_exc()


# 新增：快速测试函数，完全自动化
def quick_test():
    """快速测试函数，完全自动化运行"""
    test_mmsi = "354654000"

    print(f"开始快速测试MMSI: {test_mmsi}")
    print("=" * 50)

    try:
        with ShipFinderCrawler(headless=True) as crawler:
            print("✓ 浏览器初始化完成（后台运行）")

            if crawler.search_ship_by_mmsi(test_mmsi):
                print("✓ 船舶搜索成功")
                dimensions = crawler.extract_ship_dimensions()

                print("\n提取到的船舶信息:")
                print(f"  长度: {dimensions.get('length_m', 'N/A')} 米")
                print(f"  宽度: {dimensions.get('beam_m', 'N/A')} 米")
                print(f"  吃水: {dimensions.get('draught_m', 'N/A')} 米")

                print("\n✓ 测试成功完成！")
            else:
                print("✗ 船舶搜索失败")

    except Exception as e:
        print(f"✗ 测试过程出错: {e}")
        import traceback
        traceback.print_exc()

    print("=" * 50)
    print("程序结束")


if __name__ == "__main__":
    # 使用快速测试函数，完全自动化
    # quick_test()

    # 如果要测试原来的详细过程（但是后台运行），取消下面的注释
    # test_search_process()

    # 如果要运行主程序处理CSV文件，取消下面的注释
    main()
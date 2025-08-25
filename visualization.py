import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
from datetime import datetime, timedelta
import folium
from folium.plugins import HeatMap, MarkerCluster
import warnings
from matplotlib import font_manager, rcParams
warnings.filterwarnings('ignore')

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
plt.style.use('dark_background')


class HormuzStraitVisualizer:
    """Hormuz海峡海上交通可视化分析器"""

    def __init__(self):
        self.ais_data = None
        self.ship_info = None
        self.enrich_data = None
        self.merged_data = None
        self.hormuz_bounds = {
            'lat_min': 25.0, 'lat_max': 27.0,
            'lon_min': 55.0, 'lon_max': 58.0
        }
        # 初始化中文字体属性
        self.font_prop = self.ensure_cjk_font()

    def load_data(self, ais_file=None, ship_info_file=None, enrich_file=None):
        """加载数据文件"""
        try:
            # 如果没有提供文件路径，则生成示例数据
            if ais_file is None:
                self.ais_data = self._generate_sample_ais_data()
            else:
                self.ais_data = pd.read_csv(ais_file)

            if ship_info_file is None:
                self.ship_info = self._generate_sample_ship_info()
            else:
                self.ship_info = pd.read_csv(ship_info_file)[['ship_mmsi', 'ship_size']]

            if enrich_file is None:
                self.enrich_data = self._generate_sample_enrich_data()
            else:
                self.enrich_data = pd.read_csv(enrich_file)[['mmsi', 'length_m_y', 'beam_m_y', 'draught_m_y']]

            self._merge_and_process_data()
            print("✅ 数据加载完成!")

        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            # 使用示例数据
            self.ais_data = self._generate_sample_ais_data()
            self.ship_info = self._generate_sample_ship_info()
            self.enrich_data = self._generate_sample_enrich_data()
            self._merge_and_process_data()
            print("✅ 使用示例数据继续分析")

    def _generate_sample_ais_data(self):
        """生成示例AIS数据"""
        np.random.seed(42)
        n_records = 15000

        # 生成时间序列 (2024年1月-3月)
        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 4, 1)
        dates = pd.date_range(start_date, end_date, freq='H')

        data = []
        mmsi_list = np.random.randint(354654000, 454654000, 500)

        for _ in range(n_records):
            # Hormuz海峡区域坐标
            lat = np.random.uniform(25.0, 27.0)
            lon = np.random.uniform(55.0, 58.0)

            # 添加主要航道的高密度区域
            if np.random.random() < 0.4:  # 40%在主航道
                lat = np.random.uniform(26.0, 26.5)
                lon = np.random.uniform(56.0, 57.0)

            mmsi = np.random.choice(mmsi_list)
            acqtime = np.random.choice(dates)
            speed = max(0, np.random.normal(15, 5))  # 平均15节，标准差5
            cog = np.random.uniform(0, 360)

            data.append({
                'mmsi': mmsi,
                'acqtime': acqtime,
                'cog': cog,
                'latitude': lat,
                'longitude': lon,
                'speed': speed,
                'acqtime_ymdhm': pd.Timestamp(acqtime).strftime('%Y/%m/%d %H:%M'),
                'cog_deg': int(cog),
                'speed_knot': round(speed, 1),
                'speed_mps': round(speed * 0.514, 1)
            })

        return pd.DataFrame(data)

    def _generate_sample_ship_info(self):
        """生成示例船舶TEU信息"""
        teu_categories = [1000, 2500, 5000, 8000, 12000, 18000, 24000]
        ship_data = []

        for mmsi in self.ais_data['mmsi'].unique():
            if np.random.random() < 0.3:  # 30%是集装箱船
                teu = np.random.choice(teu_categories)
                ship_data.append({'ship_mmsi': mmsi, 'ship_size': teu})

        return pd.DataFrame(ship_data)

    def _generate_sample_enrich_data(self):
        """生成示例船舶尺寸数据"""
        enrich_data = []

        for mmsi in self.ais_data['mmsi'].unique():
            length = np.random.uniform(150, 400)
            beam = np.random.uniform(20, 60)
            draught = np.random.uniform(8, 18)

            enrich_data.append({
                'mmsi': mmsi,
                'length_m_y': length,
                'beam_m_y': beam,
                'draught_m_y': draught
            })

        return pd.DataFrame(enrich_data)

    def _merge_and_process_data(self):
        """合并和处理数据"""
        # 合并数据
        self.merged_data = self.ais_data.copy()

        # 合并TEU信息
        self.merged_data = pd.merge(
            self.merged_data, self.ship_info,
            left_on='mmsi', right_on='ship_mmsi', how='left'
        )

        # 合并尺寸信息
        self.merged_data = pd.merge(
            self.merged_data, self.enrich_data,
            on='mmsi', how='left'
        )

        # 处理时间
        self.merged_data['acqtime'] = pd.to_datetime(self.merged_data['acqtime'])
        self.merged_data['month'] = self.merged_data['acqtime'].dt.month
        self.merged_data['day'] = self.merged_data['acqtime'].dt.day
        self.merged_data['hour'] = self.merged_data['acqtime'].dt.hour
        self.merged_data['date'] = self.merged_data['acqtime'].dt.date

        # 标识集装箱船
        self.merged_data['is_container'] = self.merged_data['ship_size'].notna()
        self.merged_data['vessel_type'] = self.merged_data['is_container'].map({
            True: '集装箱船', False: '其他船舶'
        })

        # 按TEU分类
        def categorize_teu(teu):
            if pd.isna(teu):
                return '非集装箱船'
            elif teu < 3000:
                return '小型(< 3K TEU)'
            elif teu < 8000:
                return '中型(3-8K TEU)'
            elif teu < 15000:
                return '大型(8-15K TEU)'
            else:
                return '超大型(>15K TEU)'

        self.merged_data['teu_category'] = self.merged_data['ship_size'].apply(categorize_teu)

        print(f"📊 合并数据统计:")
        print(f"  - 总记录数: {len(self.merged_data):,}")
        print(f"  - 船舶数量: {self.merged_data['mmsi'].nunique():,}")
        print(f"  - 集装箱船: {self.merged_data['is_container'].sum():,}")
        print(f"  - 时间范围: {self.merged_data['acqtime'].min()} 至 {self.merged_data['acqtime'].max()}")

    def create_geographic_map(self, save_path='hormuz_map.html'):
        """创建地理信息地图"""
        print("🗺️ 创建地理信息地图...")

        # 创建基础地图
        center_lat = (self.hormuz_bounds['lat_min'] + self.hormuz_bounds['lat_max']) / 2
        center_lon = (self.hormuz_bounds['lon_min'] + self.hormuz_bounds['lon_max']) / 2

        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=9,
            tiles='OpenStreetMap'
        )

        # 添加卫星图层
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='卫星图像',
            overlay=False,
            control=True
        ).add_to(m)

        # 准备热力图数据
        heat_data = self.merged_data[['latitude', 'longitude']].values.tolist()

        # 添加热力图图层
        HeatMap(
            heat_data,
            min_opacity=0.2,
            max_zoom=18,
            radius=15,
            blur=10,
            name='交通密度热力图'
        ).add_to(m)

        # 添加集装箱船标记
        container_ships = self.merged_data[self.merged_data['is_container']].copy()
        container_cluster = MarkerCluster(name='集装箱船分布')

        for _, ship in container_ships.head(500).iterrows():  # 限制标记数量以提高性能
            teu_size = ship['ship_size'] if pd.notna(ship['ship_size']) else 0

            # 根据TEU大小设置图标颜色
            if teu_size >= 15000:
                color = 'red'
                icon = 'ship'
            elif teu_size >= 8000:
                color = 'orange'
                icon = 'ship'
            elif teu_size >= 3000:
                color = 'blue'
                icon = 'ship'
            else:
                color = 'green'
                icon = 'ship'

            popup_text = f"""
            <b>MMSI:</b> {ship['mmsi']}<br>
            <b>TEU:</b> {teu_size}<br>
            <b>速度:</b> {ship['speed_knot']} 节<br>
            <b>航向:</b> {ship['cog_deg']}°<br>
            <b>时间:</b> {ship['acqtime_ymdhm']}<br>
            <b>船长:</b> {ship['length_m_y']:.1f}m<br>
            <b>船宽:</b> {ship['beam_m_y']:.1f}m
            """

            folium.Marker(
                [ship['latitude'], ship['longitude']],
                popup=folium.Popup(popup_text, max_width=200),
                tooltip=f"集装箱船 - {teu_size} TEU",
                icon=folium.Icon(color=color, icon=icon, prefix='fa')
            ).add_to(container_cluster)

        container_cluster.add_to(m)

        # 添加Hormuz海峡边界
        folium.Rectangle(
            bounds=[[self.hormuz_bounds['lat_min'], self.hormuz_bounds['lon_min']],
                    [self.hormuz_bounds['lat_max'], self.hormuz_bounds['lon_max']]],
            color='yellow',
            weight=2,
            fill=False,
            popup='Hormuz海峡分析区域'
        ).add_to(m)

        # 添加图层控制
        folium.LayerControl().add_to(m)

        # 添加图例
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 200px; height: 140px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <p><b>图例说明</b></p>
        <p><i class="fa fa-ship" style="color:red"></i> 超大型集装箱船 (>15K TEU)</p>
        <p><i class="fa fa-ship" style="color:orange"></i> 大型集装箱船 (8-15K TEU)</p>
        <p><i class="fa fa-ship" style="color:blue"></i> 中型集装箱船 (3-8K TEU)</p>
        <p><i class="fa fa-ship" style="color:green"></i> 小型集装箱船 (<3K TEU)</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))

        # 保存地图
        m.save(save_path)
        print(f"✅ 地理信息地图已保存: {save_path}")

        return m

    def create_traffic_density_heatmap(self):
        """创建交通密度热力图"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('整体交通密度分布', '集装箱船分布', '按月份分布', '按小时分布'),
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}]]
        )

        # 1. 整体交通密度
        fig.add_trace(
            go.Scatter(
                x=self.merged_data['longitude'],
                y=self.merged_data['latitude'],
                mode='markers',
                marker=dict(
                    size=3,
                    color=self.merged_data['speed'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="速度(节)", x=0.48)
                ),
                name='所有船舶',
                hovertemplate='经度: %{x}<br>纬度: %{y}<br>速度: %{marker.color}节<extra></extra>'
            ),
            row=1, col=1
        )

        # 2. 集装箱船分布
        container_data = self.merged_data[self.merged_data['is_container']]
        fig.add_trace(
            go.Scatter(
                x=container_data['longitude'],
                y=container_data['latitude'],
                mode='markers',
                marker=dict(
                    size=container_data['ship_size'] / 1000,
                    color=container_data['ship_size'],
                    colorscale='Reds',
                    showscale=True,
                    colorbar=dict(title="TEU", x=1.02)
                ),
                name='集装箱船',
                hovertemplate='经度: %{x}<br>纬度: %{y}<br>TEU: %{marker.color}<extra></extra>'
            ),
            row=1, col=2
        )

        # 3. 按月份分布
        monthly_stats = self.merged_data.groupby(['month', 'vessel_type']).size().reset_index(name='count')
        for vessel_type in monthly_stats['vessel_type'].unique():
            data = monthly_stats[monthly_stats['vessel_type'] == vessel_type]
            fig.add_trace(
                go.Scatter(
                    x=data['month'],
                    y=data['count'],
                    mode='lines+markers',
                    name=vessel_type,
                    line=dict(width=3)
                ),
                row=2, col=1
            )

        # 4. 按小时分布
        hourly_stats = self.merged_data.groupby('hour').size()
        fig.add_trace(
            go.Bar(
                x=hourly_stats.index,
                y=hourly_stats.values,
                name='小时分布',
                marker_color='lightblue'
            ),
            row=2, col=2
        )

        fig.update_layout(
            height=800,
            title_text="Hormuz海峡交通密度综合分析",
            showlegend=True,
            template='plotly_dark'
        )

        # 更新子图坐标轴标题
        fig.update_xaxes(title_text="经度", row=1, col=1)
        fig.update_yaxes(title_text="纬度", row=1, col=1)
        fig.update_xaxes(title_text="经度", row=1, col=2)
        fig.update_yaxes(title_text="纬度", row=1, col=2)
        fig.update_xaxes(title_text="月份", row=2, col=1)
        fig.update_yaxes(title_text="船舶数量", row=2, col=1)
        fig.update_xaxes(title_text="小时", row=2, col=2)
        fig.update_yaxes(title_text="记录数量", row=2, col=2)

        # fig.show()  # 注释掉以避免nbformat依赖错误
        fig.write_html("hormuz_traffic_density.html")
        print("✅ 交通密度分析图表已保存: hormuz_traffic_density.html")

        return fig

    def create_temporal_analysis(self):
        """创建时空分布分析"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('日交通量趋势', 'TEU规模时间分布', '速度分布', '航向玫瑰图'),
            specs=[[{"secondary_y": True}, {"type": "scatter"}],
                   [{"type": "histogram"}, {"type": "polar"}]]
        )

        # 1. 日交通量趋势
        daily_stats = self.merged_data.groupby(['date', 'vessel_type']).size().unstack(fill_value=0)

        fig.add_trace(
            go.Scatter(
                x=daily_stats.index,
                y=daily_stats.get('集装箱船', 0),
                name='集装箱船',
                line=dict(color='red', width=2)
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=daily_stats.index,
                y=daily_stats.get('其他船舶', 0),
                name='其他船舶',
                line=dict(color='blue', width=2),
                yaxis='y2'
            ),
            row=1, col=1
        )

        # 2. TEU规模时间分布
        container_data = self.merged_data[self.merged_data['is_container']].copy()
        fig.add_trace(
            go.Scatter(
                x=container_data['acqtime'],
                y=container_data['ship_size'],
                mode='markers',
                marker=dict(
                    size=8,
                    color=container_data['speed'],
                    colorscale='Plasma',
                    showscale=True
                ),
                name='TEU-时间',
                hovertemplate='时间: %{x}<br>TEU: %{y}<br>速度: %{marker.color}节<extra></extra>'
            ),
            row=1, col=2
        )

        # 3. 速度分布直方图
        fig.add_trace(
            go.Histogram(
                x=self.merged_data['speed_knot'],
                nbinsx=30,
                name='速度分布',
                marker_color='lightgreen',
                opacity=0.7
            ),
            row=2, col=1
        )

        # 4. 航向玫瑰图
        cog_counts = self.merged_data['cog_deg'].value_counts().sort_index()
        # 将航向分为16个方向
        cog_bins = pd.cut(self.merged_data['cog_deg'], bins=16, labels=False)
        cog_binned = self.merged_data.groupby(cog_bins).size()

        theta = np.arange(0, 360, 22.5)  # 16个方向，每个22.5度
        r = cog_binned.values if len(cog_binned) == 16 else np.zeros(16)

        fig.add_trace(
            go.Scatterpolar(
                r=r,
                theta=theta,
                fill='toself',
                name='航向分布',
                line_color='orange'
            ),
            row=2, col=2
        )

        fig.update_layout(
            height=800,
            title_text="Hormuz海峡时空分布综合分析",
            showlegend=True,
            template='plotly_dark'
        )

        # 更新极坐标图
        fig.update_polars(
            radialaxis_visible=True,
            angularaxis_direction="clockwise",
            angularaxis_rotation=90
        )

        # fig.show()
        fig.write_html("hormuz_temporal_analysis.html")
        print("✅ 时空分布分析图表已保存: hormuz_temporal_analysis.html")

        return fig

    def create_ship_statistics_dashboard(self):
        """创建船舶统计仪表板"""
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('TEU分类统计', '船舶尺寸分布', '速度vs吃水深度',
                            '月度流量统计', 'TOP 10 大型集装箱船', '交通密度热力图'),
            specs=[[{"type": "pie"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "table"}, {"type": "heatmap"}]]
        )

        # 1. TEU分类饼图
        teu_stats = self.merged_data['teu_category'].value_counts()
        fig.add_trace(
            go.Pie(
                labels=teu_stats.index,
                values=teu_stats.values,
                name="TEU分类",
                hole=0.4,
                textinfo='label+percent'
            ),
            row=1, col=1
        )

        # 2. 船舶尺寸散点图
        fig.add_trace(
            go.Scatter(
                x=self.merged_data['length_m_y'],
                y=self.merged_data['beam_m_y'],
                mode='markers',
                marker=dict(
                    size=8,
                    color=self.merged_data['draught_m_y'],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="吃水(m)")
                ),
                name='船舶尺寸',
                hovertemplate='船长: %{x}m<br>船宽: %{y}m<br>吃水: %{marker.color}m<extra></extra>'
            ),
            row=1, col=2
        )

        # 3. 速度vs吃水深度
        fig.add_trace(
            go.Scatter(
                x=self.merged_data['speed_knot'],
                y=self.merged_data['draught_m_y'],
                mode='markers',
                marker=dict(
                    size=6,
                    color='red' if 'is_container' in self.merged_data.columns
                    else 'blue',
                    opacity=0.6
                ),
                name='速度vs吃水',
                hovertemplate='速度: %{x}节<br>吃水: %{y}m<extra></extra>'
            ),
            row=2, col=1
        )

        # 4. 月度流量柱状图
        monthly_flow = self.merged_data.groupby(['month', 'vessel_type']).size().unstack(fill_value=0)

        for vessel_type in monthly_flow.columns:
            fig.add_trace(
                go.Bar(
                    x=monthly_flow.index,
                    y=monthly_flow[vessel_type],
                    name=f'{vessel_type}-月度',
                    opacity=0.8
                ),
                row=2, col=2
            )

        # 5. TOP 10 大型集装箱船表格
        container_ships = self.merged_data[self.merged_data['is_container']].copy()
        top_ships = container_ships.nlargest(10, 'ship_size')[
            ['mmsi', 'ship_size', 'length_m_y', 'beam_m_y', 'speed_knot']
        ].round(1)

        fig.add_trace(
            go.Table(
                header=dict(
                    values=['MMSI', 'TEU', '船长(m)', '船宽(m)', '速度(节)'],
                    fill_color='paleturquoise',
                    align='left'
                ),
                cells=dict(
                    values=[top_ships[col] for col in top_ships.columns],
                    fill_color='lavender',
                    align='left'
                )
            ),
            row=3, col=1
        )

        # 6. 地理密度热力图
        # 创建网格密度
        lat_bins = np.linspace(self.hormuz_bounds['lat_min'], self.hormuz_bounds['lat_max'], 20)
        lon_bins = np.linspace(self.hormuz_bounds['lon_min'], self.hormuz_bounds['lon_max'], 20)

        H, lat_edges, lon_edges = np.histogram2d(
            self.merged_data['latitude'],
            self.merged_data['longitude'],
            bins=[lat_bins, lon_bins]
        )

        fig.add_trace(
            go.Heatmap(
                z=H,
                x=lon_edges[:-1],
                y=lat_edges[:-1],
                colorscale='Hot',
                showscale=True,
                hovertemplate='经度: %{x}<br>纬度: %{y}<br>密度: %{z}<extra></extra>'
            ),
            row=3, col=2
        )

        fig.update_layout(
            height=1200,
            title_text="Hormuz海峡船舶统计综合仪表板",
            showlegend=True,
            template='plotly_dark'
        )

        # 更新坐标轴标题
        fig.update_xaxes(title_text="船长 (m)", row=1, col=2)
        fig.update_yaxes(title_text="船宽 (m)", row=1, col=2)
        fig.update_xaxes(title_text="速度 (节)", row=2, col=1)
        fig.update_yaxes(title_text="吃水 (m)", row=2, col=1)
        fig.update_xaxes(title_text="月份", row=2, col=2)
        fig.update_yaxes(title_text="船舶数量", row=2, col=2)
        fig.update_xaxes(title_text="经度", row=3, col=2)
        fig.update_yaxes(title_text="纬度", row=3, col=2)

        # fig.show()
        fig.write_html("hormuz_statistics_dashboard.html")
        print("✅ 船舶统计仪表板已保存: hormuz_statistics_dashboard.html")

        return fig


    def ensure_cjk_font(custom_font_path: str | None = None):
        """
        Ensure Matplotlib uses a font with Chinese glyphs.
        If you have a local TTF/OTF (e.g., NotoSansCJKsc-Regular.otf), pass its path.
        Returns a FontProperties object or None.
        """
        candidates = [
            # Windows first
            "Microsoft YaHei",
            "SimHei",
            # macOS
            "PingFang SC",
            "Heiti SC",
            # Cross-platform open fonts (install if missing)
            "Noto Sans CJK SC",
            "Source Han Sans SC",
            # Large coverage fallback
            "Arial Unicode MS",
            "DejaVu Sans",  # last resort; may not have CJK
        ]

        if custom_font_path:
            try:
                font_manager.fontManager.addfont(custom_font_path)
                fp = font_manager.FontProperties(fname=custom_font_path)
                rcParams["font.family"] = fp.get_name()
                return fp
            except Exception:
                pass  # continue to system search

        # Try candidates by name
        for name in candidates:
            try:
                path = font_manager.findfont(name, fallback_to_default=False)
                fp = font_manager.FontProperties(fname=path)
                rcParams["font.family"] = fp.get_name()
                return fp
            except Exception:
                continue

        # Final fallback: set sans-serif preference; warn user
        rcParams["font.sans-serif"] = candidates
        print(
            "⚠️ 未找到可靠的中文字体，可能出现文字方块。建议安装 'Noto Sans CJK SC' 或 'Microsoft YaHei' 并在 ensure_cjk_font 中指定路径。")
        return None

    def create_matplotlib_summary(self):
        """创建matplotlib总结图表（修正版：中文字体与布局不丢字）"""
        plt.style.use('dark_background')
        fig, axes = plt.subplots(2, 3, figsize=(21, 12), constrained_layout=True)

        # Super-title (reserve space; constrained_layout handles it)
        fig.suptitle('Hormuz海峡海上交通综合分析报告',
                     fontsize=20, fontweight='bold',
                     fontproperties=self.font_prop)

        # 1) 交通密度散点图
        ax1 = axes[0, 0]
        sc = ax1.scatter(
            self.merged_data['longitude'],
            self.merged_data['latitude'],
            c=self.merged_data['speed_knot'],
            s=18, alpha=0.7, cmap='plasma'
        )
        ax1.set_title('地理位置分布（颜色=速度）', fontproperties=self.font_prop)
        ax1.set_xlabel('经度', fontproperties=self.font_prop)
        ax1.set_ylabel('纬度', fontproperties=self.font_prop)
        cbar1 = plt.colorbar(sc, ax=ax1)
        cbar1.set_label('速度（节）', fontproperties=self.font_prop)

        # 2) 24 小时分布
        ax2 = axes[0, 1]
        hourly_stats = self.merged_data.groupby('hour').size()
        bars = ax2.bar(hourly_stats.index, hourly_stats.values, color='#8ecae6', alpha=0.9)
        ax2.set_title('24 小时交通分布', fontproperties=self.font_prop)
        ax2.set_xlabel('小时', fontproperties=self.font_prop)
        ax2.set_ylabel('记录数量', fontproperties=self.font_prop)
        ax2.grid(True, alpha=0.3)

        peak_hour = int(hourly_stats.idxmax())
        peak_value = int(hourly_stats.max())
        ax2.annotate(f'峰值：{peak_hour} 时\n{peak_value} 条记录',
                     xy=(peak_hour, peak_value),
                     xytext=(peak_hour + 1, peak_value + max(50, peak_value * 0.05)),
                     arrowprops=dict(arrowstyle='->', color='red', lw=2),
                     fontsize=10, color='red', fontweight='bold',
                     fontproperties=self.font_prop)

        # 3) TEU 分布饼图
        ax3 = axes[0, 2]
        teu_stats = self.merged_data['teu_category'].value_counts()
        colors = ['#ef476f', '#ffd166', '#06d6a0', '#118ab2', '#8338ec']
        wedges, texts, autotexts = ax3.pie(
            teu_stats.values,
            labels=teu_stats.index,
            autopct='%1.1f%%',
            colors=colors[:len(teu_stats)],
            startangle=90,
            textprops={'color': 'white', 'fontproperties': self.font_prop}
        )
        # Ensure label font for all text objects
        for t in texts + autotexts:
            t.set_fontproperties(self.font_prop)
        ax3.set_title('TEU 容量分类分布', fontproperties=self.font_prop)

        # 4) 速度分布直方图
        ax4 = axes[1, 0]
        n, bins, patches = ax4.hist(
            self.merged_data['speed_knot'],
            bins=30, color='#90ee90', alpha=0.75, edgecolor='black'
        )
        ax4.set_title('船舶速度分布', fontproperties=self.font_prop)
        ax4.set_xlabel('速度（节）', fontproperties=self.font_prop)
        ax4.set_ylabel('频次', fontproperties=self.font_prop)
        mean_speed = self.merged_data['speed_knot'].mean()
        ax4.axvline(mean_speed, color='red', linestyle='--', linewidth=2,
                    label=f'平均速度：{mean_speed:.1f} 节')
        leg = ax4.legend()
        for txt in leg.get_texts():
            txt.set_fontproperties(self.font_prop)
        ax4.grid(True, alpha=0.3)

        # 5) 月度趋势
        ax5 = axes[1, 1]
        monthly_stats = self.merged_data.groupby(['month', 'vessel_type']).size().unstack(fill_value=0)
        for vessel_type in monthly_stats.columns:
            ax5.plot(monthly_stats.index, monthly_stats[vessel_type],
                     marker='o', linewidth=3, markersize=7, label=vessel_type)
        ax5.set_title('月度交通量趋势', fontproperties=self.font_prop)
        ax5.set_xlabel('月份', fontproperties=self.font_prop)
        ax5.set_ylabel('船舶数量', fontproperties=self.font_prop)
        ax5.set_xticks([1, 2, 3])
        ax5.set_xticklabels(['1月', '2月', '3月'], fontproperties=self.font_prop)
        leg2 = ax5.legend()
        for txt in leg2.get_texts():
            txt.set_fontproperties(self.font_prop)
        ax5.grid(True, alpha=0.3)

        # 6) 船舶尺寸 vs TEU
        ax6 = axes[1, 2]
        container_data = self.merged_data[self.merged_data['is_container']].copy()
        sc2 = ax6.scatter(
            container_data['length_m_y'],
            container_data['ship_size'],
            c=container_data['beam_m_y'],
            s=65, alpha=0.75, cmap='viridis'
        )
        ax6.set_title('集装箱船：船长 vs TEU（颜色=船宽）', fontproperties=self.font_prop)
        ax6.set_xlabel('船长（m）', fontproperties=self.font_prop)
        ax6.set_ylabel('TEU 容量', fontproperties=self.font_prop)
        cbar2 = plt.colorbar(sc2, ax=ax6)
        cbar2.set_label('船宽（m）', fontproperties=self.font_prop)
        ax6.grid(True, alpha=0.3)

        # Save without clipping and with correct facecolor
        fig.savefig(
            'hormuz_maritime_analysis.png',
            dpi=300,
            bbox_inches='tight',
            facecolor=fig.get_facecolor(),
            edgecolor='none'
        )
        print("✅ matplotlib 综合分析图表已保存：hormuz_maritime_analysis.png")

        return fig

    def generate_statistics_report(self):
        """生成统计报告"""
        print("\n" + "=" * 80)
        print("📊 HORMUZ海峡海上交通统计报告")
        print("=" * 80)

        # 基本统计
        total_records = len(self.merged_data)
        unique_ships = self.merged_data['mmsi'].nunique()
        container_ships = self.merged_data['is_container'].sum()
        container_ship_count = self.merged_data[self.merged_data['is_container']]['mmsi'].nunique()

        print(f"\n🚢 基本统计信息:")
        print(f"  • 总AIS记录数: {total_records:,} 条")
        print(f"  • 船舶总数: {unique_ships:,} 艘")
        print(f"  • 集装箱船记录: {container_ships:,} 条")
        print(f"  • 集装箱船数量: {container_ship_count:,} 艘")
        print(f"  • 集装箱船占比: {container_ship_count / unique_ships * 100:.1f}%")

        # 时间统计
        date_range = self.merged_data['acqtime'].max() - self.merged_data['acqtime'].min()
        print(f"\n📅 时间统计:")
        print(f"  • 数据时间跨度: {date_range.days} 天")
        print(f"  • 开始时间: {self.merged_data['acqtime'].min()}")
        print(f"  • 结束时间: {self.merged_data['acqtime'].max()}")

        # 交通流量统计
        hourly_stats = self.merged_data.groupby('hour').size()
        peak_hour = hourly_stats.idxmax()
        peak_traffic = hourly_stats.max()
        low_hour = hourly_stats.idxmin()
        low_traffic = hourly_stats.min()

        print(f"\n🕐 交通流量分析:")
        print(f"  • 交通高峰时段: {peak_hour}:00 ({peak_traffic} 条记录)")
        print(f"  • 交通低谷时段: {low_hour}:00 ({low_traffic} 条记录)")
        print(f"  • 峰谷比: {peak_traffic / low_traffic:.1f}:1")

        # TEU统计
        if self.merged_data['ship_size'].notna().any():
            avg_teu = self.merged_data['ship_size'].mean()
            max_teu = self.merged_data['ship_size'].max()
            min_teu = self.merged_data['ship_size'].min()

            print(f"\n📦 集装箱船TEU分析:")
            print(f"  • 平均TEU: {avg_teu:.0f}")
            print(f"  • 最大TEU: {max_teu:.0f}")
            print(f"  • 最小TEU: {min_teu:.0f}")

            # TEU分类统计
            teu_stats = self.merged_data['teu_category'].value_counts()
            print(f"  • TEU分类分布:")
            for category, count in teu_stats.items():
                percentage = count / len(self.merged_data) * 100
                print(f"    - {category}: {count:,} ({percentage:.1f}%)")

        # 速度统计
        avg_speed = self.merged_data['speed_knot'].mean()
        max_speed = self.merged_data['speed_knot'].max()

        print(f"\n⚡ 船舶速度分析:")
        print(f"  • 平均速度: {avg_speed:.1f} 节")
        print(f"  • 最高速度: {max_speed:.1f} 节")

        # 地理范围统计
        lat_range = self.merged_data['latitude'].max() - self.merged_data['latitude'].min()
        lon_range = self.merged_data['longitude'].max() - self.merged_data['longitude'].min()

        print(f"\n🌍 地理范围分析:")
        print(
            f"  • 纬度范围: {self.merged_data['latitude'].min():.3f}° - {self.merged_data['latitude'].max():.3f}° (跨度 {lat_range:.3f}°)")
        print(
            f"  • 经度范围: {self.merged_data['longitude'].min():.3f}° - {self.merged_data['longitude'].max():.3f}° (跨度 {lon_range:.3f}°)")

        # 月度分布
        monthly_dist = self.merged_data.groupby('month').size()
        print(f"\n📈 月度分布:")
        months = {1: '1月', 2: '2月', 3: '3月'}
        for month, count in monthly_dist.items():
            month_name = months.get(month, f'{month}月')
            percentage = count / total_records * 100
            print(f"  • {month_name}: {count:,} 条记录 ({percentage:.1f}%)")

        print("\n" + "=" * 80)

        # 返回统计字典
        stats_dict = {
            'total_records': total_records,
            'unique_ships': unique_ships,
            'container_ships': container_ship_count,
            'peak_hour': peak_hour,
            'avg_speed': avg_speed,
            'avg_teu': avg_teu if self.merged_data['ship_size'].notna().any() else None
        }

        return stats_dict

    def create_comprehensive_analysis(self, save_files=True):
        """创建完整的分析报告"""
        print("🚀 开始创建Hormuz海峡海上交通综合分析...")

        # 1. 生成统计报告
        stats = self.generate_statistics_report()

        # 2. 创建地理信息地图
        if save_files:
            self.create_geographic_map()

        # 3. 创建交通密度分析
        self.create_traffic_density_heatmap()

        # 4. 创建时空分布分析
        self.create_temporal_analysis()

        # 5. 创建统计仪表板
        self.create_ship_statistics_dashboard()

        # 6. 创建matplotlib总结图
        self.create_matplotlib_summary()

        print("\n✅ 所有可视化图表创建完成！")
        print("\n📁 生成的文件列表:")
        if save_files:
            print("  • hormuz_map.html - 交互式地理信息地图")
        print("  • hormuz_traffic_density.html - 交通密度分析")
        print("  • hormuz_temporal_analysis.html - 时空分布分析")
        print("  • hormuz_statistics_dashboard.html - 统计仪表板")
        print("  • hormuz_maritime_analysis.png - matplotlib综合图表")

        return stats


def main():
    """主函数 - 运行完整分析"""
    # 创建可视化器实例
    visualizer = HormuzStraitVisualizer()

    # 加载数据 (如果有实际文件，请提供路径)
    # visualizer.load_data(
    #     ais_file="./Output/merged_AIS.csv",
    #     ship_info_file="Data/集装箱船信息.csv",
    #     enrich_file="Output/Enrich_myship.csv"
    # )

    # 使用示例数据
    visualizer.load_data()

    # 创建完整分析
    stats = visualizer.create_comprehensive_analysis(save_files=True)

    print(f"\n🎉 Hormuz海峡海上交通分析完成！")
    print(f"📊 关键指标: {stats['unique_ships']}艘船舶, {stats['container_ships']}艘集装箱船")

    return visualizer


# 运行分析
if __name__ == "__main__":
    visualizer = main()
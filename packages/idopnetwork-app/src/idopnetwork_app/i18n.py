"""Two-language UI switch (中文 / English).

The choice lives in one segmented control in the sidebar and is mirrored into the
`lang` query parameter, so a shared URL keeps its language.

Module names (Curve Fitting / FunClu / NetRecon / NetAnal) are proper nouns and stay
untranslated; everything descriptive goes through `t()`.
"""
from __future__ import annotations

import streamlit as st

DEFAULT = "en"
OPTIONS = {"en": "English", "zh": "中文"}

STRINGS: dict[str, dict[str, str]] = {
    "zh": {
        "sidebar.logo.alt": "idopNetwork 标识",
        "home.hero.suffix": "计算平台",
        "home.hero.figure.alt": "多层网络示意图：M1、M2、M3 三层节点与有向边",
        "home.profile.photo.alt": "邬荣领教授肖像",
        "home.hero.intro": (
            "idopNetwork 是一套基于 <b>邬荣领教授</b> 提出的统计力学框架构建的复杂系统分析体系。"
            "通过将静态的观测数据映射到高维拓扑空间，我们能够突破传统统计学的局限，"
            "实现对系统内部运作机理的深度还原。"
        ),
        "home.section.modules": "核心计算模块",
        "home.section.papers": "代表性学术成果",
        "home.module.entry": "进入 →",
        "home.module.curve_fitting.title": "曲线拟合 (Curve Fitting)",
        "home.module.curve_fitting.desc": (
            "基于生态位理论与异速生长定律，实现静态数据的拟动态幂律曲线转化，"
            "为后续微分方程的构建提供底层数学基础。"
        ),
        "home.module.funclu.title": "功能聚类 (FunClu)",
        "home.module.funclu.desc": "通过多元高斯混合模型实现功能模块聚类，降低高维网络解析复杂度。",
        "home.module.netrecon.title": "idop网络重构 (NetRecon)",
        "home.module.netrecon.desc": (
            "基于进化博弈论构建微分方程，通过带约束多任务稀疏回归，求解变量自身表达与交互效应，"
            "构建动态个性化复杂网络。"
        ),
        "home.module.netanal.title": "idop网络解析 (NetAnal)",
        "home.module.netanal.desc": (
            "采用 GLMY 拓扑同调方法解析动态网络高阶结构，追踪连通分量、环、腔等拓扑特征随过滤阈值的变化。"
        ),
        "home.profile.role": "BIMSA 副院长 / 首席科学家",
        "home.profile.name": "邬荣领 教授",
        "home.profile.link": "查看个人主页",
        "home.profile.url": "https://www.bimsa.cn/zh-CN/detail/ronglingwu.html",
        "home.papers.aria": "按年份浏览学术成果",
        "home.badge.informative": "将复杂数据转化为可解释的生物/物理逻辑",
        "home.badge.dynamic": "刻画系统随时间与环境变化的演化轨迹",
        "home.badge.omnidirectional": "覆盖从分子到表型的全尺度互作网络",
        "home.badge.personalized": "生成针对单样本或个体的特异性精准分析",
        "home.footer": "复杂系统拓扑统计理论及应用北京市重点实验室 北京雁栖湖应用数学研究院 idopNetwork v2.0",
        "funclu.overview": "数据概览",
        "funclu.prepare_failed": "数据准备失败：{error}",
        "funclu.metric.conditions": "条件数",
        "funclu.metric.features": "共有特征数",
        "funclu.metric.timepoints": "时间点总数",
        "funclu.per_condition": "各条件汇总",
        "funclu.shared_features": "各条件共有特征（{n}）",
        "funclu.select_condition": "选择要预览的条件：",
        "funclu.preview_caption": "`{cond}` 的前 5 行 × 5 列：",
        "funclu.settings": "FunClu 参数设置",
        "funclu.run_em": "运行 EM 拟合",
        "funclu.em_failed": "EM 拟合失败：{error}",
        "funclu.em_done": "完成：converged={c}，iters={i}/{m}，log-lik={l}，BIC={b}",
        "funclu.cluster_sizes_weights": "**簇规模与权重（EM 后）**",
        "funclu.cluster_profiles": "**簇轮廓**",
        "funclu.need_em": "请先在相邻标签页运行 EM 拟合。",
        "funclu.export_failed": "FunClu-K 导出失败：{error}",
        "funclu.export_contents": "**导出内容**",
        "funclu.export_list": "- `labels.csv`：特征到簇的标签。\n- `cluster_sizes.csv`：每个簇的特征数量。\n- `cluster_members/<condition>/M*_curve_sample.csv`：每个簇、每个条件的全部成员曲线。\n- `cluster_members/<condition>/M*_quasi_dynamic.csv`：供多层 NetRecon 使用的成员响应变量。\n- `cluster_centers/<condition>/cluster_center_curve_sample.csv`：由 `FunClu.get_cluster_curves()` 生成的簇中心曲线。\n- `cluster_centers/<condition>/cluster_center_quasi_dynamic.csv`：由成员 quasi_dynamic 聚合得到的簇级响应变量。",
        "funclu.download_zip": "下载 FunClu-K 导出 ZIP",
        "funclu.bic_settings": "BIC 扫描设置",
        "funclu.advanced": "高级设置",
        "funclu.help.scan": "从 2 扫到 int(sqrt(n))，寻找类似肘部的 BIC 局部极小值，取最左侧候选作为最优 K。",
        "funclu.help.seeds": "每个 K 用多个连续随机种子运行并汇总 BIC/SI，降低局部最优噪声。",
        "funclu.help.aggregation": "中位数对偶发失败或较差局部最优更稳健；均值对全部运行更敏感。",
        "funclu.help.min_size": "簇规模小于该阈值的 K 仍保留在表中，但会尽量排除在主 BIC 推荐之外。",
        "funclu.try_default": "尝试默认最优 K",
        "funclu.run_bic": "运行 BIC 分析",
        "funclu.no_elbow": "未找到肘部形态的 BIC 局部极小值，因此不会标记「尝试默认最优 K」。可再运行一次 BIC 分析。",
        "funclu.min_size_violated": "没有 K 满足最小簇规模约束，改为展示无约束的 BIC 最小值。",
        "funclu.bic_failed": "BIC 扫描失败：{error}",
        "funclu.best_k": "最优 K 建议",
        "funclu.metric.recommended": "推荐 K",
        "funclu.metric.raw_bic_k": "原始 BIC 的 K",
        "funclu.metric.si": "SI @ 推荐 K",
        "funclu.metric.min_size": "最小簇规模",
        "funclu.metric.converged": "是否收敛",
        "funclu.best_si_caption": "在合格行中按 SI 的最优 K：{label}（{value}）",
        "funclu.elbow_plot": "BIC 肘部图",
        "funclu.seed_note": "此结果与随机种子有关，不同种子可能得到不同结果。",
        "funclu.results_table": "结果表",
        "funclu.need_bic": "请先在相邻标签页运行 BIC 分析。",
        "funclu.export_csv": "导出 BIC 结果为 CSV",
        "funclu.download_bic": "下载 BIC 结果（CSV）",
        "funclu.tab.summary": "概览",
        "funclu.strip": "共 {n} 个条件 · {f} 个特征 · {tp} 个时间点",
        "funclu.em.empty": "运行后在此显示：聚类规模与权重、mu/cov 参数表、各条件中心曲线。",
        "funclu.bic.empty": "运行后在此显示：BIC 曲线、最优 K 与各 K 的拟合状态。",
        "funclu.status.title": "运行状态",
        "funclu.status.dataset": "数据集",
        "funclu.status.shape": "条件 × 特征",
        "funclu.status.k": "EM 聚类数",
        "funclu.status.bic": "BIC 最优 K",
        "funclu.status.none": "尚未运行",
        "funclu.metric.per_condition": "每条件：{v}",
        "funclu.tab.data": "数据",
        "funclu.upload.change": "更换文件",
        "funclu.tab.detail": "明细",
        "funclu.preview.title": "数据预览",
        "funclu.tab.export": "导出",
        "funclu.col.condition": "条件",
        "funclu.col.timepoints": "时间点",
        "funclu.col.shape": "形状（特征 × 时间）",
        "funclu.col.time_min": "时间最小值",
        "funclu.col.time_max": "时间最大值",
        "funclu.col.feature": "特征名",
        "guidance.title": "**这一步需要 `{file}`**",
        "guidance.step2": "在该页下载 `{file}`",
        "guidance.step3": "回到本页，把它拖进上面的上传框",
        "guidance.go": "去 {label} →",
        "funclu.init.title": "数据初始化",
        "funclu.upload.label": "请上传文件",
        "funclu.upload.help": "上传 Curve Fitting 导出的 ZIP：Export Result → Export ZIP → curve_fitting_export.zip（单个文件）。",
        "funclu.upload.failed": "读取 ZIP 失败：{error}",
        "funclu.need_upload": "请先在「数据」标签页上传数据。",
        "funclu.chart.failed": "簇轮廓图生成失败：{error}",
        "funclu.chart.data_mb": "图表数据 {mb:.2f} MB",
        "funclu.chart.member_cap_note": "（已把每簇成员曲线降至 {cap} 条以控制在浏览器上限内）",
        "funclu.chart.iframe_failed": "图表渲染失败：{error}",
        "funclu.need.step1": "在 Curve Fitting 页上传观测数据，点击 Run Fitting 完成拟合",
        "netrecon.single.step1": "在 Curve Fitting 页上传观测数据，点击 Run Fitting 完成拟合",
        "netrecon.multi.step1": "在 FunClu 页的 FunClu-K 标签完成聚类并导出",
        "netrecon.multilayer_overview.tab": "多层网总图",
        "netrecon.multilayer_overview.caption": "每列对应一个条件，首行显示模块间网络，下方显示所选模块的内部网络。",
        "netrecon.multilayer_overview.conditions": "显示的条件",
        "netrecon.multilayer_overview.modules": "显示的模块",
        "netrecon.multilayer_overview.draw": "绘制多层网总图",
        "netrecon.multilayer_overview.rendering": "正在绘制多层网络总图…",
        "netrecon.multilayer_overview.title": "双层 IDOP 网络",
        "netrecon.multilayer_overview.inter": "模块间",
        "netrecon.multilayer_overview.empty": "无数据",
        "netrecon.multilayer_overview.noEdges": "无连边",
        "netrecon.multilayer_overview.positive": "正权重",
        "netrecon.multilayer_overview.negative": "负权重",
        "netrecon.multilayer_overview.lock": "锁定布局",
        "netrecon.multilayer_overview.nodeSize": "节点大小",
        "netrecon.multilayer_overview.curvature": "连线曲率",
        "netrecon.multilayer_overview.labelSize": "标签大小",
        "netrecon.multilayer_overview.reset": "重置布局",
        "netrecon.multilayer_overview.zoom": "缩放",
        "netrecon.multilayer_overview.threshold": "最低绝对边权（占该行最大值的比例）",
        "netrecon.multilayer_overview.svg": "下载 SVG",
        "netrecon.multilayer_overview.html": "下载交互 HTML",
        "netrecon.multilayer_overview.lockedHint": "布局已锁定。再次点击「锁定布局」即可恢复拖动。",
        "netrecon.multilayer_overview.editingHint": "在各格内拖动节点，也可用 Tab 选中节点后按方向键移动。",
        "netrecon.multilayer_overview.no_results": "本次构网没有可绘制的网络。",
        "netrecon.multilayer_overview.failed": "绘制总图失败：{error}",
        "netanal.step1": "在 NetRecon 页完成网络构建（单层，或多层），两种导出都可上传",
        "fitting.intake.title": "导入观测数据",
        "fitting.example.expander": "下载示例数据与使用说明",
        "fitting.intake.caption": "支持多个 CSV 文件。第一列为样本或时间索引，其余列为分析特征。",
        "fitting.settings.title": "分析设置",
        "fitting.results.title": "分析结果",
        "fitting.example.microbiome": "Boechera stricta 叶际/根际微生物组数据（88 对样本 × 84 核心 OTU，Wagner et al., 2016）。可一键加载或下载 ZIP，选择 Quasi-dynamic 进行拟合。",
        "fitting.example.microbiome.btn": "下载微生物组示例 ZIP",
        "fitting.example.microbiome.file": "boechera_microbiome_example.zip",
        "fitting.example.microbiome.load": "一键加载微生物组示例",
        "fitting.example.ecg.load": "一键加载 100 Hz ECG 示例",
        "fitting.example.loaded": "已加载内置示例：**{label}**（{count} 个文件）。点击下方 `Run Fitting` 即可运行。",
        "fitting.example.clear": "清除示例",
        "fitting.example.education": "教育数据已匿名化。解压后上传 CSV，选择 Quasi-dynamic 进行拟合。",
        "fitting.example.ecg": "12 导联、1000 个采样点。选择 Dynamic 去噪，建网时选择 idopECG(4)，采样率保持 100 Hz。",
        "fitting.mode.quasi": "静态数据 → 列变换 → 按行和排序成拟动态序列 → 幂律拟合。",
        "fitting.mode.dynamic": (
            "时间序列（如 12 导联 ECG）→ 逐通道 SWT 平稳小波软阈值去噪；"
            "去噪后的波形可直接用于建网页的「Fourier + Legendre（动态 idop）」算法。"
        ),
        "fitting.dynamic.note": "Dynamic 模式下导出沿用同一套三表契约，但含义为：quasi_dynamic = 原始波形，curve_sample = SWT 去噪后波形，curve_params = 每个通道的小波/层数/sigma/阈值诊断。",
        "fitting.results.empty": "上传数据并点击 Run Fitting 后，结果会出现在这里。",
        "fitting.metrics.compact": "{fitted} 特征 · {rows} 行 · {samples} 个采样点",
        "fitting.status.quasi": "{files} 个文件 · 变换 {first} → {second} · {samples} 个采样点 · 去除前 {trim}%",
        "fitting.status.dynamic": "{files} 个文件 · SWT {wavelet}，{level} 层，α={alpha}",
        "fitting.results.for": "结果文件",
        "fitting.download.zip": "下载拟合结果 ZIP",
        "fitting.transforms.hint": (
            "变换按顺序执行，None 跳过该步。Z_min_add1 把每列抬到最小值为 1；"
            "行按 log1p 之和排序、过滤出正索引，再按比例截去前几行。"
        ),
        "fitting.example.education.btn": "下载 7 科成绩 ZIP",
        "fitting.example.education.file": "education_example.zip",
        "fitting.example.ecg.btn": "下载 100 Hz ECG CSV",
        "fitting.example.ecg.file": "ecg_100hz_12lead.csv",
        "fitting.error.duplicate_filename": "上传文件名不能重复，请重命名后重试。",
        "fitting.help.swt_wavelet": "SWT 小波基；ECG 常用 rbio3.9。",
        "fitting.help.swt_level": "分解层数上限；实际取 min(level, swt_max_level(N))。",
        "fitting.help.swt_alpha": (
            "阈值系数：threshold = alpha · sigma · sqrt(2 log N)，soft 阈值，"
            "sigma 由最细层细节系数的 MAD/0.6745 估计。"
        ),
        "fitting.error.failed": "{name} 拟合失败：{error}",
        "fitting.ecg.sampling_rate": "ECG 采样率 (Hz)",
        "fitting.ecg.sampling_rate_help": "有 time 时间索引时直接使用该时间；否则按此采样率生成秒单位横轴。",
        "fitting.feature.search": "搜索特征（名称包含，留空为全部）",
        "fitting.feature.page": "特征分页（每页 {window} 个）",
        "fitting.feature.matched": "匹配 {matched} / {total} 个特征；本次只加载当前页的 {shown} 个，绘图组件内还可按网格分页浏览。",
        "fitting.feature.panel_hint": "共 {count} 个 Feature；在图表左侧面板的「特征」里勾选要显示的面板，Rows × Cols 决定每页容量。",
        "fitting.preview.truncated": "表格预览仅显示前 {rows} 行 × {cols} 列（共 {total_rows} 行 × {total_cols} 列）；完整数据请用下方下载。",
        "ecg.fit.caption": "idopECG：每通道一张图，上图为全程，下图放大前 250 个采样点；横轴为秒。",
        "ecg.fit.select_one": "请选择至少一个 Feature。",
        "ecg.fit.error": "ECG 拟合图：{error}",
        "ecg.effect.start": "展示起始时间（相对记录起点，秒）",
        "ecg.effect.duration": "展示时长（秒）",
        "ecg.effect.caption": "idopECG：黑色为 SWT 信号，蓝色为总效应，红色为独立效应；各交互效应分别着色。下方每个分量独立成图。仅截取显示窗口，不重新拟合、归一化或重置积分初值。",
        "ecg.effect.prompt": "选择目标通道和展示窗口，点击 Run Effect Decomposition Plot。",
        "ecg.effect.error": "ECG 效应分解图：{error}",
        "netrecon.algo.asgl": "ASGL + BIC（默认）",
        "netrecon.algo.static": "LASSO + ODE（静态 idop）",
        "netrecon.algo.dynamic": "idopECG(4)（动态 / Shapley）",
        "netrecon.algo.label": "建网算法",
        "netrecon.algo.label_ml": "建网算法（多层）",
        "netrecon.algo.help": (
            "• ASGL + BIC：默认路线（基函数列上沿 alpha 路径的单次 LASSO + cvxpy 约束分解 + max_order 的 BIC 网格）。\n"
            "• LASSO + ODE：与上一条共用求解流程，将交叉边选边器换成原始数据上的多窗口 LASSO（频率阈值）。\n"
            "• idopECG(4)：动态数据路线，自效应用积分 Fourier 基、交叉效应用来源信号 Legendre 基，"
            "整段序列上做交互项优先的正交化与 Shapley 分摊，按能量份额计算边权。适用于 Curve Fitting 页 Dynamic（SWT 去噪）模式产出的波形。"
        ),
        "netrecon.help.max_order": (
            "ASGL：BIC 在 1..该值之间选 max_order。"
            "LASSO + ODE：作为基函数阶数 basis_order（每源 basis_order+1 个积分 Legendre 基）。"
            "动态路线为来源信号 Legendre 阶数，默认 3。"
        ),
        "netrecon.help.adj_agg": "动态路线固定为 sign × 能量份额；原始 weight 与独立 sign 一并导出。静态路线保留 mean/integral。",
        "netrecon.lasso.title": "**LASSO + ODE 参数**",
        "netrecon.lasso.title_ml": "**LASSO + ODE 参数（多层）**",
        "netrecon.help.lasso_alpha": "LASSO 正则强度；越大选出的边越少。",
        "netrecon.help.lasso_windows": "把样本切成多少个窗口分别做 LASSO；k=1 即全样本一次。",
        "netrecon.help.lasso_threshold": "source 需在超过该比例的窗口中非零，才进入该 target 的支撑集。",
        "netrecon.ecg.caption": "idopECG(4)：整段拟合；来源信号 Legendre 基 → 交互优先 Shapley 分摊 → 自身 Fourier 拟合。边权为能量份额，符号独立估计。",
        "netrecon.ecg.caption_ml": "idopECG(4)：动态路线沿用单层设置里的 Fourier 阶数 / 滑窗点数 / 采样率与 LASSO 参数。",
        "netrecon.ecg.n_fourier": "Fourier 阶数（0 = 自动 10 Hz）",
        "netrecon.ecg.window": "LASSO 滑窗点数（0 = 自动）",
        "netrecon.ecg.window_help": "自动为 max(4, N // 5)；仅用于选边，求解始终使用整段数据。",
        "netrecon.ecg.fs": "采样率 (Hz)",
        "netrecon.ecg.alpha_help": "每个滑窗使用 alpha_ratio × alpha_max，x/y 同时标准化。",
        "netrecon.ecg.stride": "LASSO 滑动步长（0 = 自动）",
        "netrecon.ecg.stride_help": "自动为 max(1, window_size // 4)。",
        "netrecon.ecg.fit_caption": "{version} · 整段 {n} 点拟合 · Fourier 阶数 {nf} · 边权 sign × energy share",
        "netrecon.zip.failed": "读取 ZIP 失败：{error}",
        "netrecon.zip.failed_ml": "读取 FunClu-K ZIP 失败：{error}",
        "netrecon.current_condition": "当前 Condition: `{condition}`",
        "netrecon.run.failed": "idopNetwork 运行失败：{error}",
        "netrecon.run.failed_ml": "Multi-Layer idopNetwork 运行失败：{error}",
        "netrecon.plot.no_edges": "没有可绘制的边（目标节点可能没有入边，或边权全为 0）。",
        "netrecon.plot.failed": "生成交互式网络图失败：{error}",
        "netrecon.plot.prompt": "点击 `Run Network Plot` 或 `Run Network + Degree Plot` 渲染交互式网络图。",
        "netrecon.help.max_vars": "限制显示的目标变量数量；0 表示绘制全部变量。",
        "netrecon.help.show_values": "节点数较多时不建议显示数值。",
        "netrecon.help.normalize": "勾选后分别归一化非对角线边权和对角线自身效应；取消后显示原始量级。",
        "netrecon.heatmap.prompt": "点击 `Run Heatmap` 渲染热力图。",
        "netrecon.export.single_list": (
            "- `adjacency_matrix.csv`: 邻接矩阵。\n"
            "- `from_to.csv`: 边表（`from,to,weight,type`，包含自环，`type` 为 `+/-`）。\n"
            "- `params.csv`: 本次网络拟合参数与统计量。\n"
            "- `effect/*.csv`: 每个目标节点一个 effect 分解表。"
        ),
        "netrecon.ml.cluster_member_count": "{cluster}（{count} 个成员）",
        "netrecon.ml.current_inter": "当前网络: `inter_cluster / {condition}`",
        "netrecon.ml.current_intra": "当前网络: `intra_cluster / {condition} / {cluster}`",
        "netanal.intro": (
            "上传 **NetRecon → Export** 导出的 ZIP（`single_layer_idopnetwork_export.zip` 或 "
            "`multi_layer_idopnetwork_export.zip`），对其中的 `from_to.csv` 使用内置 Python GLMY "
            "实现计算 $\\mathbb{{F}}_2$ 上的 regular path homology（$\\beta_0$–$\\beta_2$），展示条形码、过滤过程和代表元图。"
        ),
        "netanal.zip.failed": "无法读取 ZIP：{error}",
        "netanal.zip.no_from_to": "ZIP 中没有找到任何 `from_to.csv`。",
        "netanal.ml.detected": "**已检测到多层网络，共 {count} 个子网络**（可在 `GLMY Analysis` 中一次性绘制全部）：",
        "netanal.member.failed": "读取 `{member}` 失败：{error}",
        "glmy.done": "GLMY 完成 · {mode}",
        "glmy.removed_self_loops": "已排除 {count} 条自环，保留其节点。",
        "glmy.barcode.note": "条形码条数为持续区间数；各过滤阶段的实际 Betti 数见过程图和 snapshots.csv。β₂ 图仅显示路径链支撑边，完整链见 paths.csv。",
        "glmy.barcode.in_filtration": "Barcode 已包含在 Filtration process 图中。",
        "glmy.batch.preparing": "准备批量运行 GLMY …",
        "glmy.batch.computing": "[{idx}/{total}] 正在计算 {label} …",
        "glmy.batch.separate_signs_note": "当前模式（separate_signs）的条形码已合并在 Filtration process 图中。",
        "glmy.batch.no_fig": "当前视图下没有可显示的 {view} 图。",
        "glmy.batch.done": "批量 GLMY 完成 · 成功 {ok} / {total} 个子网络（{mode}）",
        "glmy.batch.sign_branch": "展示符号分支",
        "glmy.batch.detail_tab": "子网络表格明细",
        "glmy.batch.select_subnetwork": "选择子网络",
        "glmy.need_upload": "请先在 Uploaded Data 中上传 NetRecon ZIP 并选择子网络。",
        "glmy.empty_edges": "当前网络没有可用边。",
        "glmy.caption": "GLMY：按 |weight| ≤ t 过滤，计算 F₂ 上的 regular path homology（β₀–β₂）。正负号用于边的着色或子图筛选，不作为同调系数。",
        "glmy.scope.label": "分析范围",
        "glmy.scope.all": "全部子网络（一次性绘制全部 {count} 个）",
        "glmy.scope.single": "仅当前选中子网络（{label}）",
        "glmy.scope.select_members": "选择要绘制的子网络（默认全选）",
        "glmy.scope.select_one": "请至少选择一个子网络。",
        "glmy.mode.help": "all_edges_colored：全部边一起计算，正红负蓝；separate_signs：同时导出全边及分别重算的正、负子图。",
        "glmy.thresholds.help": "留空按边出现时间自动选择；手动输入需非负、有限且严格递增。",
        "glmy.spinner": "计算 regular GLMY、过滤过程和代表元 …",
        "glmy.failed": "GLMY 运行失败：{error}",
        "glmy.prompt.batch": "点击 Run All GLMY ({count} networks) 一次性生成全部子网络的条形码、过滤过程与代表元。",
        "glmy.prompt.batch_stale": "选择的子网络或输入 ZIP 已改变，请重新点击 Run All GLMY。",
        "glmy.prompt.single": "点击 Run GLMY 生成条形码、网络过滤过程和 β₁/β₂ 代表元。",
        "glmy.prompt.single_stale": "输入网络已改变，请重新点击 Run GLMY。",
    },
    "en": {
        "sidebar.logo.alt": "idopNetwork logo",
        "home.hero.suffix": "Computing Platform",
        "home.hero.figure.alt": "Multi-layer network diagram with M1, M2 and M3 nodes and directed edges",
        "home.profile.photo.alt": "Portrait of Prof. Rongling Wu",
        "home.hero.intro": (
            "idopNetwork is a complex-systems framework built on the statistical mechanics proposed by "
            "<b>Prof. Rongling Wu</b>. Mapping static observations into a high-dimensional topological space "
            "lets us reconstruct the internal workings of a system beyond the limits of conventional statistics."
        ),
        "home.section.modules": "Core computing modules",
        "home.section.papers": "Selected publications",
        "home.module.entry": "Open →",
        "home.module.curve_fitting.title": "Curve Fitting",
        "home.module.curve_fitting.desc": (
            "Converts static data into quasi-dynamic power-law curves via niche theory and allometric growth, "
            "providing the mathematical base for the differential equations that follow."
        ),
        "home.module.funclu.title": "FunClu",
        "home.module.funclu.desc": (
            "Clusters traits into functional modules with a multivariate Gaussian mixture model, "
            "reducing the complexity of high-dimensional network reconstruction."
        ),
        "home.module.netrecon.title": "NetRecon",
        "home.module.netrecon.desc": (
            "Builds differential equations from evolutionary game theory and solves self- and interaction "
            "effects with constrained multi-task sparse regression, reconstructing a dynamic personalized network."
        ),
        "home.module.netanal.title": "NetAnal",
        "home.module.netanal.desc": (
            "Uses GLMY path homology to dissect the high-order structure of dynamic networks, tracking "
            "connected components, cycles and cavities across filtration thresholds."
        ),
        "home.profile.role": "Deputy Director & Chief Scientist, BIMSA",
        "home.profile.name": "Prof. Rongling Wu",
        "home.profile.link": "Personal page",
        "home.profile.url": "https://www.bimsa.cn/detail/ronglingwu.html",
        "home.papers.aria": "Browse selected publications by year",
        "home.badge.informative": "Translates complex data into interpretable biological and physical mechanisms",
        "home.badge.dynamic": "Captures system evolution trajectories across time and environments",
        "home.badge.omnidirectional": "Covers multi-scale interaction networks from molecules to phenotypes",
        "home.badge.personalized": "Constructs sample- and individual-specific precision networks",
        "home.footer": (
            "Beijing Key Laboratory of Topological Statistics and Applications for Complex Systems · "
            "Beijing Institute of Mathematical Sciences and Applications · idopNetwork v2.0"
        ),
        "funclu.overview": "Data Overview",
        "funclu.prepare_failed": "Data preparation failed: {error}",
        "funclu.metric.conditions": "Conditions",
        "funclu.metric.features": "Common Features",
        "funclu.metric.timepoints": "Time Points (Total)",
        "funclu.per_condition": "Per-Condition Summary",
        "funclu.shared_features": "Shared Features Across All Conditions ({n})",
        "funclu.select_condition": "Select Condition to Preview:",
        "funclu.preview_caption": "Top 5 rows × 5 cols for `{cond}`:",
        "funclu.settings": "FunClu parameter settings",
        "funclu.run_em": "Run EM Fitting",
        "funclu.em_failed": "EM fitting failed: {error}",
        "funclu.em_done": "Done. converged={c}, iters={i}/{m}, log-lik={l}, BIC={b}",
        "funclu.cluster_sizes_weights": "**Cluster sizes & weights (after EM)**",
        "funclu.cluster_profiles": "**Cluster profiles**",
        "funclu.need_em": "Please run EM Fitting in the adjacent tab first.",
        "funclu.export_failed": "FunClu-K export failed: {error}",
        "funclu.export_contents": "**Export contents**",
        "funclu.export_list": "- `labels.csv`: feature-to-cluster labels.\n- `cluster_sizes.csv`: number of features in each cluster.\n- `cluster_members/<condition>/M*_curve_sample.csv`: all member curves for each cluster and condition.\n- `cluster_members/<condition>/M*_quasi_dynamic.csv`: member response variables for multi-layer NetRecon.\n- `cluster_centers/<condition>/cluster_center_curve_sample.csv`: cluster-center curves generated by `FunClu.get_cluster_curves()`.\n- `cluster_centers/<condition>/cluster_center_quasi_dynamic.csv`: cluster-level response variables aggregated from member quasi_dynamic.",
        "funclu.download_zip": "Download FunClu-K export ZIP",
        "funclu.bic_settings": "BIC Scan Settings",
        "funclu.advanced": "Advanced Settings",
        "funclu.help.scan": "Scan K from 2 to int(sqrt(n)), find checkmark-like local BIC minima, and select the leftmost candidate as Best K.",
        "funclu.help.seeds": "Run each K with multiple consecutive random seeds and aggregate BIC/SI to reduce local-optimum noise.",
        "funclu.help.aggregation": "Median is more robust to occasional failed or poor local optima; mean is more sensitive to all runs.",
        "funclu.help.min_size": "K values with clusters smaller than this threshold are kept in the table but excluded from the primary BIC recommendation when possible.",
        "funclu.try_default": "Try Default Best K",
        "funclu.run_bic": "Run BIC Analysis",
        "funclu.no_elbow": "No elbow-like local BIC minimum was found; no Try Default best K will be marked. Try Run BIC Analysis function.",
        "funclu.min_size_violated": "No K satisfies the minimum cluster-size constraint; showing the unconstrained BIC minimum instead.",
        "funclu.bic_failed": "BIC scan failed: {error}",
        "funclu.best_k": "Best K Recommendation",
        "funclu.metric.recommended": "Recommended K",
        "funclu.metric.raw_bic_k": "Raw BIC K",
        "funclu.metric.si": "SI @ Rec K",
        "funclu.metric.min_size": "Min Size",
        "funclu.metric.converged": "Converged",
        "funclu.best_si_caption": "Best K by SI among eligible rows: {label} ({value})",
        "funclu.elbow_plot": "BIC Elbow Plot",
        "funclu.seed_note": "These results depend on the random seed; different seeds may differ.",
        "funclu.results_table": "Results Table",
        "funclu.need_bic": "Run BIC Analysis first in the adjacent tab.",
        "funclu.export_csv": "Export BIC Results as CSV",
        "funclu.download_bic": "Download BIC results (CSV)",
        "funclu.tab.summary": "Summary",
        "funclu.strip": "{n} conditions · {f} features · {tp} time points",
        "funclu.em.empty": "After a run: cluster sizes and weights, mu/cov tables, and centre curves per condition.",
        "funclu.bic.empty": "After a scan: the BIC curve, the best K, and per-K fit status.",
        "funclu.status.title": "Run status",
        "funclu.status.dataset": "Dataset",
        "funclu.status.shape": "Conditions × features",
        "funclu.status.k": "EM clusters",
        "funclu.status.bic": "BIC best K",
        "funclu.status.none": "Not run yet",
        "funclu.metric.per_condition": "Per condition: {v}",
        "funclu.tab.data": "Data",
        "funclu.upload.change": "Change file",
        "funclu.tab.detail": "Details",
        "funclu.preview.title": "Data preview",
        "funclu.tab.export": "Export",
        "funclu.col.condition": "Condition",
        "funclu.col.timepoints": "Time Points",
        "funclu.col.shape": "Shape (Features × Times)",
        "funclu.col.time_min": "Time Min",
        "funclu.col.time_max": "Time Max",
        "funclu.col.feature": "Feature Name",
        "guidance.title": "**This step needs `{file}`**",
        "guidance.step2": "Download `{file}` on that page",
        "guidance.step3": "Come back here and drop it into the upload box above",
        "guidance.go": "Go to {label} →",
        "funclu.init.title": "Data Initialization",
        "funclu.upload.label": "Please upload your file",
        "funclu.upload.help": "Upload the ZIP from Curve Fitting: Export Result → Export ZIP → curve_fitting_export.zip (one file).",
        "funclu.upload.failed": "Could not read the ZIP: {error}",
        "funclu.need_upload": "Please upload data in the 'Data' tab first.",
        "funclu.chart.failed": "Failed to build cluster profile chart: {error}",
        "funclu.chart.data_mb": "Chart payload {mb:.2f} MB",
        "funclu.chart.member_cap_note": " (capped at {cap} member curves per cluster to stay within browser limits)",
        "funclu.chart.iframe_failed": "Failed to render chart iframe: {error}",
        "funclu.need.step1": "Upload the observations on the Curve Fitting page and click Run Fitting",
        "netrecon.single.step1": "Upload the observations on the Curve Fitting page and click Run Fitting",
        "netrecon.multi.step1": "Cluster and export on the FunClu page, FunClu-K tab",
        "netrecon.multilayer_overview.tab": "Multilayer network overview",
        "netrecon.multilayer_overview.caption": "Columns compare conditions. The first row shows inter-module networks, followed by the selected module subnetworks.",
        "netrecon.multilayer_overview.conditions": "Conditions to show",
        "netrecon.multilayer_overview.modules": "Modules to show",
        "netrecon.multilayer_overview.draw": "Draw multilayer network overview",
        "netrecon.multilayer_overview.rendering": "Drawing the multilayer network overview…",
        "netrecon.multilayer_overview.title": "Two-layer IDOP network",
        "netrecon.multilayer_overview.inter": "Inter-module",
        "netrecon.multilayer_overview.empty": "No data",
        "netrecon.multilayer_overview.noEdges": "No edges",
        "netrecon.multilayer_overview.positive": "Positive weight",
        "netrecon.multilayer_overview.negative": "Negative weight",
        "netrecon.multilayer_overview.lock": "Lock layout",
        "netrecon.multilayer_overview.nodeSize": "Node size",
        "netrecon.multilayer_overview.curvature": "Edge curvature",
        "netrecon.multilayer_overview.labelSize": "Label size",
        "netrecon.multilayer_overview.reset": "Reset layout",
        "netrecon.multilayer_overview.zoom": "Zoom",
        "netrecon.multilayer_overview.threshold": "Minimum |weight| (% of row max)",
        "netrecon.multilayer_overview.svg": "Download SVG",
        "netrecon.multilayer_overview.html": "Download interactive HTML",
        "netrecon.multilayer_overview.lockedHint": "Layout locked. Toggle Lock layout to move nodes again.",
        "netrecon.multilayer_overview.editingHint": "Drag nodes within their panels, or focus a node and use the arrow keys.",
        "netrecon.multilayer_overview.no_results": "This run produced no networks to plot.",
        "netrecon.multilayer_overview.failed": "Could not draw the overview: {error}",
        "netanal.step1": "Build the network on NetRecon (single- or multi-layer); either export works",
        "fitting.intake.title": "Import observations",
        "fitting.example.expander": "Sample data & instructions",
        "fitting.intake.caption": "Multiple CSV files are supported. The first column is the sample or time index; the rest are features.",
        "fitting.settings.title": "Analysis settings",
        "fitting.results.title": "Results",
        "fitting.example.microbiome": "Paired Boechera stricta leaf & root microbiome (88 plants × 84 core OTUs; Wagner et al., 2016). Load directly with one click or download the ZIP for Quasi-dynamic fitting.",
        "fitting.example.microbiome.btn": "Download Microbiome ZIP",
        "fitting.example.microbiome.file": "boechera_microbiome_example.zip",
        "fitting.example.microbiome.load": "Load Microbiome Example",
        "fitting.example.ecg.load": "Load 100 Hz ECG Example",
        "fitting.example.loaded": "Loaded built-in example: **{label}** ({count} file(s)). Click `Run Fitting` below to run.",
        "fitting.example.clear": "Clear example",
        "fitting.example.education": "Anonymized education data. Unzip, upload the CSVs, and choose Quasi-dynamic.",
        "fitting.example.ecg": "12 leads, 1000 samples. Choose Dynamic for denoising and keep 100 Hz when building the network.",
        "fitting.mode.quasi": "Static data → column transforms → rows sorted into a quasi-dynamic sequence → power-law fit.",
        "fitting.mode.dynamic": (
            "Time series (e.g. a 12-lead ECG) → per-channel SWT soft-threshold denoising; "
            "the denoised traces feed the dynamic idop construction directly."
        ),
        "fitting.dynamic.note": "Dynamic mode keeps the same three-table export contract: quasi_dynamic = raw waveform, curve_sample = SWT-denoised waveform, curve_params = per-channel wavelet/level/sigma/threshold diagnostics.",
        "fitting.results.empty": "Results appear here after you upload data and click Run Fitting.",
        "fitting.metrics.compact": "{fitted} features · {rows} rows · {samples} samples",
        "fitting.status.quasi": "{files} file(s) · {first} → {second} · {samples} samples · first {trim}% removed",
        "fitting.status.dynamic": "{files} file(s) · SWT {wavelet}, {level} levels, α={alpha}",
        "fitting.results.for": "Results for",
        "fitting.download.zip": "Download fitting results ZIP",
        "fitting.transforms.hint": (
            "Transforms run in order; None skips a step. Z_min_add1 shifts each column to a minimum of 1. "
            "Rows are sorted by log1p of their sums, filtered to positive indices, then trimmed."
        ),
        "fitting.example.education.btn": "Download 7-subject scores ZIP",
        "fitting.example.education.file": "education_example.zip",
        "fitting.example.ecg.btn": "Download 100 Hz ECG CSV",
        "fitting.example.ecg.file": "ecg_100hz_12lead.csv",
        "fitting.error.duplicate_filename": "Uploaded filenames must be unique. Please rename duplicates and try again.",
        "fitting.help.swt_wavelet": "SWT mother wavelet; rbio3.9 is commonly used for ECG signals.",
        "fitting.help.swt_level": "Maximum decomposition level; effective level is min(level, swt_max_level(N)).",
        "fitting.help.swt_alpha": (
            "Soft-threshold multiplier: threshold = alpha · sigma · sqrt(2 log N), "
            "where sigma is estimated from finest-level detail coefficients via MAD / 0.6745."
        ),
        "fitting.error.failed": "Fitting failed for {name}: {error}",
        "fitting.ecg.sampling_rate": "ECG sampling rate (Hz)",
        "fitting.ecg.sampling_rate_help": "Uses the explicit time index if present; otherwise generates seconds from this sampling rate.",
        "fitting.feature.search": "Search features (substring match; blank for all)",
        "fitting.feature.page": "Feature page ({window} per page)",
        "fitting.feature.matched": "Matched {matched} / {total} features; loading {shown} on the current page (further paginated in the plot panel).",
        "fitting.feature.panel_hint": "{count} feature(s) loaded; toggle panels under 'Features' in the chart sidebar. Rows × Cols controls panels per page.",
        "fitting.preview.truncated": "Showing first {rows} rows × {cols} cols of {total_rows} × {total_cols}; use the button below to download the full table.",
        "ecg.fit.caption": "idopECG: one figure per channel — top panel shows the full record, bottom panel zooms into the first 250 samples (x-axis in seconds).",
        "ecg.fit.select_one": "Please select at least one feature.",
        "ecg.fit.error": "ECG fitting plot error: {error}",
        "ecg.effect.start": "Display start time (s from record start)",
        "ecg.effect.duration": "Display duration (s)",
        "ecg.effect.caption": "idopECG: black = SWT signal, blue = total reconstructed effect, red = independent self effect; colored curves show individual interaction effects. Changing the display window crops the view without refitting or normalizing.",
        "ecg.effect.prompt": "Select a target channel and display window, then click Run Effect Decomposition Plot.",
        "ecg.effect.error": "ECG effect decomposition plot error: {error}",
        "netrecon.algo.asgl": "ASGL + BIC (default)",
        "netrecon.algo.static": "LASSO + ODE (static idop)",
        "netrecon.algo.dynamic": "idopECG(4) (dynamic / Shapley)",
        "netrecon.algo.label": "Construction algorithm",
        "netrecon.algo.label_ml": "Construction algorithm (multi-layer)",
        "netrecon.algo.help": (
            "• ASGL + BIC: default pipeline (single-pass LASSO along the alpha path on basis columns + cvxpy constrained decomposition + BIC grid over max_order).\n"
            "• LASSO + ODE: shares the same constrained ODE solver, replacing cross-edge selection with multi-window LASSO frequency thresholding on raw data.\n"
            "• idopECG(4): full-record dynamic solver with integrated Fourier self-terms, centered Legendre cross-terms, interaction-first sequential orthogonalization, and Shapley averaging; edge weights are signed energy shares. Designed for Dynamic (SWT-denoised) outputs from Curve Fitting."
        ),
        "netrecon.help.max_order": (
            "ASGL: BIC selects max_order within 1..this value. "
            "LASSO + ODE: basis_order (basis_order + 1 integrated Legendre basis functions per source). "
            "Dynamic route: Legendre polynomial order for source signals (default 3)."
        ),
        "netrecon.help.adj_agg": "Dynamic route uses signed energy share (raw weight and independent sign are also exported). Static routes support mean or integral.",
        "netrecon.lasso.title": "**LASSO + ODE parameters**",
        "netrecon.lasso.title_ml": "**LASSO + ODE parameters (multi-layer)**",
        "netrecon.help.lasso_alpha": "LASSO regularization strength; larger values yield sparser networks.",
        "netrecon.help.lasso_windows": "Number of windows for multi-window LASSO; k = 1 runs once on the full sample.",
        "netrecon.help.lasso_threshold": "Minimum fraction of windows in which a source must be non-zero to enter the target's support set.",
        "netrecon.ecg.caption": "idopECG(4): full-record fit; source Legendre basis → interaction-first Shapley allocation → Fourier self-term fit. Edge weights are energy shares with independently estimated signs.",
        "netrecon.ecg.caption_ml": "idopECG(4): the multi-layer dynamic route inherits Fourier order, LASSO window/stride, sampling rate, and LASSO settings from the single-layer panel.",
        "netrecon.ecg.n_fourier": "Fourier order (0 = auto 10 Hz)",
        "netrecon.ecg.window": "LASSO window samples (0 = auto)",
        "netrecon.ecg.window_help": "Auto = max(4, N // 5); used for edge selection only, while fitting always uses the full record.",
        "netrecon.ecg.fs": "Sampling rate (Hz)",
        "netrecon.ecg.alpha_help": "Each sliding window uses alpha_ratio × alpha_max with standardized predictors and response.",
        "netrecon.ecg.stride": "LASSO window stride (0 = auto)",
        "netrecon.ecg.stride_help": "Auto = max(1, window_size // 4).",
        "netrecon.ecg.fit_caption": "{version} · full-record fit ({n} samples) · Fourier order {nf} · weight = sign × energy share",
        "netrecon.zip.failed": "Failed to read ZIP: {error}",
        "netrecon.zip.failed_ml": "Failed to read FunClu-K ZIP: {error}",
        "netrecon.current_condition": "Current Condition: `{condition}`",
        "netrecon.run.failed": "idopNetwork run failed: {error}",
        "netrecon.run.failed_ml": "Multi-Layer idopNetwork run failed: {error}",
        "netrecon.plot.no_edges": "No edges available to plot (the target node may have no incoming edges, or all weights are zero).",
        "netrecon.plot.failed": "Failed to render interactive network plot: {error}",
        "netrecon.plot.prompt": "Click `Run Network Plot` or `Run Network + Degree Plot` to render the interactive network.",
        "netrecon.help.max_vars": "Limit the number of target variables displayed; 0 plots all variables.",
        "netrecon.help.show_values": "Not recommended when the number of nodes is large.",
        "netrecon.help.normalize": "Normalize off-diagonal edge weights and diagonal self-effects separately; uncheck to display raw magnitudes.",
        "netrecon.heatmap.prompt": "Click `Run Heatmap` to render the heatmap.",
        "netrecon.export.single_list": (
            "- `adjacency_matrix.csv`: adjacency matrix.\n"
            "- `from_to.csv`: edge list (`from,to,weight,type`, including self-loops, `type` in `+/-`).\n"
            "- `params.csv`: network fitting parameters and summary statistics.\n"
            "- `effect/*.csv`: per-target effect decomposition tables."
        ),
        "netrecon.ml.cluster_member_count": "{cluster} ({count} members)",
        "netrecon.ml.current_inter": "Current network: `inter_cluster / {condition}`",
        "netrecon.ml.current_intra": "Current network: `intra_cluster / {condition} / {cluster}`",
        "netanal.intro": (
            "Upload the ZIP exported from **NetRecon → Export** (`single_layer_idopnetwork_export.zip` or "
            "`multi_layer_idopnetwork_export.zip`). The built-in Python GLMY engine computes regular path "
            "homology over $\\mathbb{{F}}_2$ ($\\beta_0$–$\\beta_2$) from `from_to.csv`, displaying persistence "
            "barcodes, filtration stages, and homology representatives."
        ),
        "netanal.zip.failed": "Failed to read ZIP: {error}",
        "netanal.zip.no_from_to": "No `from_to.csv` file was found in the ZIP archive.",
        "netanal.ml.detected": "**Multi-layer network detected ({count} sub-networks)** — all sub-networks can be analyzed in one batch under `GLMY Analysis`:",
        "netanal.member.failed": "Failed to read `{member}`: {error}",
        "glmy.done": "GLMY completed · {mode}",
        "glmy.removed_self_loops": "Excluded {count} self-loop(s) while retaining their vertices.",
        "glmy.barcode.note": "Barcode bars show persistent intervals; per-stage Betti numbers are shown in the filtration plot and snapshots.csv. β₂ figures highlight path-chain support edges (full chains in paths.csv).",
        "glmy.barcode.in_filtration": "Barcode is embedded in the Filtration process figure.",
        "glmy.batch.preparing": "Preparing batch GLMY run…",
        "glmy.batch.computing": "[{idx}/{total}] Computing {label}…",
        "glmy.batch.separate_signs_note": "In separate_signs mode, barcodes are merged into the Filtration process figure.",
        "glmy.batch.no_fig": "No {view} figures available for the current selection.",
        "glmy.batch.done": "Batch GLMY completed · {ok} / {total} sub-networks succeeded ({mode})",
        "glmy.batch.sign_branch": "Sign branch",
        "glmy.batch.detail_tab": "Sub-network tables",
        "glmy.batch.select_subnetwork": "Select sub-network",
        "glmy.need_upload": "Please upload a NetRecon ZIP and select a sub-network in the 'Uploaded Data' tab first.",
        "glmy.empty_edges": "The selected network has no edges.",
        "glmy.caption": "GLMY regular path homology over F₂ (β₀–β₂) filtered by |weight| ≤ t. Edge signs color edges or partition signed subgraphs rather than acting as homology coefficients.",
        "glmy.scope.label": "Analysis scope",
        "glmy.scope.all": "All sub-networks (run all {count} in batch)",
        "glmy.scope.single": "Selected sub-network only ({label})",
        "glmy.scope.select_members": "Sub-networks to analyze (all selected by default)",
        "glmy.scope.select_one": "Please select at least one sub-network.",
        "glmy.mode.help": "all_edges_colored: compute on all edges together (red = positive, blue = negative); separate_signs: also compute separate positive and negative subgraphs.",
        "glmy.thresholds.help": "Leave blank to choose automatically from edge weights; manual entries must be non-negative, finite, and strictly increasing.",
        "glmy.spinner": "Computing regular GLMY barcodes, filtration process, and representatives…",
        "glmy.failed": "GLMY run failed: {error}",
        "glmy.prompt.batch": "Click Run All GLMY ({count} networks) to compute barcodes, filtration stages, and representatives for all selected sub-networks.",
        "glmy.prompt.batch_stale": "Selected sub-networks or input ZIP changed; please click Run All GLMY again.",
        "glmy.prompt.single": "Click Run GLMY to compute barcodes, filtration stages, and β₁/β₂ representatives.",
        "glmy.prompt.single_stale": "Input network changed; please click Run GLMY again.",
    },
}


def language() -> str:
    """Current language code, seeded from the URL on first view and kept in session state."""
    if "lang" not in st.session_state:
        query = st.query_params.get("lang")
        st.session_state["lang"] = query if query in OPTIONS else DEFAULT
    return st.session_state["lang"]


def t(key: str, **kwargs: object) -> str:
    """Look up a UI string, falling back to the default language, then to the key."""
    lang = language()
    text = STRINGS.get(lang, {}).get(key) or STRINGS[DEFAULT].get(key, key)
    return text.format(**kwargs) if kwargs else text


def _apply_language() -> None:
    st.session_state["lang"] = st.session_state["lang_widget"]
    st.query_params["lang"] = st.session_state["lang"]


def language_switch() -> None:
    """One-click 中文 / English switch, shown at the top of the sidebar."""
    lang = language()
    st.segmented_control(
        "Language",
        options=list(OPTIONS),
        format_func=lambda code: OPTIONS[code],
        default=lang,
        key="lang_widget",
        required=True,
        label_visibility="collapsed",
        on_change=_apply_language,
    )

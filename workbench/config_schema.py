"""工作台 Web UI 配置表（单一权威维护入口）。

本模块集中定义 Web 配置页与主页抽屉的中文显示规则：
1. FEATURED_FIELDS：页面首屏直接外露的「常用关键配置」顺序与分组；其余字段默认收进「高级配置」按需展开。
2. SECTION_METADATA / FIELD_METADATA：当 YAML 未写注释时的中文名称与说明兜底，
   以及枚举下拉选项与常用候选提示；若 YAML 自身带有注释，页面优先展示 YAML 注释内容。

维护约定：
- 管线新增、更名或退役配置字段时，请同步更新 config/pipeline.yaml 注释与本文件配置表；
- 仅将日常换场次或高频调参的核心字段放入 FEATURED_FIELDS，保持首屏简洁；
- 已清理的落伍、冲突与自动推导字段不再登记在本表中。
"""
from __future__ import annotations

import re
from typing import Any

# 配置 ID 的中文友好名称（未命中时回退原 ID）
CONFIG_ID_LABELS: dict[str, str] = {
    'pipeline': '主配置（全流程）',
}

# 页面首屏直接外露的「常用关键配置」（按展示顺序排列；仅展示当前 YAML 实际包含的键）
FEATURED_GROUPS: tuple[dict[str, str], ...] = (
    {
        'id': 'match_io',
        'title': '本场素材与输出',
        'description': '换场次运行前只需修改录像、Demo、地图名与输出根目录，其余衍生路径自动推导。',
    },
    {
        'id': 'p3_controls',
        'title': '解说策略与 P3 总闸',
        'description': '控制解说口吻、P3 统一并发总闸，以及在线视觉和成稿修订开关。',
    },
    {
        'id': 'output_audio',
        'title': '出片与混音效果',
        'description': '控制是否生成成片视频，以及 AI 解说与游戏原声的混音比例和人声压制。',
    },
)

FEATURED_FIELDS: tuple[dict[str, str], ...] = (
    # 本场素材与输出
    {'path': 'paths.video', 'group': 'match_io'},
    {'path': 'paths.demo', 'group': 'match_io'},
    {'path': 'paths.map_name', 'group': 'match_io'},
    {'path': 'paths.output_root', 'group': 'match_io'},
    {'path': 'runtime.p2_selection_json', 'group': 'match_io'},
    # 解说策略与 P3 总闸
    {'path': 'semantic.style_flavor', 'group': 'p3_controls'},
    {'path': 'semantic.p3_concurrency', 'group': 'p3_controls'},
    {'path': 'semantic.p3a_visual_desc.enabled', 'group': 'p3_controls'},
    {'path': 'semantic.draft_revision.enabled', 'group': 'p3_controls'},
    # 出片与混音效果
    {'path': 'phase4.make_video', 'group': 'output_audio'},
    {'path': 'phase4.commentary_volume', 'group': 'output_audio'},
    {'path': 'phase4.game_audio_volume', 'group': 'output_audio'},
    {'path': 'phase4.phase4b.vocal_suppression', 'group': 'output_audio'},
)

# 枚举下拉选项：value 保持原 YAML 标量值，label 供前端下拉中文展示
FIELD_CHOICES: dict[str, list[dict[str, str]]] = {
    'semantic.style_flavor': [
        {'value': 'entertainment', 'label': '娱乐整活风（entertainment）'},
        {'value': 'standard', 'label': '标准赛事风（standard）'},
    ],
    'phase4.phase4b.vocal_suppression': [
        {'value': 'none', 'label': '不处理原声（none）'},
        {'value': 'eq', 'label': '均衡衰减原解说人声（eq）'},
        {'value': 'eq_ducking', 'label': '均衡衰减 + 开口闪避压低原声（eq_ducking）'},
    ],
    'phase4.clip_mode': [
        {'value': 'strict_decode', 'label': '精准解码重编码切片（strict_decode）'},
        {'value': 'legacy_copy', 'label': '关键帧流复制切片（legacy_copy）'},
    ],
    'slicer.device': [
        {'value': 'cuda', 'label': 'GPU 加速（cuda）'},
        {'value': 'cpu', 'label': 'CPU 推理（cpu）'},
        {'value': 'auto', 'label': '自动选择设备（auto）'},
    ],
    'yolo.yolo.device': [
        {'value': 'cuda', 'label': 'GPU 加速（cuda）'},
        {'value': 'cpu', 'label': 'CPU 推理（cpu）'},
    ],
    'semantic.phase3c.editor': [
        {'value': 'off', 'label': '程序自动组包，不调用主编排 LLM（off）'},
        {'value': 'round', 'label': '逐回合 LLM 编辑编排（round）'},
        {'value': 'match', 'label': '整场 LLM 补丁编辑（match）'},
    ],
    'semantic.phase3c.local_r.thinking.type': [
        {'value': 'disabled', 'label': '关闭深度思考（disabled）'},
        {'value': 'enabled', 'label': '开启深度思考（enabled）'},
    ],
    'semantic.draft_revision.thinking.type': [
        {'value': 'disabled', 'label': '关闭深度思考（disabled）'},
        {'value': 'enabled', 'label': '开启深度思考（enabled）'},
    ],
    'semantic.phase3c.arrangement.thinking.type': [
        {'value': 'disabled', 'label': '关闭深度思考（disabled）'},
        {'value': 'enabled', 'label': '开启深度思考（enabled）'},
    ],
    'semantic.p3a_visual_desc.reasoning_effort': [
        {'value': 'none', 'label': '关闭推理强度（none）'},
        {'value': 'minimal', 'label': '极低推理强度（minimal）'},
        {'value': 'low', 'label': '低推理强度（low）'},
    ],
}

# 输入提示候选（保留自由输入能力）
FIELD_SUGGESTIONS: dict[str, list[str]] = {
    'paths.map_name': ['Dust2', 'Mirage', 'Inferno', 'Ancient', 'Anubis', 'Nuke', 'Vertigo', 'Overpass', 'Train'],
    'phase4.clip_video_codec': ['libx264', 'h264_nvenc'],
}

# 分组（mapping / list）中文名称与说明兜底
SECTION_METADATA: dict[str, tuple[str, str]] = {
    'demo': ('Demo 赛制规则', '控制赛制回合判定规则（解析目录默认自动推导为 <output_root>/demo）'),
    'runtime': ('运行时与服务托管', '控制合流线交接、本地服务启停与 CPU/内存节流护栏'),
    'runtime.perf': ('性能与资源节流护栏', '非 --turbo 模式下防止 CPU/内存过载'),
    'runtime.services': ('本地托管服务定义', '配置需自动拉起与健康检查的本地服务'),
    'runtime.services.sovits': ('GPT-SoVITS 语音合成服务', '启动命令端口须与 phase4.tts_config 中的端口一致'),
    'phases': ('流水线阶段开关', '控制按配置原样执行时启用哪些阶段'),
    'paths': ('输入素材与输出根目录', '换场次只需改这 4 项，所有中间产物与 demo 解析目录均自动推导'),
    'phase4': ('Phase 4 · TTS 合成与视频混流出片', '控制成片生成开关、音量比例、编码器、媒体工具与原声人声压制'),
    'phase4.media_probe': ('媒体探测工具路径', '指定 FFmpeg / FFprobe 可执行文件'),
    'phase4.media_tolerances': ('音画边界容差阈值', '控制切片帧级边界误差上限'),
    'phase4.phase4b': ('Phase 4B · 原声人声压制与混流细节', '控制游戏原声中原有解说人声的均衡衰减与闪避'),
    'phase4.phase4b.vocal_eq': ('原声人声均衡与旁链闪避参数', '仅 vocal_suppression 为 eq 或 eq_ducking 时生效'),
    'phase4.phase4b.vocal_eq.bands': ('EQ 衰减频段列表', '针对原解说人声共振峰区的多段均衡衰减参数'),
    'phase4.phase4b.vocal_eq.ducking': ('旁链闪避压缩器', 'AI 解说开口时自动压低游戏原声'),
    'slicer': ('视频帧分类切片器（Phase 0b）', '使用分类模型识别比赛实况帧，自动切分粗段边界'),
    'llm': ('云端大模型传输超时参数', '端点/密钥/模型统一在 .env 配置（仅 base_url / key / model 三字段）'),
    'semantic': ('Phase 3 · 事实流、风格写稿、在线视觉与选版', '控制 P3 统一并发总闸、风格口味、节奏密度、修订、在线视觉、语速与选版'),
    'semantic.density': ('解说节奏与节拍密度参数', '控制节拍划分、口播占空比与候选池容量'),
    'semantic.draft_revision': ('成稿定向修订（P3b 后置空档补写）', '按 legal 完整句安放账空档做定向补写/迁移；默认启用'),
    'semantic.draft_revision.thinking': ('修订模型思考配置', '控制成稿定向修订请求是否启用深度思考'),
    'semantic.p3a_event_budget': ('P3a 事实出口令牌桶预算', '每回合独立计费控制突发事件放行密度'),
    'semantic.p3a_quiet_stretch_fill': ('P3a 静段补发填谷策略', '在长静音空档内按槽位与快照补发叙事事实'),
    'semantic.p3a_visual_desc': ('P3a 在线视觉供给（VLM）', '按 3 秒网格抽帧调用云端 VLM 补充画面动作观察；并发走 semantic.p3_concurrency'),
    'semantic.phase3c': ('Phase 3c · 选版编辑与局部时间修复', '控制编辑器策略与局部时间冲突修复'),
    'semantic.phase3c.local_r': ('C 交付前局部冲突修复（Local R）', '仅按预计口播秒数修复时间拥塞，不调用 TTS'),
    'semantic.phase3c.local_r.thinking': ('局部修复模型思考配置', '控制 Local R 请求是否启用深度思考'),
    'semantic.phase3c.arrangement': ('主编排器模型思考配置', '仅 semantic.phase3c.editor 不为 off 时使用'),
    'semantic.phase3c.arrangement.thinking': ('主编排思考模式配置', '控制 C 主编排请求是否启用深度思考'),
    'semantic.speech_rate': ('口播语速与文本时长标定', 'P3b 密度与 P3c 估时共用的统一发音单位尺子'),
    'semantic.speech_rate.feature_unit_weights': ('各类文本特征发音单位权重', '汉字、英文词、数字串、字母数字与标点权重'),
    'semantic.voice_task': ('语音任务与 TTS 排程约束', 'P3c 估时与 P4a 合成共用的语速画像与倍速规范'),
    'semantic.voice_task.emotion_bands': ('各情绪语速/时长带系数', '不同情绪对应的语速时长折算系数'),
    'yolo': ('Phase 2 · YOLO 视觉检测、HUD OCR 与自动对轴', '控制 HUD 模型路径、设备、POV/计时识别阈值与本地联合观测调度'),
    'yolo.yolo': ('HUD 目标检测模型', '配置 YOLO 权重、设备、阈值与白屏过滤'),
    'yolo.yolo.skip_labels': ('跳过 OCR 的检测标签列表', '不进入文字识别的检测类别（如 flash）'),
    'yolo.pov_ocr': ('观战视角（POV）选手名 OCR', '识别当前第一视角选手名与自由视角判定'),
    'yolo.timer_ocr': ('回合倒计时 OCR 与时钟锁定', '从 HUD 计时区读取剩余时间并锁定 DEM 时间轴'),
    'yolo.c4_visual': ('C4 图标视觉状态防抖', '滑动窗口防抖判定画面中是否已下包'),
    'yolo.sampling': ('Phase 2 抽帧采样频率', '控制 Phase 2 解码抽帧步长与段首密集读钟窗口'),
    'yolo.p2_local': ('P2 本地联合观测、变化检测与补读调度', 'HUD 联合读数、像素变化触发与按需补读参数'),
    'yolo.p2_local.timer_stable_ladder': ('计时稳定读数退避阶梯（秒）', '锁钟后逐步拉大计时 OCR 复核间隔的秒数序列'),
    'yolo.p2_local.roster_fail_backoff_sec': ('名单失败退避阶梯（秒）', '选手名 OCR 连续失败时的重试等待间隔序列'),
}

# 标量字段中文名称与说明兜底（支持 list 通配路径，如 phase4.phase4b.vocal_eq.bands.*.f）
FIELD_METADATA: dict[str, tuple[str, str]] = {
    # demo
    'demo.competition_rules_path': ('赛制规则文件路径', '常规/加时局号判定规则文件（如 MR12+MR3）'),
    # runtime
    'runtime.manage_services': ('自动托管本地服务', 'true 时按需自动拉起并健康检查本地服务，跑完后关闭'),
    'runtime.workbench_line': ('启用人机合流工作台线', '强制走人工选段清单交接路线，缺清单报错不回退自动线'),
    'runtime.p2_selection_json': ('人工选段清单路径', 'Pass 1 留空 null，Pass 2 指向工作台提交的 .p2-selection.json'),
    'runtime.perf.enabled': ('启用资源节流', '达到 CPU/内存上限时自动短暂休眠让出算力'),
    'runtime.perf.cpu_ceiling': ('CPU 占用上限比例', '触发节流的 CPU 使用率阈值（0~1）'),
    'runtime.perf.mem_ceiling': ('内存占用上限比例', '触发节流的内存使用率阈值（0~1）'),
    'runtime.perf.throttle_sec': ('节流休眠间隔（秒）', '资源超限时每次暂停让出的秒数'),
    'runtime.services.sovits.enabled': ('启用 SoVITS 自动托管', 'Phase 4a 需要语音合成时自动拉起该服务'),
    'runtime.services.sovits.start': ('SoVITS 启动命令', '拉起本地 GPT-SoVITS API 服务的命令行（端口须与 tts_config 一致）'),
    'runtime.services.sovits.startup_timeout_sec': ('服务启动超时（秒）', '等待本地服务健康检查就绪的最长秒数'),
    # phases
    'phases.demo_parse': ('阶段 0a · Demo 解析', '解析 .dem 赛局文件提取回合与逐帧硬事实'),
    'phases.video_marking': ('阶段 0b · 视频帧分类打标', '扫描录像标记实况区间产出 p0_segments.json'),
    'phases.preprocess_slice': ('阶段 1 · 粗切片清单', '生成供工作台人工选段的 p1_rough_segments.json'),
    'phases.phase2_yolo': ('阶段 2 · YOLO/OCR 自动对轴', '结合选段与 HUD 识别对齐画面与 DEM 时间轴'),
    'phases.phase3a_semantic': ('阶段 3a · 确定性事实流', '基于 DEM 硬事实构建回合事件流（可选叠加在线视觉）'),
    'phases.phase3b_semantic': ('阶段 3b · LLM 剧本写稿', '调用云端模型按回合生成多候选解说草稿'),
    'phases.phase3c_render': ('阶段 3c · LLM-C 选版编辑', '编排解说顺序并修复局部时间冲突（零合成）'),
    'phases.phase4a_synthesize': ('阶段 4a · TTS 语音合成', '调用 GPT-SoVITS 实测合成音频并最终排播'),
    'phases.phase4b_mux': ('阶段 4b · 切片与混流出片', '将原片与解说音轨混流输出逐回合 MP4 成片'),
    # paths
    'paths.demo': ('CS2 Demo 文件路径', '本场比赛对应的 .dem 文件（唯一硬事实源）'),
    'paths.video': ('比赛录像视频路径', '待配音剪辑的原始整场比赛录像（MP4 等）'),
    'paths.map_name': ('比赛地图名称', '本场地图名（如 Dust2、Mirage、Inferno、Ancient 等）'),
    'paths.output_root': ('本场运行输出根目录', 'demo/、sbmachine/、事务工作区与日志唯一根路径'),
    # phase4
    'phase4.round_tail_padding_sec': ('回合片尾最大借尾时长（秒）', '同一原片的连续片尾上限，0 关闭；C/P4 共用播放合同'),
    'phase4.clip_mode': ('原片切片模式', 'strict_decode（精准重编码切片）或 legacy_copy（流复制）'),
    'phase4.media_probe.ffmpeg_bin': ('FFmpeg 路径', '用于切片、转码与音画混流的 ffmpeg 可执行文件'),
    'phase4.media_probe.ffprobe_bin': ('FFprobe 路径', '用于探测源视频帧率、时长与 PTS 边界的 ffprobe 可执行文件'),
    'phase4.clip_video_codec': ('视频切片编码器', '如 libx264（CPU）或 h264_nvenc（显卡编码，失败自动回退）'),
    'phase4.media_tolerances.max_frame_boundary_error_sec': ('最大视频帧界误差（秒）', '切片起止与目标边界允许的最大偏差'),
    'phase4.commentary_volume': ('AI 解说音量倍率', '混流时配音轨增益倍数（1.0 为原音量）'),
    'phase4.game_audio_volume': ('游戏原声音量倍率', '混流时原视频音轨倍数（0.0 表示静音原声）'),
    'phase4.make_video': ('输出混流成片视频', 'true 生成 MP4 成片；false 仅产出纯音频（audio_only）'),
    'phase4.tts_config': ('GPT-SoVITS 运行时配置', '定义 TTS 服务端口、模型权重与各情绪参考音频的 YAML'),
    'phase4.phase4b.vocal_suppression': ('原声人声压制模式', 'none（不处理）/ eq（均衡衰减原人声）/ eq_ducking（EQ+闪避）'),
    'phase4.phase4b.vocal_eq.post_volume': ('EQ 后原声增益倍率', '均衡衰减之后再对游戏原声施加的音量系数'),
    'phase4.phase4b.vocal_eq.bands.*.f': ('中心频率（Hz）', '均衡器衰减频段的中心频率'),
    'phase4.phase4b.vocal_eq.bands.*.width': ('频段带宽（Hz）', '均衡器衰减频段的作用带宽'),
    'phase4.phase4b.vocal_eq.bands.*.gain': ('增益调整（dB）', '均衡器增益，负值表示衰减'),
    'phase4.phase4b.vocal_eq.ducking.threshold': ('闪避触发阈值', '解说轨信号超过该电平即压低原声'),
    'phase4.phase4b.vocal_eq.ducking.ratio': ('压缩比', '越大原声被压得越低'),
    'phase4.phase4b.vocal_eq.ducking.attack': ('启动响应时间（毫秒）', '解说开口后压低原声的速度'),
    'phase4.phase4b.vocal_eq.ducking.release': ('恢复释放时间（毫秒）', '解说停顿后原声回升的速度'),
    # slicer
    'slicer.model': ('帧分类模型路径', '识别实况/回放/暂停画面的 .pt 权重文件'),
    'slicer.interval_sec': ('抽帧采样间隔（秒）', '每隔多少秒抽一帧送入分类模型'),
    'slicer.smooth_window': ('标签平滑窗口（帧数）', '滑动多数投票消除单帧抖动误判'),
    'slicer.min_live_sec': ('最短实况片段（秒）', '短于该时长的零碎实况区间会被过滤丢弃'),
    'slicer.bridge_gap_sec': ('桥接合并间隔（秒）', '两段实况间隔不超该秒数时自动连成一段'),
    'slicer.device': ('切片推理设备', 'cuda（GPU 加速）、cpu 或 auto'),
    'slicer.workers': ('并行工作进程数', 'CPU 模式并行解码进程数（GPU 模式自动收为单进程批推理）'),
    # llm
    'llm.timeout_sec': ('单次请求超时（秒）', '连接与读空闲超时基准值'),
    'llm.total_timeout_sec': ('单次流式调用总超时（秒）', 'SSE 流式聚合的硬总时限'),
    'llm.queue_timeout_sec': ('并发排队超时（秒）', '等待 P3 统一并发总闸信号量的最长排队秒数'),
    # semantic
    'semantic.p3_concurrency': ('P3 统一并发总闸', 'P3a 在线视觉、P3b 写稿与修订、P3c 选版及云端 API 全局信号量共用同一并发上限（1~32）'),
    'semantic.style_flavor': ('解说风格口味', 'entertainment（娱乐整活风）或 standard（标准赛事风）'),
    'semantic.style_temperature': ('写稿采样温度', 'Phase 3b 解说文风生成的随机性（建议 0.4~0.8）'),
    'semantic.style_top_p': ('写稿核采样阈值（Top-P）', '候选词累计概率截断值'),
    'semantic.style_frequency_penalty': ('写稿重复惩罚', '降低口癖与词汇反复复读的惩罚系数'),
    'semantic.cloud_style_output_max_tokens': ('写稿输出最大 Token 数', '单次写稿与修订请求的 max_tokens 上限（128k 全线统一，勿自行调小）'),
    'semantic.style_max_retries': ('写稿最大重试次数', '单回合请求或业务格式校验失败后的最大重试次数'),
    'semantic.density.beat_gap_sec': ('节拍切分间隔（秒）', '相邻事实间隔超过此值切分为新节拍（beat）'),
    'semantic.density.min_beat_sec': ('单节拍最小时长（秒）', '过短节拍的合并参考下限'),
    'semantic.density.short_line_sec': ('短直播句基准时长（秒）', '单事件分摊低于此秒数判定该拍拥挤'),
    'semantic.density.fill_ratio': ('节拍口播占空比', '单节拍内预期解说发声时长占拍长的比例'),
    'semantic.density.pool_cap_ratio': ('候选池容量倍率', '允许候选总时长超出拍容量的比例上限'),
    'semantic.density.lookback_max_delay_sec': ('回望句最大延迟（秒）', '对刚发生事件回顾点评的最晚开口延迟'),
    'semantic.draft_revision.enabled': ('启用成稿定向修订', '开启后在 P3b 写稿完成时按口播空档执行补写/迁移修订，保留最好稿不报错退出'),
    'semantic.draft_revision.max_tokens': ('修订输出最大 Token 数', '单次定向修订请求的 max_tokens 上限（全线统一 128k）'),
    'semantic.draft_revision.max_speech_ratio': ('目标口播占比上限', '定向修订的目标口播覆盖率封顶值（0~1）'),
    'semantic.draft_revision.max_passes': ('最多修订遍数', '单回合最多连续执行几轮定向补写修订'),
    'semantic.draft_revision.min_window_sec': ('触发修订的最短空档（秒）', '仅对不短于该秒数的静音空档发起定向补写'),
    'semantic.draft_revision.max_windows_per_round': ('单回合单轮最多修订窗口数', '控制单次修订补丁聚焦在最大空档'),
    'semantic.draft_revision.thinking.type': ('修订思考模式开关', 'disabled 关闭深度思考以提速控本，或 enabled'),
    'semantic.p3a_event_budget.capacity': ('令牌桶容量', '单次突发最多可连续放行的计费事实点数上限'),
    'semantic.p3a_event_budget.refill_interval_sec': ('令牌补充周期（秒）', '每经过多少秒补充 1 点预算，同时作为前瞻窗口'),
    'semantic.p3a_quiet_stretch_fill.min_stretch_sec': ('静段最小长度（秒）', '相邻计费事实空档达到此值才视为静段'),
    'semantic.p3a_quiet_stretch_fill.max_facts_per_stretch': ('常规模式每静段补发上限', '未开铺开策略时每静段最多补入的事实数'),
    'semantic.p3a_quiet_stretch_fill.spread_enabled': ('启用静段槽位铺开', '开启后按首槽偏移与槽距均匀补发事实'),
    'semantic.p3a_quiet_stretch_fill.first_slot_offset_sec': ('首槽偏移时长（秒）', '静段开始后延迟多少秒设立首个补发槽'),
    'semantic.p3a_quiet_stretch_fill.slot_interval_sec': ('补发槽间距（秒）', '静段内相邻补发时间槽的间隔'),
    'semantic.p3a_quiet_stretch_fill.snapshot_enabled': ('启用静段局势快照评估', '在静段槽位注入局势快照辅助选材'),
    'semantic.p3a_quiet_stretch_fill.snapshot_eval_stride': ('快照评估步长（槽位数）', '1=每槽评估，2=每隔一槽评估'),
    'semantic.p3a_quiet_stretch_fill.spread_max_facts_per_stretch': ('铺开模式每静段补发上限', 'spread 专用段内上限；null 表示不设上限'),
    'semantic.p3a_engagement_delta_enabled': ('启用 P3a 交火差量事件流', '唯一开关：开启后以 kind=engagement 写入统一事件流，由 P3b 自动投影去重'),
    'semantic.p3a_visual_desc.enabled': ('启用 P3a 在线视觉识别', '独立开关：按 3 秒网格抽帧调用云端 VLM 补充画面动作/姿态观察，关闭时不读视频'),
    'semantic.p3a_visual_desc.thinking': ('视觉模型思考总开关', 'false 关闭深度思考以提速，true 开启（Anthropic/DeepSeek 协议，遇网关 400 自动降级）'),
    'semantic.p3a_visual_desc.reasoning_effort': ('视觉模型推理强度', 'OpenAI 协议关思考参数（none/minimal/low，留空 null 则不下发）'),
    'semantic.p3a_visual_desc.enable_thinking': ('视觉模型思考布尔开关', 'Qwen/DashScope 协议关思考参数（false 关闭思考，留空 null 则不下发）'),
    'semantic.round_start_economy_facts': ('生成开局经济事实', '回合开始时是否生成双方经济与起枪局势事实'),
    'semantic.b_include_position_segments': ('向写稿传入走位分段', '是否在发给 P3b 的事实流中附带详细位置分段'),
    'semantic.phase3c.editor': ('编辑器模式', 'off=程序自动组包，round=逐局 LLM 编辑，match=整场补丁编辑'),
    'semantic.phase3c.max_retries': ('P3c 编辑最大重试次数', '输出不合契约时的最大重试次数'),
    'semantic.phase3c.temperature': ('P3c 编排采样温度', '选版与局部修复请求的随机度'),
    'semantic.phase3c.local_r.enabled': ('启用局部冲突修复', '发现口播时间拥塞或尾端溢出时自动局部重编'),
    'semantic.phase3c.local_r.thinking.type': ('局部修复思考模式', 'disabled 关闭深度思考以提速控本，或 enabled'),
    'semantic.phase3c.local_r.max_attempts': ('局部修复最大轮数', '单回合冲突修复最多尝试次数'),
    'semantic.phase3c.local_r.tail_guard_sec': ('尾部保护窗口（秒）', '距回合结束多少秒内的台词按保守语速留余量'),
    'semantic.phase3c.local_r.tail_duration_factor': ('尾部保守估时倍率', '尾部保护窗内台词预计时长的放大安全系数'),
    'semantic.phase3c.arrangement.thinking.type': ('主编排思考模式', 'disabled 关闭深度思考，或 enabled'),
    'semantic.speech_rate.base_char_per_sec': ('基准语速（发音单位/秒）', '标准状态下的每秒口播发音单位数'),
    'semantic.speech_rate.feature_unit_weights.zh_units': ('单个汉字权重', '每个中文字符折算的发音单位'),
    'semantic.speech_rate.feature_unit_weights.english_words': ('英文词/选手名权重', '每个英文词或选手 ID 折算的发音单位'),
    'semantic.speech_rate.feature_unit_weights.number_groups': ('数字/比分串权重', '每组连续数字折算的发音单位'),
    'semantic.speech_rate.feature_unit_weights.alnum_tokens': ('字母数字混合代号权重', '如 C4、AK47 等混合词折算的发音单位'),
    'semantic.speech_rate.feature_unit_weights.pause_units': ('停顿标点权重', '逗号、句号等停顿标点折算的发音单位'),
    'semantic.voice_task.speech_profile_dir': ('语速画像目录', '存放实测语速 profile 文件的本地目录'),
    'semantic.voice_task.speech_profile_id': ('语速画像 ID', '用于估时与 TTS 指纹核对的 profile 名称'),
    'semantic.voice_task.require_validated_profile': ('要求已验证画像', 'true 时只认状态为 validated 且指纹匹配的 profile'),
    'semantic.voice_task.max_speed_factor': ('最大允许倍速倍率', '音频超长时允许 TTS 加速压缩的倍率上限（≥1.0）'),
    'semantic.voice_task.synthesis_max_retries': ('单句合成最大重试次数', 'GPT-SoVITS 失败或返回异常 WAV 时的重试次数'),
    'semantic.voice_task.emotion_bands.平述': ('平述情绪带系数', '平述情绪对应的时长折算系数'),
    'semantic.voice_task.emotion_bands.激动': ('激动情绪带系数', '激动情绪对应的时长折算系数'),
    'semantic.voice_task.emotion_bands.惊叹': ('惊叹情绪带系数', '惊叹情绪对应的时长折算系数'),
    # yolo
    'yolo.ocr_rec_model_path': ('OCR 识别模型路径', 'PP-OCRv6 small 推理权重（.onnx）'),
    'yolo.ocr_rec_keys_path': ('OCR 字符词典路径', '与 OCR 权重配套的字符集词典文件'),
    'yolo.crop_padding_px': ('HUD 裁剪外扩像素（px）', '检测框送入 OCR 前四周额外扩展的像素边距'),
    'yolo.debug_yolo_data': ('旁路落盘全量 YOLO 原始数据', '默认关闭；仅排查检测问题时开启写出 yolo_data.json'),
    'yolo.yolo.device': ('YOLO 推理设备', 'cuda（GPU 加速）或 cpu'),
    'yolo.yolo.enabled': ('启用 YOLO HUD 检测', '关闭后跳过画面 HUD 目标检测'),
    'yolo.yolo.model_path': ('YOLO 权重文件路径', '工作台合流线建议使用 best3.pt'),
    'yolo.yolo.conf_threshold': ('检测置信度阈值', '低于该分数的 HUD 框将被过滤'),
    'yolo.yolo.white_frame_mean_threshold': ('全白帧亮度阈值', '画面均亮达到此值视为闪光白屏跳过识别'),
    'yolo.yolo.skip_labels.*': ('跳过 OCR 标签', '不进入文字识别的检测类别名'),
    'yolo.pov_ocr.min_match_score': ('选手名匹配最低相似度', 'OCR 文本与本场名单模糊匹配下限（0~1）'),
    'yolo.pov_ocr.min_confidence': ('POV 识别最低置信度', '低于此值的 OCR 结果视为无效'),
    'yolo.pov_ocr.early_accept_confidence': ('早停采纳置信度', '达到该置信度即直接采纳，跳过后续增强重试'),
    'yolo.pov_ocr.enabled': ('启用 POV 选手名识别', '识别当前镜头正在观战的选手第一视角'),
    'yolo.pov_ocr.white_saturation_max': ('白字最大饱和度（HSV S）', '过滤 HUD 白色选手名的饱和度上限'),
    'yolo.pov_ocr.white_value_min': ('白字最小明度（HSV V）', '过滤 HUD 白色选手名的亮度下限'),
    'yolo.pov_ocr.white_ratio_threshold': ('白色像素占比下限', '低于此占比直接跳过 OCR 以省算力'),
    'yolo.pov_ocr.spectator_min_frames': ('自由视角判定连续帧数', '连续几帧未匹配到选手名则判定切出第一视角'),
    'yolo.timer_ocr.min_confidence': ('计时识别最低置信度', '低于此值的计时 OCR 读数将被丢弃'),
    'yolo.timer_ocr.lock_min_samples': ('锁钟最少一致样本数', '至少凑齐多少个一致采样点才锁定时间映射'),
    'yolo.timer_ocr.residual_tolerance_sec': ('时钟拟合残差容差（秒）', '单点读数偏离拟合时钟线的允许误差'),
    'yolo.c4_visual.window_frames': ('C4 检测滑动窗口（帧数）', '判断已下包视觉状态的历史窗口长度'),
    'yolo.c4_visual.min_present_frames': ('窗口内最少检出帧数', '窗内至少检出多少帧 C4 才确认已下包'),
    'yolo.sampling.phase2_interval_sec': ('Phase 2 抽帧步长（秒）', '每隔多少秒解码抽检一帧做 HUD 检测'),
    'yolo.sampling.alignment_initial_sec': ('段首密集读计时时长（秒）', '每段开头密集读倒计时以尽快锁钟'),
    'yolo.p2_local.memory_window_sec': ('内存帧缓存窗口（秒）', '在内存中保留最近多少秒原帧与框供补读（不落盘）'),
    'yolo.p2_local.compare_height_px': ('变化检测缩放高度（px）', '文字区域对比前归一化缩放的灰度图高度'),
    'yolo.p2_local.compare_shift_px': ('框抖动容忍平移（px）', '允许 ±N 像素对齐以吸收检测框微抖'),
    'yolo.p2_local.compare_diff_threshold': ('像素灰度差异阈值', '单像素灰度差超此值计为变化像素'),
    'yolo.p2_local.compare_change_ratio': ('触发重读的变化占比', '变化像素比例达标即认为文字刷新'),
    'yolo.p2_local.compare_confirm_samples': ('变化确认连续样本数', '连续几个采样点变化才触发实读 OCR'),
    'yolo.p2_local.timer_stable_ladder.*': ('退避步长（秒）', '锁钟后计时复核的对应阶梯间隔秒数'),
    'yolo.p2_local.pov_recheck_sec': ('POV 选手名复核间隔（秒）', '每隔多少秒复查一次当前视角选手名'),
    'yolo.p2_local.roster_fail_backoff_sec.*': ('重试间隔（秒）', '名单 OCR 连续失败时的对应阶梯等待秒数'),
    'yolo.p2_local.tracked_roi_max_sec': ('追踪 ROI 有效时长（秒）', '无新框时沿用上一帧检测框的最长秒数'),
    'yolo.p2_local.gap_open_after_sec': ('断档判定时长（秒）', '连续无有效读数超此秒数标记进入断档（gap）'),
    'yolo.p2_local.finalize_max_rereads': ('封口最大补读次数', '片段收尾核验时最多允许回溯补读的次数'),
}

_LIST_INDEX_RE = re.compile(r'\.\[\d+\]')


def normalize_schema_path(path: str) -> str:
    """把含数组下标的路径（如 a.bands.[0].f）归一为通配路径（a.bands.*.f）。"""
    return _LIST_INDEX_RE.sub('.*', path)


def lookup_field_meta(path: str) -> dict[str, Any]:
    """按精确路径或列表通配路径查找字段中文元数据。"""
    normalized = normalize_schema_path(path)
    label_desc = FIELD_METADATA.get(path) or FIELD_METADATA.get(normalized)
    choices = FIELD_CHOICES.get(path) or FIELD_CHOICES.get(normalized)
    suggestions = FIELD_SUGGESTIONS.get(path) or FIELD_SUGGESTIONS.get(normalized)
    meta: dict[str, Any] = {}
    if label_desc:
        meta['label'] = label_desc[0]
        if label_desc[1]:
            meta['description'] = label_desc[1]
    if choices:
        meta['choices'] = choices
    if suggestions:
        meta['suggestions'] = suggestions
    return meta


def lookup_section_meta(path: str) -> dict[str, str]:
    """按精确路径或列表通配路径查找分组中文元数据。"""
    normalized = normalize_schema_path(path)
    label_desc = SECTION_METADATA.get(path) or SECTION_METADATA.get(normalized)
    if not label_desc:
        return {}
    result = {'label': label_desc[0]}
    if label_desc[1]:
        result['description'] = label_desc[1]
    return result


def build_ui_schema() -> dict[str, Any]:
    """导出供前端消费的 Web UI 配置表快照。"""
    return {
        'config_labels': dict(CONFIG_ID_LABELS),
        'featured_groups': [dict(group) for group in FEATURED_GROUPS],
        'featured_fields': [dict(item) for item in FEATURED_FIELDS],
        'sections': {
            path: {'label': label, 'description': desc}
            for path, (label, desc) in SECTION_METADATA.items()
        },
        'fields': {
            path: lookup_field_meta(path)
            for path in (set(FIELD_METADATA) | set(FIELD_CHOICES) | set(FIELD_SUGGESTIONS))
        },
    }

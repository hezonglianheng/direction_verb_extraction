# encoding: utf8

"""
配置文件
"""

import hashlib
import os
from pathlib import Path

SENTENCE_LEN_LOWER_BOUND = 10
"""句子长度下界，单位为字符数"""
SENTENCE_LEN_UPPER_BOUND = 1000
"""句子长度上界，单位为字符数"""

FILTER_BATCH_SIZE = 1000
"""筛选阶段每个批次包含的句子数量"""

# 必须 >= FILTER_BATCH_SIZE：筛选前会把整批句子的 LTP 结果预填充进缓存，
# 容量不足时 LRU 会在读取之前就把本批淘汰掉，导致每句重跑一次模型。
CACHE_MAX_SIZE = FILTER_BATCH_SIZE * 2
"""句子任务缓存的最大容量，超过这个容量时会删除最旧的缓存项"""

LTP_BATCH_CHUNK = 32
"""LTP 批量推理时每组的句子数量。

同一组内会先按长度排序再送入模型：ltp.pipeline 使用 padding="longest"，
组内混入长句会把所有句子都填充到该长度（实测 64 句里混入一句 192 字长句慢 10.8 倍）。
32 在真实语料的长度分布下略优于 64。"""

# ---- 方位词后缀切分（修正 LTP 把「名词+方位词」并成一个 token）----
LOCATIVE_SPLIT_ENABLED = True
"""是否启用方位词后缀切分。默认开启。

开启后，LTP 输出里以方位词结尾、词性为 nl 的 token 会在写缓存前被切开，
并用「已分词」模式重跑 pos/dep/sdp。筛选阶段与空间 agent 阶段的 CWS/POS/DEP/SDP
产物都会随之改变——索引会位移，所以已有产物必须整批重跑，不能增量续跑。

（说明与代码对齐：常量是 True，允许切分的词性只有 LOCATIVE_SPLIT_ALLOWED_POS 里的
nl 一项。旧注释写「默认关闭」「n/nl」，会让人按「没开切分」或「n 也能切」去理解
已有产物的下标口径，故改正。）"""

LOCATIVE_SPLIT_VOCAB_FILE = "config_files/localization/localization_vocab.json5"
"""后缀词表。相对路径按 _PROJECT_ROOT 解析，保证 spawn 出的子进程读到同一份文件。"""

LOCATIVE_SPLIT_ALLOWED_POS = frozenset({"nl"})
"""允许切分的词性。nl 正是并词的主要标签（树上/墙上/门外），但也是误切的主要来源。"""

LOCATIVE_SPLIT_SUFFIX_EXCLUDE = frozenset({"东", "西", "南", "北", "内", "左", "右"})
"""从后缀集合里剔除的单字：这些字作后缀时几乎总是构词成分，而不是独立的方位词。

西/东/南/北 → 避免「东西」（n，事物）被切成 东+西、「南北」同理；
内 → 避免 国内/体内/室内/室外 被切开；
左/右 → 避免「左右」被切开。
代价是 城东/村西/校内 这类少见形式不再切分。开启后最该按真实语料调的就是这一项。"""

LOCATIVE_SPLIT_TOKEN_BLACKLIST = frozenset({
    # 词典化名词：切成方位词是错的
    "东西", "海外", "意外", "左右",
    # 以「内」构词（「内」已被排除，这里是双保险）
    "国内", "体内", "室内", "室外",
    # localization_vocab.json5 注释点名的「LTP 倾向整体标注」案例：
    # 先保守不切，跑真实语料后再逐条裁定是否要拆出方位词
    "身上", "脸上", "心里", "嘴里", "手上", "脚下",
    "乡下", "地下", "手下", "心中", "背后",
})
"""整词命中即不切分。"""

TOKENIZER_NAME = "ltp"
"""分词与句法分析的引擎名，与 LTP_MODEL_PATH 一并记进产物，用来判断旧产物能否复用"""


def _resolve_local_path(path: str | Path) -> Path:
    """按 locative_split 的口径解析相对路径：项目根目录优先，其次 cwd"""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    project_candidate = _PROJECT_ROOT / candidate
    if project_candidate.is_file():
        return project_candidate
    return Path.cwd() / candidate


def _file_sha256(path: str | Path) -> str:
    """词表内容指纹；文件不存在时返回 "missing"，不阻断签名生成"""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "missing"


def segmentation_signature() -> dict:
    """本次分词口径的签名：引擎、模型路径、后缀切分开关、词表与排除规则

    后缀切分会改变 tokens 与下标（见 LOCATIVE_SPLIT_ENABLED），所以**切分配置变了，旧产物
    的下标一律不可复用**。把这几项写进运行汇总，事后才能判断某份产物是哪个口径跑出来的、
    要不要整批重跑——光看「索引对不上」分不清是代码改了还是配置改了。

    词表文件只记路径不够：同一路径下的内容被替换后，token 会变而签名不变。因此额外记录
    词表内容的 sha256。后缀排除集与整词黑名单同样直接决定切分结果，也一并入签名。

    Returns:
        dict: 可直接 json 序列化的签名；值一律取字符串或有序列表，便于与历史产物逐字段比。
    """
    vocab_path = _resolve_local_path(LOCATIVE_SPLIT_VOCAB_FILE)
    return {
        "tokenizer": TOKENIZER_NAME,
        "model_path": LTP_MODEL_PATH,
        "locative_split_enabled": LOCATIVE_SPLIT_ENABLED,
        "locative_split_vocab_file": LOCATIVE_SPLIT_VOCAB_FILE,
        "locative_split_vocab_sha256": _file_sha256(vocab_path),
        "locative_split_allowed_pos": sorted(LOCATIVE_SPLIT_ALLOWED_POS),
        "locative_split_suffix_exclude": sorted(LOCATIVE_SPLIT_SUFFIX_EXCLUDE),
        "locative_split_token_blacklist": sorted(LOCATIVE_SPLIT_TOKEN_BLACKLIST),
    }


# ---- 模型请求策略：超时、重试与预算 ----
# 三者集中在配置里，是为了让「这一轮跑批允许花多少」成为可记录、可复现的口径，
# 而不是分散在 SDK 默认值与各 agent 的 try/except 里。
REQUEST_TIMEOUT_SECONDS = 120
"""单个模型请求的超时秒数

底层 SDK 自己有默认超时，但那条默认值不进运行清单、也无法按实验调整；这里显式给一个，
并由 agents.get_model 传下去。超时后由 retry.call_with_retry 按下面的重试参数补发。"""

LLM_MAX_RETRIES = 6
"""单个模型请求在**首次之外**最多重试几次（默认 6，即最多 7 次请求）

只重试超时、连接失败、限流与可恢复的 5xx（见 retry.RETRYABLE_STATUS_CODES）；
401/403/400/404/422 这类配置错误不重试。模型配置里写了 "max_retries" 时以模型配置为准。
"""

LLM_RETRY_BACKOFF_SECONDS = 1.0
"""首次重试前的等待秒数；之后按 2 的幂指数增长"""

LLM_RETRY_BACKOFF_MAX_SECONDS = 60.0
"""单次重试等待的上限（含指数增长后的封顶值）"""

LLM_RETRY_JITTER_SECONDS = 0.5
"""每次退避额外叠加的随机抖动上限，避免多个模型/候选同时重试把限流打得更死"""

# ---- 温度参数（见 temperature_policy.py）----
LLM_TEMPERATURE_ENABLED = False
"""是否把模型配置里的 temperature 传给接口（全局总开关）

False（默认）：同步链路、原生 Batch 与批处理回退都不发送 ``temperature``；
模型配置（含 ``disable_thinking`` 的 extra_body/model_kwargs）写了也一律忽略，
用于跨厂商统一口径，避免不同模型对默认值/固定值/不支持字段的差异污染实验。

True：模型配置里有可解析的 ``temperature`` 就发送（0 保留）；缺失或非法时向
stderr 告警一次并省略该字段，请求照常继续，不补任何默认值。

这是唯一的开关，不提供模型级或命令行覆盖：所有阶段（含 pipeline 子进程）
都从本文件读取，避免同一次跑批里两条链路口径不一致。"""

# ---- 批量推理（见 batch_inference.py）----
BATCH_MODE = "auto"
"""批量推理的默认模式：auto / native / off（命令行 --batch 可覆盖）

auto：模型配置声明了可用批量入口（OpenAI、OpenRouter，或显式 batch 配置）就走原生
Batch；否则同步执行。native：必须用原生，不可用即报错。off：完全走原同步链路。
"""

BATCH_POLL_SECONDS = 30.0
"""轮询原生 batch 状态的间隔秒数"""

BATCH_TIMEOUT_SECONDS = 86400.0
"""等待单个原生 batch 完成的上限秒数（0 = 不限）

超时不会重复提交：batch ID 已写进 `<结果>.batch-cache.jsonl.jobs.json`，下次加
--batch-resume 先收旧批。原生 batch 的完成窗口通常是 24 小时，默认与它对齐。
"""

BATCH_CHUNK_SIZE = 5000
"""一个原生 batch 最多包含多少条请求；超出会分片提交（每片一个 batch）"""

VOTING_MODEL_WORKERS = 0
"""多模型投票时同时跑几个模型；0 = 配置了几个模型就同时跑几个

每个模型内部仍按 --workers 并发处理记录，所以总线程数约为
``模型数 × --workers``。模型调用是 IO 密集的，Linux 128 逻辑核下这样用是预期的；
若接口侧有限流，可把本项调小，或同时调小 --workers。
"""

EVALUATE_WORKERS = 8
"""同义判断评测时，单个模型内部的并发请求数（``evaluate --workers`` 可覆盖）

评测是纯 IO 密集的（每条请求只带句对，不做 LTP），默认比标注阶段高；
接口限流时调小本项。
"""

EVALUATE_MODEL_WORKERS = 0
"""同时评测几个模型；0 = ``--models`` 给了几个就同时跑几个

每个模型内部仍按 EVALUATE_WORKERS 并发，所以总线程数约为
``模型数 × EVALUATE_WORKERS``。某个模型失败不会取消其他模型，各自写报告。
"""

CANDIDATE_MAX_REQUESTS = 8
"""一条候选最多发几次模型请求（0 表示不限）

一条语料会按替换词展开出多个候选，单个候选的失败重试会被候选数放大成整批的倍数。
预算按候选作用域计（一条 graph.invoke = 一条候选，a/b 两侧与重试共用这一份，见
spatial_agents.BaseAgent.budget_scope）；超预算的候选不再继续问，如实记为失败并转入复核
（见 spatial_agents.RequestBudgetExceeded）。"""

BATCH_MAX_REQUESTS = 0
"""整批最多发几次模型请求（0 表示不限）

所有 agent 共用一份计数，不受候选作用域影响（见 spatial_agents.BatchRequestBudget）。
达到上限后余下的调用一律不再发请求，记录照常落盘、admission.review_required 记 True，
留给人工复核。候选预算管「一条候选内别被重试放大」，这条管「候选乘记录别没有上限」。"""

# ---- 提示词缓存（见 annotate/prompt_cache.py）----
PROMPT_CACHE_WARMUP_TTL_SECONDS = 300.0
"""同一稳定前缀的冷启动门控有效期（秒）

供应商（ZenMux / Anthropic / 千问）的显式缓存默认 TTL 为 5 分钟，命中会重置。
门控在同一前缀的首个请求完成后放行并发请求；超过本值后重新做一次冷启动，
避免把「曾经写过缓存」误当成「现在仍然命中」。只影响调度，不改变请求内容。
"""

PROMPT_CACHE_ENABLED = True
"""是否允许按模型家族注入显式缓存断点（全局总开关）

True 时 Claude 与 `PROMPT_CACHE_QWEN_EXPLICIT_MODELS` 里的千问模型会收到
`cache_control`；其他模型按各自的自动缓存策略走，不补字段。
False 时**所有模型都不注入**，用于对照实验或网关不接受该字段时回滚——这是排在单个模型
配置之前的总开关。统计不受它影响，token 账仍然继续采集。单个模型可在 api_keys.json 里用
"prompt_cache" 覆盖自动判断："auto" 按模型标识识别，"explicit" 强制启用，
"off"/"implicit" 关闭。

范围说明：本开关管的是本项目自己加的块级断点（system 末块 + user 稳定段末块）。deepagents
自带的 Anthropic 缓存中间件只在模型是 ChatAnthropic 时生效；本项目 ZenMux 的 Claude 与
GPT/Gemini 都走 provider="openai"（ChatOpenAI 兼容接口），该中间件不注入。若将来改用
provider="anthropic"，框架会自行加 tools/system/顶层断点，本开关管不到它，断点总数也会
接近 Anthropic 的 4 个上限。"""

PROMPT_CACHE_QWEN_EXPLICIT_MODELS = (
    # 千问官方显式缓存支持列表里、当前可能实际送出的模型。普通条目匹配本名及
    # 「本名-后缀」；末尾带 ``*`` 的条目按前缀匹配（例如 ``qwen4*`` 覆盖
    # qwen4-max、qwen4-max-preview、qwen4.1-max 等整代模型）。
    # 新增模型直接在这里加：普通模型追加本名，整代前缀追加 ``前缀*``。
    "qwen4*",
    "qwen3.8-max",
    "qwen3.8-flash",
    "qwen3.8-2.4t-a95b",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.7-flash",
    "qwen3.6-plus",
    "qwen3.6-flash",
    "qwen3.5-plus",
    "qwen3.5-flash",
    "qwen-plus",
)
"""自动识别为显式缓存的 Qwen 模型白名单（见 annotate/prompt_cache.py）

普通条目匹配模型名本身，或「模型名-后缀」；末尾带 ``*`` 的条目按前缀匹配。
刻意不用「模型名含 qwen」：本地 Qwen/Qwen3.8-27B、未验证的第三方 Qwen 端点和
不支持显式缓存的旧模型都不该收到 cache_control（网关拒绝时整条请求失败）。

ZenMux 文档写 Qwen 最小 256 tokens，千问官方文档写 1024；这里按更保守的 1024
理解，只负责决定**是否注入断点**。实际是否命中由供应商按真实 token 数判断。
新增未列入的模型可显式写 ``"prompt_cache": "explicit"`` 强制启用，或直接加到
本白名单里。"""

# FILTER_WORKERS = 0
FILTER_WORKERS = 1
"""筛选阶段进程数，0 表示自动使用 CPU 核数。

实测在 config.LTP_DEVICE = "cuda" 时，单张 GPU 上开 2 个进程仅比单进程快约 1.2 倍，
却要多一份 LTP 模型副本（约 0.66GB 显存）和约 5s 的进程启动开销；配合 LTP 批量推理后
单进程已能打满单卡，故默认为 1。config.LTP_DEVICE = "cpu" 时没有显存副本，但每多一个
进程仍会多一份模型内存与启动开销，是否加速取决于 CPU 核数与批大小，需要实测。多进程
分支保留在 entry_in_linux.py 与 entry_in_win.py 中，需要时改回即可；命令行
--filter-workers 可以临时覆盖，不必改文件。"""

FILTER_PREFETCH_BATCHES = 1
"""单进程筛选时允许后台预计算的批数（1 = 当前批等 LLM 时算下一批；0 = 完全串行）

只影响单进程分支；多进程分支已有在途批次。预取批数越大，LTP/规则与 LLM 的重叠越多，
但内存里同时保留的批结果也越多，故默认只领先一批。调大时必须同步保证
``CACHE_MAX_SIZE >= FILTER_BATCH_SIZE * (FILTER_PREFETCH_BATCHES + 1)``，否则 LTP
缓存会淘汰仍在生产的批，触发重复推理。"""

EXTRACT_WORKERS = 4
"""文本切句阶段的并发线程数（0 = 自动使用 CPU 核数，最多 8）

这一阶段只做 JSONL 读取、StnSplit 与空白切分，不碰 GPU；用线程池是因为切句是轻量调用，
线程比进程省掉重复 import 与模型副本。默认 4 已经能把 I/O 与切句的重叠做起来；
原始语料很小或磁盘很慢时可调小。"""

EXTRACT_PREFETCH_ITEMS = FILTER_BATCH_SIZE * 2
"""切句预取队列最多囤多少个句子（留给筛选消费的缓冲）

预取线程与规则筛选并行：生产者只比消费者最多快这么多条，避免大语料下把整份语料读进内存。
太小会让两边频繁互相等待，太大则失去内存上界。"""

SENTENCE_DEDUP_WINDOW = 200_000
"""句子去重窗口：只记住最近多少个词表初筛后的唯一句哈希

规则：按词表初筛后的**原句精确匹配**，保留首次出现；窗口满时淘汰最早的哈希。
0 表示关闭去重。之所以默认用有界窗口而不是全量集合，是为了不让抽取阶段从
「流式、内存有界」退化成 O(全语料)：

- 200k 窗口约 20–30MiB（128 位哈希 set + deque，实测约 90–100B/条）；
- 实测重复大多发生在邻近位置，10 万句窗口已能覆盖约 77–86% 的重复；
- 窗口越大去重越彻底，跨窗口的旧重复仍可能再次产出，这是有意的空间取舍；
- 设为大于语料唯一句数的值等价于全量去重（7.8M 句约 0.6GiB），由使用者显式承担。
"""

SCREEN_MODEL = "deepseek-flash"
"""LLM 筛选默认使用的模型配置名（model_config/api_keys.json 里的键）

只有 system_prompt/extract/screen_*.txt 填了正文时才会真正读这份配置、建模型；提示语为空时
筛选器直接跳过，不要求本机存在该模型配置。"""

SCREEN_WORKERS = 8
"""LLM 筛选阶段的批请求并发线程数（模型调用是 IO 密集的）

限流时调小本项，或改用更快的模型。"""

SCREEN_BATCH_SIZE = 20
"""每次 LLM 请求最多放入多少条待筛选语料

含义是「句子 + 目标词」判定项的数量：同一句里有多个方位词/趋向动词时，每个词各算一项
（单条的判据与批处理之前完全一致）。固定组批时请求数为 ceil(获准发送的未缓存项数 / 本值)，
开启 SCREEN_ADAPTIVE_BATCHING 后，小批任务可能拆成更多请求以利用空闲线程。
本值越大单次 prompt 越长、漏项/截断风险也越高。小于 1 时按 1 处理。"""

SCREEN_ADAPTIVE_BATCHING = True
"""待发送批请求不足 SCREEN_WORKERS 时，均匀拆小以提高并发利用率。

例如 40 项、每批最多 20 项、8 线程：从 2 个请求改为 8 个请求（每个 5 项）。
先去重、查缓存、预占条数额度，再分批；并发仍不超过 SCREEN_WORKERS。
已有足够批请求时保持固定组批。小批会增加请求数及重复提示词开销，实际速度取决于
服务端并发能力和限流；请求配额紧张时可设为 False，恢复固定组批。
"""

# SCREEN_MAX_ITEMS = 100000
SCREEN_MAX_ITEMS = 0
"""LLM 筛选累计最多向模型发送多少条语料（<=0 表示不限）

计数单位同样是「句子 + 目标词」判定项，按缓存未命中的首次发送计；重试、缓存命中不重复计数。
达到上限后不再发新的筛选请求，剩余语料原样保留（screening.source=limit），不阻断语料落盘。
多套规则同时运行时共用这一个总额度。"""

SCREEN_CACHE_MAX = 10000
"""LLM 筛选按 user message 缓存的最大条数

缓存跨批保留，命中的重复句/重复词不再发请求；但语料是流式的，无上限的 dict 会一直吃内存，
所以按插入顺序淘汰最旧的一条（近似 LRU 的 FIFO，足够应付重复句集中在邻近批次的情形）。"""

# ---- 本地部署模型服务（OpenAI 兼容，见 extract/local_model_service.py）----
# 使用本地小模型时，在 model_config/api_keys.json 的对应模型配置里加 "local_service" 块；
# 模型的请求地址仍写在该条目的 "base_url"（例如 http://127.0.0.1:8000/v1）。
# 下面的值只是 local_service 未显式给出时的默认值。
LOCAL_MODEL_SERVICE_DIR = "/home/qinyuhang/model_service"
"""本地推理服务代码目录（含 service.sh）。相对路径按项目根目录解析。"""

LOCAL_MODEL_SERVICE_START_COMMAND = ("bash", "service.sh", "start", "--wait")
"""启动命令；在 LOCAL_MODEL_SERVICE_DIR 下执行。

默认的 service.sh start --wait 会一直等到 /health 就绪；换自定义服务时请保证命令返回时
模型已可连接，或通过 local_service.health_timeout 让本模块继续轮询健康检查。
"""

LOCAL_MODEL_SERVICE_STOP_COMMAND = ("bash", "service.sh", "stop")
"""停止命令；在 LOCAL_MODEL_SERVICE_DIR 下执行。"""

LOCAL_MODEL_SERVICE_STATUS_COMMAND = ("bash", "service.sh", "status")
"""查询服务状态的命令；退出码约定：0=运行且健康，1=进程在但不健康，3=未运行。

用于区分“本次程序启动的服务”和“用户事先已启动的服务”：只有前者会在程序结束时被关闭。
自定义服务没有状态命令时，可在 local_service 里写 "status_command": null；此时无法区分
服务是否由外部启动，程序会按“本次负责启动并关闭”处理。
"""

LOCAL_MODEL_SERVICE_HEALTH_PATH = "/health"
"""健康检查路径。会拼到 base_url 去掉末尾 /v1 后的地址上。"""

LOCAL_MODEL_SERVICE_PID_FILE = ""
"""本地服务 PID 文件；留空时默认 <service_dir>/run/server.pid。

只用于在 stop 前确认“要停的还是本次启动的那个进程”。服务被人工或其他实例替换后，
PID 不一致就跳过 stop，避免误停新服务；文件不存在时也按“对象已变化”处理。
自定义服务没有 PID 文件时可在 local_service 里写 "pid_file": null。"""

LOCAL_MODEL_SERVICE_START_TIMEOUT_SECONDS = 14400
"""启动命令的超时秒数（默认 4 小时，与 model_service/service.sh 的首次下载/加载窗口对齐）"""

LOCAL_MODEL_SERVICE_HEALTH_TIMEOUT_SECONDS = 14400
"""启动命令返回后，继续等待 /health 就绪的超时秒数"""

LOCAL_MODEL_SERVICE_STOP_TIMEOUT_SECONDS = 90
"""停止命令的超时秒数；超时只告警，不阻断程序退出

默认 90s：model_service/service.sh stop 自身最多等 45s（SIGINT）+20s（SIGTERM）+1s，
留出余量，避免外层先超时、服务其实还在退出。
"""

LOCAL_MODEL_SERVICE_STATUS_TIMEOUT_SECONDS = 30
"""状态命令的超时秒数"""

LOCAL_MODEL_SERVICE_EXTRA_ENV = {}
"""启动子进程额外注入的环境变量（local_service.extra_env 可覆盖）

默认启动 service.sh 时会自动补 STARTUP_TIMEOUT，与上面的启动超时保持一致；
其他变量（例如 STARTUP_IDLE_TIMEOUT）可按需写在这里或 local_service.extra_env。
"""

# ---- 趋向动词三元组的目标物义原闸门（用户可直接改这一节）----
# 判定口径：
#   目标物：至少一个义项的义原沿 hypernym 到达 DIRECTION_TARGET_SEMEME_ROOTS 之一。
#   动词  ：仍会抽取并写入三元组，但**不参与语义筛选**（可以为空）。
#   参照物：仍会抽取并写入三元组，但**不参与语义筛选**（可以为空）。
# 写法一律用 HowNet 的「英文|中文」义原名。写根义原会同时接受它的全部下位义原。
# 改动后重新跑筛选即可；旧语料不会自动回溯重判。改完请把
# DIRECTION_SEMEME_POLICY_VERSION 加 1，日志里才能区分是哪一版口径跑出来的。

DIRECTION_TARGET_SEMEME_ROOTS = frozenset({"physical|物质"})
"""目标物（发生位移的物体）必须是实际物体；只认 physical|物质 子树。

人的义原链是 human|人 → AnimalHuman|动物 → animate|生物 → physical|物质，因此
「他/她/孩子」这类会通过；organization|组织、fact|事情、mental|精神等不会通过。
"""

DIRECTION_SEMEME_POLICY_VERSION = 2
"""本版义原口径的版本号；改上面的集合后请加 1（会写进每条语料与筛选日志）

版本 2：移除动词义原筛选，只保留目标物 physical|物质 判定。
"""


def direction_sememe_policy() -> dict:
    """当前趋向动词义原口径的可序列化快照，供语料与日志留痕"""
    return {
        "version": DIRECTION_SEMEME_POLICY_VERSION,
        "target_roots": sorted(DIRECTION_TARGET_SEMEME_ROOTS),
        "verb_filtering": False,
        "reference_filtering": False,
    }


_PROJECT_ROOT = Path(__file__).resolve().parent
"""项目根目录（config.py 所在目录），与运行时 cwd 无关"""

# 优先级：环境变量 > 项目根目录下的本地模型
# 环境变量可填本地目录的绝对路径，也可填 HuggingFace 模型名（如 "LTP/small"）。
# 注意：子进程（spawn）会重新 import 本模块，因此运行期修改该属性不会传播到子进程，请用环境变量。
LTP_MODEL_PATH = os.environ.get("LTP_MODEL_PATH") or str(_PROJECT_ROOT / "LTP_model" / "base2")
"""LTP 模型加载路径。默认加载项目根目录下的 base2 基础模型（LTP_model 在 .gitignore 中，
故新克隆的仓库需自行将模型放置于 config.py 同级目录），如需加载其他本地或线上模型，
可修改此值或设置 LTP_MODEL_PATH 环境变量。必须是 str：LTP() 内部会调用 .split("@")，不支持 Path。"""

# ---- Stanza 句法分析（analyze_tools/stanza_analysis）----
STANZA_MODEL_DIR = os.environ.get("STANZA_MODEL_DIR") or str(
    _PROJECT_ROOT / "stanza_models"
)
"""Stanza 模型的下载与加载目录，默认项目根目录下的 stanza_models/。

`analyze_tools/stanza_analysis/analyze_stanza.py` 的 --download-model 和常规分析
都以本变量为默认模型目录；也可用 STANZA_MODEL_DIR 环境变量覆盖。该目录已在
.gitignore 中忽略，不随仓库提交。"""

# ---- HanLP 句法分析（analyze_tools/hanlp_analysis）----
HANLP_MODEL_DIR = os.environ.get("HANLP_MODEL_DIR") or str(
    _PROJECT_ROOT / "hanlp_models"
)
"""HanLP 模型的缓存根目录，默认项目根目录下的 hanlp_models/。

根目录 `download_hanlp_models.py` 会把该目录写入 HANLP_HOME；分析工具的
`--download-model` 委托该脚本，常规分析也以它为模型根目录。也可用 HANLP_MODEL_DIR
环境变量覆盖。该目录已在 .gitignore 中忽略，不随仓库提交；不同语言的模型会缓存在
其下的 `mtl/<模型名>/`。"""

LTP_DEVICE = "cpu"
"""LTP 推理设备：cpu / gpu / gpu:N / cuda / cuda:N / auto。默认 cpu。

直接修改本变量的值即可，不需要设置环境变量；修改后重启进程生效。

- ``cpu``：强制在 CPU 上推理；即使当前机器有可用 GPU，也不会调用 CUDA。
- ``gpu`` / ``cuda``：在默认 GPU 上推理；``gpu:1`` / ``cuda:1`` 可指定索引为 1 的卡。
  GPU 是 ``cuda`` 的别名；当前进程看不到 CUDA 设备时，首次加载 LTP 会直接报错，
  而不是悄悄回退到 CPU。
- ``auto``：有可用 CUDA 就用 GPU，否则 CPU（改动前的旧行为）。

本变量是设备选择的唯一来源，不再读取同名环境变量；这样不会出现「改了配置文件，却被
shell/nohup/CI 里遗留的环境变量覆盖」的情况。子进程（spawn）会重新 import 本模块，
因此对配置文件的修改会传播到新进程，但运行中修改属性不会影响已加载的模型。

LTP() 构造函数本身只会把权重反序列化到 CPU（``ltp.nerual._from_pretrained`` 的
``map_location="cpu"``）；真正决定 ``pipeline`` 把张量送到哪里的，是模型自身的
``device`` 属性。因此必须在加载后调用 ``model.to(device)``（见
``extract/sentenceTable.py::_get_ltp``）：LTP 的 ``BaseModule.to`` 会同步更新所有
子模块的 ``_device``，``pipeline`` 随后按 ``self.device`` 搬运输入。"""

# LTP支持的任务：分词 cws、词性 pos、命名实体标注 ner、语义角色标注 srl、依存句法分析 dep、语义依存分析树 sdp、语义依存分析图 sdpg
CWS = "cws"
"""分词"""
POS = "pos"
"""词性标注"""
NER = "ner"
"""命名实体标注"""
SRL = "srl"
"""语义角色标注"""
DEP = "dep"
"""依存句法分析"""
SDP = "sdp"
"""语义依存分析树"""
SDPG = "sdpg"
"""语义依存分析图"""

# ---- 新句法后端（extract 迁移）----
# 生产新链路默认 Stanza；旧 LTP 入口需要显式 --nlp-backend ltp。
NLP_BACKEND = os.environ.get("EXTRACT_NLP_BACKEND") or "stanza"
"""默认句法后端：stanza / spacy。缺省不是 ltp。"""
NLP_DEVICE = "cpu"
"""后端推理设备：cpu / cuda / cuda:N / auto。"""
NLP_INPUT_MAX_CHARS = 5000
"""预分块结果上限；超限块丢弃并报告，不等同于句长上限。"""
NLP_WORKERS = 1
"""NLP 推理执行者数量；默认单实例串行。"""
NLP_PREFETCH_BATCHES = 1
"""在 LLM/规则筛选期间允许预取的 NLP 批次数。"""
NLP_BATCH_SIZE = 32
"""后端批处理大小。"""
STANZA_LANG = "zh-hans"
"""Stanza 语言代码。"""
STANZA_PACKAGE = "default"
"""Stanza package 名称；实际解析到的处理器会写入签名。"""
SPACY_MODEL = "zh_core_web_sm"
"""spaCy 中文模型名；仅 spaCy 后端需要。"""
TOKEN_SPLIT_CONFIG = "config_files/tokenization/locative_splits.json5"
"""分词修正/保护词配置。"""
HOWNET_WORD_CACHE_MAX_SIZE = 10000
"""HowNet 词级缓存上限。"""
HOWNET_ANCESTOR_CACHE_MAX_SIZE = 10000
"""HowNet 义原祖先路径缓存上限。"""
EXTRACT_SCHEMA_VERSION = "2.0"
"""新语料记录 schema 版本。"""

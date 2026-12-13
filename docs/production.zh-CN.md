# 低成本 PDF OCR 工程评估与运行手册

2026-12-12 · Windows x64，Intel Core i5-11400H，12 个逻辑处理器，约 24 GiB 内存，推理只用 CPU。[逐页数据与压测结果](ocr-results.json) · [使用说明](../README.zh-CN.md)

## 适用范围

建议把 `ocr` 用在本地档案解析、横排学术论文/报表结构化 Markdown 转换和有原件可复核的批量流程。低配机器可先用 Tiny 工作池，输入可能卡死时打开 `--isolate`。需要更高中文覆盖率或扫描件公式/小字精度时，优先启用 Small 并配合 `setup --formula` 安装纯 Rust 进程内 ONNX 公式识别模型（Pix2Text-MFR-1.5）。当前版本已支持原生 PDF 文本层与 2D 矢量公式重建、扫描件物理去偏/去印章/匀光、自适应降 DPI 防止超大图失败、有框/三线表/无框对齐表 HTML `<table>` 重建、N 栏递归 XY-Cut 读序、以及页眉页脚与旋转边栏戳自动剥离；`document.md` 输出干净语义 Markdown，复核元数据与裁切证据保留在 `audit.json`、`document.txt` 和 `review.html`。竖排、手写混排及极端模糊扫描仍需人工复核。

### 为什么改变原来的路径

| 原项目中影响实际使用的环节 | 当前处理方式 | 剩余限制 |
| --- | --- | --- |
| `analyze` 解包并缓存多页，部分路径只取一张内嵌图 | Hayro 合成完整可见页，识别一页就写一页 | 原始文件和 PDF 解析器内部数据在文档期间仍驻留 |
| 英文双识别器、跨页处理和多轮反向渲染开销高 | 常驻 PP-OCRv6，按需对少数候选行做二次识别 | 字符集、扫描质量、方向会限制识别率 |
| 批量任务缺少限流，个别卡住的调用会阻塞后续任务 | 路径队列有界，限制推理线程，可选子进程、系统配额和超时重建 | 子进程异常时当前文件失败，需要上层决定是否重试 |
| 历史演示把合成结果写成综合分 | 保留研究命令，标明标注信息的参与方式，另做整页文字对照和压测 | 公开小样本不足以证明真实业务准确率 |
| 复核者难以定位存疑文字 | 输出原图裁切、坐标、最弱字符分、候选和输入摘要 | 模型高置信错误和整行漏检可能无法触发提示 |

历史 `benchmark` 使用十份自行生成的 PDF，读取标注框和部分公式提示，阅读顺序评估使用标注表格掩膜，公式评分包含词元匹配。旧记录中的 98.43% 只适用于该实验。`analyze`、`benchmark` 和静态 React 演示保留用于研究与回归。部署路径和旧流程分开，详见[原消融记录](../BENCHMARK.md)。

## 同类开源方案与质量目标

[OmniDocBench v1.6_full 官方榜单](https://github.com/opendatalab/OmniDocBench#end-to-end-evaluation)按整页 Markdown 评测，综合分取文字相似度、表格 TEDS、公式 CDM 的平均值。下表摘取部分公开记录。它们没有在本机运行，不能用下表判断本机耗时或内存。

| 方案 | 模型规模 | 综合分 ↑ | 文字编辑距离 ↓ | 公式 CDM ↑ | 表格 TEDS ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| PaddleOCR-VL-1.8 | 0.9B | 97.43 | 0.0259 | 98.25 | 96.63 |
| Ki-OCR | 1.3B | 97.27 | 0.0241 | 97.59 | 96.64 |
| Sangfor-OCR | 1.2B | 97.12 | 0.0288 | 98.59 | 95.65 |
| MinerU2.5-Pro | 1.2B | 95.75 | 0.0360 | 97.45 | 93.42 |
| GLM-OCR | 0.9B | 95.22 | 0.0440 | 97.18 | 92.83 |

如果交付物要求结构化 Markdown，PaddleOCR-VL-1.8 是值得在目标设备上单独复测的参照。当前 CPU 路径选用 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 的轻量检测与识别模型，方便按行返回，可用线程、像素、候选个数约束计算。Tiny 的[检测](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx)和[识别](https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx)合计 6.24 MB，Small 的[检测](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx)和[识别](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx)合计 31.04 MB。两者的词典分别含 6,904 和 18,708 个字符，另加空格和 CTC 空白。磁盘体积不等于运行内存。不同版本模型、词典和运行库的校验值见[资源清单](../crates/neural-tribunal/src/weights.rs)。

[olmOCR-bench 数据说明](https://huggingface.co/datasets/allenai/olmOCR-bench/blob/main/README.md)列出 1,403 份 PDF、8,413 个上游检查项（含 ArXiv 数学、旧扫描数学、表格关系、旧扫描、页眉页脚、多栏、小字）。此前 Tiny 基线版本因 `document.md` 4 空格缩进（全部变成代码块）、内联 `[REVIEW]` 污染、缺少原生 PDF 2D 数学与视觉公式解码、缺少 HTML 表格结构、未剥离页眉页脚以及 150 DPI 超像素上限报错，综合分仅 26.9%（30 份失败）。当前优化版已针对上述 7 项根因完成纯 Rust 改造，但**尚未在本机重跑完整 1,403 份 PDF 的官方评分**；新分数需先执行 `forensic-pdf setup --tiny --formula`（或 `forensic-pdf setup --formula` 配合 Small）并在冻结版本上用[官方评测代码](https://github.com/allenai/olmocr/blob/main/olmocr/bench/benchmark.py)实测确认。不能用 `1 − CER` 折算。

## 本机文字评测

使用 [OmniDocBench 公开数据](https://huggingface.co/datasets/opendatalab/OmniDocBench/tree/aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec)的整页图像。输入不带标注框、标准答案或语言提示。对照组在同一台 CPU 上运行 RapidOCR 3.10.0 默认流程，ONNX Runtime 1.31.0，算子内 2 线程、算子间 1 线程。两套实现共享 PP-OCR 系列技术，预处理、检测后处理、读序、低分行筛选不同。对照反映整条流程的差异。

- 开发集按图像文件名 SHA-256 排序，筛选标记为单栏且全文只有标题、正文、页眉、页脚、页码、脚注的页面，要求每个区域有文字和顺序，并排除含 `$` 的页面。简中、英文、中英混排各取前 10 页。30 页中有 20 页来自幻灯片。
- 追加集排除前 30 页和所有 PPT2PDF，保留上述文本条件，解除单栏和语言限制，得到 17 页。与开发集按图像名去重，未按书籍或来源隔离。开发集用于改进读序，追加集曾用于排查超大图解码，两个集合都不能当作独立盲测。
- 参考文本按标注顺序拼接，预测文本按实际输出顺序拼接，包括所有待复核行。双方删除 Unicode 空白，保留大小写和标点。总 CER 等于逐页 Levenshtein 编辑次数之和除以总参考字符数，越低越好。遗漏、插入、错序都计入。该口径不衡量空格、语义排版、表格和数学。

| 样本 | 页数 | 参考字符 | Tiny CER | Small CER | RapidOCR CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发集 · 简体中文 | 10 | 2,027 | 2.42% | 1.87% | 1.92% |
| 开发集 · 英文 | 10 | 2,803 | 2.32% | 2.18% | 3.50% |
| 开发集 · 中英混排 | 10 | 5,828 | 11.68% | 6.97% | 49.50% |
| 开发集合计 | 30 | 10,658 | 7.46% | 4.74% | 28.35% |
| 追加集合计 | 17 | 9,904 | 18.82% | 18.64% | 44.86% |

| 逐页指标 | Tiny | Small | RapidOCR |
| --- | ---: | ---: | ---: |
| 开发集 CER 中位数 | 3.38% | 2.19% | 2.41% |
| 追加集 CER 中位数 | 4.29% | 4.37% | 4.91% |
| 开发集单页耗时中位数 | 412 ms | 1,348 ms | 2,966 ms |
| 追加集单页耗时中位数 | 560 ms | 2,277 ms | 2,908 ms |

本机单文档测试使用 2 个推理线程。Rust 时间来自 `page.elapsed_ms`，RapidOCR 时间取 Python 调用前后差值。采集期间存在其他负载，缓存、初始化和报告生成的计时边界不同。该表只用于估算，不能作为严格加速比。

### 哪些结果最值得注意

1. **读序比换模型影响更大。** 开发集中存在标为单栏、正文却有连续分栏的页面。早期按行横读的 Small 总 CER 约 28.07%。加入基于文字框投影和纵向重叠的分栏检测后降至 4.74%。算法只看几何，不按文件名选择。表单可能被误分栏，可用 `--row-order` 强制按行横读。
2. **总分容易被长页支配。** 追加集上 Small 和 RapidOCR 逐页比较，5 页更好、4 页持平、8 页更差。两张 2,442 字、1,107 字长页的编辑次数分别为 1 对 1,865、36 对 954。遇到类似错序时，总 CER 和逐页中位数会差很多。
3. **人工复核有真实成本。** 开发集 Tiny 标记 371/894 行、Small 标记 131/866 行，追加集分别为 172/566 和 111/547。追加集三张繁体页 Small CER 54.67%，RapidOCR 为 48.35%。一张手写混排页 Small CER 83.76%，RapidOCR 为 52.32%。该页 Small 仅标记 7/64 行。不能把没有标记的内容自动视为正确。
4. **扩散去噪只提供候选。** 局部使用三步 Perona–Malik 各向异性扩散，四邻域，步长 0.20，对比度参数 24。该方法只平滑邻域像素，不生成缺失笔画。在 47 页上，Tiny 重读 109 次，35 次文本不同。若一律采纳更高分候选，会改动 20 行，总编辑数仅减少 1。Small 重读 64 次，11 次文本不同，择高分会改动 7 行，反而多出 3 个错误。实际输出保留原识别和复核状态。详见 `diffusion_diagnostic` 和[实现](../crates/vision-phys/src/diffusion.rs)。

## 性能与故障测试

下面三次压测都用 Tiny 和 `--stream-only --stream-lines`。同一份四页合成 PDF 重复送入，任务 ID 各不相同。每次额外插入 1 个格式错误的请求，验证只有该请求失败、所有有效请求均完成、逐行与逐页结果一致、同一文档页序稳定。总耗时从启动进程算起。每 50 ms 采样一次 RSS，隔离模式累加主进程与工作进程，可能重复计入共享页，也可能漏掉瞬时尖峰。

| 工作模式 | 任务 / 页 | CPU 配额 | 提交内存参数 | 首行 / 首页 | 总耗时 | 页/秒 | 采样峰值 RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 个独立进程，1 线程 | 10 / 40 | 8% | 512 MiB | 0.518 / 0.566 s | 14.436 s | 2.77 | 127.6 MiB |
| 2 个独立进程，共 2 线程 | 40 / 160 | 20% | 1,024 MiB | 1.085 / 1.145 s | 32.999 s | 4.85 | 229.4 MiB |
| 进程内 2 路，共 2 线程 | 40 / 160 | 20% | 1,024 MiB | 0.675 / 0.746 s | 33.924 s | 4.72 | 219.0 MiB |

这几次运行的页内容相同，不能代表 160 张不同的真实扫描件，也没有测长时间内存趋势。进程内和隔离模式的吞吐差距较小，优先根据故障影响范围选择。CPU 百分比按整机计算，换到少核机器需重新标定。测试机内存比配额大，尚未在物理内存只有 1–2 GiB 的设备上验证。

- 在单工作进程模式，收到第一份多页文档的 `start` 后主动终止该子进程。第一份得到 `error`，同一工作槽重建进程后完成下一份全部 4 页，只发布后者的目录。
- 设置 `--page-timeout 1` 时，大图触发超时，下一份单页 PDF 成功。设置 `--max-pages 1` 时，四页文件被拒绝，同批单页文件成功。对已收到部分事件的失败文档，消费端须撤销未确认结果。
- 未提供标注框时，10 份合成 PDF 共 13 页都生成报告。盖章变形页有 8/12 行待复核，完全遮挡处输出 `[REVIEW] [UNREADABLE]`。程序完成不代表内容全部正确。另有 8,300 × 5,834 像素的 PNG 通过逐行缩图处理。

## 运行与集成

先按[中文说明](../README.zh-CN.md)构建程序、准备模型。`setup` 只从固定版本取得资源，校验大小和 SHA-256。原生库来自 [ONNX Runtime 1.31.0](https://pypi.org/project/onnxruntime/1.31.0/) 的平台安装包，只解压并校验指定库文件。`doctor` 会加载两个模型并实际推理。识别时不触发下载。Windows 默认缓存位于 `%LOCALAPPDATA%\forensic-pdf\models`，Linux 位于 `$HOME/.cache/forensic-pdf/models`。模型缓存应只对部署者可写。

```powershell
$ocr = ".\target\release\forensic-pdf.exe"
# Tiny + 纯 Rust 进程内 Pix2Text-MFR-1.5 公式模型（Small 去掉 --tiny 即可）
& $ocr setup --tiny --formula
& $ocr doctor --tiny
& $ocr ocr .\inbox --tiny --isolate --jobs 1 --threads 1 --cpu-percent 8 --commit-limit-mib 512 --stream-lines -o .\run-01

@(
  '{"id":"archive-001","path":"D:/inbox/a.pdf"}'
  '{"id":"archive-002","path":"D:/inbox/b.jpg"}'
) | & $ocr ocr --stdin --tiny --isolate --jobs 2 --threads 2 --cpu-percent 20 --commit-limit-mib 1024 --stream-lines -o .\run-02
```

### 输入、事件、退出状态

`--stdin` 每行一个 UTF-8 JSON 对象，只允许字符串字段 `id` 和 `path`。每条请求连同换行最多 16 KiB。ID 为单个合法文件名，最长 200 个 UTF-8 字节，必须由调用方分配唯一值。路径模式用去掉扩展名的文件名作 ID。目录只扫描第一层，禁止把未经授权的外部路径直接交给程序。输入路径由本机进程打开，未实现租户权限隔离或 HTTP 鉴权。

标准输出为 UTF-8 NDJSON，每个事件单独一行并立刻刷新。标准错误承载日志。上下游应同时写入和读取，输出阻塞会反向限流。保持输入管道打开即可持续提交，关闭输入后进程排空队列并退出。跨文档事件会交错，按 ID 聚合，同一文档页码和行号从 0 开始。

| 事件 | 字段与消费方式 |
| --- | --- |
| `start` | `pages`、`model`、`source_sha256`。校验和解析前失败可能直接返回 `error` |
| `line` | 打开 `--stream-lines` 后提供 `page_index`、`line_index` 和 `line`。用于预览 |
| `page` | `page.lines` 含整页全部行，已经包含之前的逐行事件，避免重复追加。`bbox_norm` 坐标相对渲染图左上角归一化 |
| `done` | `pages`、`review_count`、`elapsed_ms`、`output_dir`。此时才能确认整个文档成功 |
| `error` | `error` 描述失败。格式错误可能没有可解析 ID，此时 `id` 为 `null`。丢弃此文档的临时结果，其余文档继续 |

正常完成退出 0，存在失败或启动失败退出 1，命令行语法错误通常退出 2。打开 `--fail-on-review` 时，无失败但有待复核内容退出 3。进程意外终止可能没有终结事件，调用方需核对仍未完成的 ID。产物先写入同一文件系统内的临时目录，成功后整体重命名。已存在的报告目录会被拒绝，重试应先核查结果和来源摘要。断电或主进程被强制终止可能留下临时目录。

`--stream-only` 省略磁盘报告。默认每份成功文档发布 `document.txt`、`document.md`、`audit.json`、`review.html` 和 `evidence/`。审计文件的 `schema` 为 `forensic-pdf/ocr-1`。低分行带原始方向校正裁切，空白或未读出文字的页附整页图。证据、日志和事件可能包含敏感内容，应限制访问并设置保留期。

### 资源边界

| 控制项 | 默认值及行为 |
| --- | --- |
| `--jobs` / `--threads` | 默认 1 / 2。文档并发 1–4，总推理线程预算 1–16，每个工作单元分得向下取整的线程数且至少 1。队列最多容纳 `jobs` 个待处理请求。I/O 和调度线程另计 |
| `--isolate` | 默认关闭。开启后每个工作单元复用一个独立进程，单次提交一个任务。异常退出、传输失败或超时后丢弃该进程，下一任务重建。不会自动重放已输出的任务 |
| `--page-timeout` | 默认 90 秒。进程内只在渲染、检测与识别调用间检查。隔离模式由主进程额外计时，首页含子进程模型初始化和解析，收到完整页后重置，转发输出所阻塞的时间不计入父进程计时 |
| `--max-mib` / `--max-pages` | 默认 64 MiB / 500 页。先限制源文件大小，再解析和检查页数。文件字节上限无法限制 PDF 内部解压膨胀 |
| `--dpi` | 默认 150，范围 72–300。PDF 渲染内置自适应降 DPI 预算（Tiny 默认 1,000 万像素、Small 1,600 万像素，单边不超过 16,384），超大档案页自动平滑降至安全 DPI（记录于 `audit.json` 的 `effective_dpi`），不再因超像素直接报错 |
| 大 PNG | 超过 1,200 万像素时要求非交错、单帧且不超过 1 亿像素。逐行做面积平均，缩至不超过 600 万像素。细字可能丢失 |
| 检测与识别 | Tiny / Small 的检测长边上限为 1,280 / 1,600；密集小字页自动触发 2 段重叠高分辨率切片检测 + NMS。每页最多 3,000 个候选区域，裁切使用双线性插值 |
| `--force-ocr` / `--no-formula` / `--keep-headers` | 默认原生清晰 PDF 走原生文本 + 2D 矢量公式快路径（缺字 Type-1 数学自动高 DPI 局部视觉 MFR）；`--force-ocr` 强制整页视觉 OCR，`--no-formula` 关闭 Pix2Text-MFR-1.5，`--keep-headers` 在 `document.md` 中保留页眉页脚与页码 |
| `--review-below` | 行均分默认阈值 0.90。最弱字符低于 0.50、检测分低于 0.60、过高的窄行或空文本也触发复核。复核信息写入 `audit.json`/`document.txt`/`review.html`，不污染 `document.md` 正文 |
| `--diffusion-retries` | 每页最多对前 4 个符合条件的存疑裁切做去噪重读，单个裁切不超过 512,000 像素。设为 0 关闭，最多 32 |

[Windows Job Object](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects) 的 `--cpu-percent` 和 `--commit-limit-mib` 都需显式开启。[CPU 硬配额](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-jobobject_cpu_rate_control_information)限制进程组能消费的整机 CPU 时间，处理器频率、睿频和散热取决于硬件及系统电源策略。提交内存上限与常驻内存 RSS 口径不同。隔离模式每个进程按 `floor(参数 / jobs)` MiB 单独限额，包括主进程。两个工作进程给 1,024 MiB 时，单个进程上限为 512 MiB，还应为主进程和系统留出额外空间。Linux 上由外部 [cgroup 或容器配额](https://docs.docker.com/engine/containers/resource_constraints/)限制整体 CPU 和内存，本次只在 Windows 实测。

有限队列和阈值无法保证任意输入永不 OOM。达到系统硬限额可能导致分配失败或进程终止。建议按设备留出余量，先降并发，再降 DPI 或文件上限。外部服务仍需限制并发进程数、输出磁盘、单份文档总时间与重试次数。处理不可信文件应使用低权限账户和独立沙箱。进程隔离只缩小故障范围。

## 复现

以下使用 PowerShell。Python 仅供评测和基线运行。请使用新的结果目录，`prepare` 和 RapidOCR 首次启动需要联网。两组数据必须分目录，`score` 会校验 Rust 审计文件对应的输入摘要和模型。文件名映射与选择逻辑见[评测脚本](../scripts/compare_ocr.py)。

```powershell
$ocr = ".\target\release\forensic-pdf.exe"
& $ocr setup --tiny
& $ocr setup
uv venv --python 3.12 artifacts/eval-env
$py = ".\artifacts\eval-env\Scripts\python.exe"
uv pip install --python $py rapidocr==3.10.0 onnxruntime==1.31.0 rapidfuzz==3.14.7 psutil==7.2.2 pillow==13.0.0

foreach ($split in @("dev", "additional")) {
  $root = "artifacts/reproduce-$split"
  $flags = @()
  if ($split -eq "additional") { $flags = @("--holdout") }
  & $py scripts/compare_ocr.py prepare --root $root @flags
  & $py scripts/compare_ocr.py rapid --root $root
  & $ocr ocr "$root/images" --tiny --threads 2 -o "$root/final-tiny" > "$root/tiny.jsonl"
  & $ocr ocr "$root/images" --threads 2 -o "$root/final-small" > "$root/small.jsonl"
  & $py scripts/compare_ocr.py score --root $root
}

& $ocr synth --output-dir artifacts/fixtures
$pdf = "artifacts/fixtures/case_05_multipage_lucky_book.pdf"
& $py scripts/stress_ocr.py $ocr $pdf --tiny --isolate --jobs 1 --threads 1 --count 10 --cpu-percent 8 --commit-limit-mib 512
& $py scripts/stress_ocr.py $ocr $pdf --tiny --isolate --jobs 2 --threads 2 --count 40 --cpu-percent 20 --commit-limit-mib 1024
& $py scripts/stress_ocr.py $ocr $pdf --tiny --jobs 2 --threads 2 --count 40 --cpu-percent 20 --commit-limit-mib 1024
& $py scripts/check_recovery.py $ocr $pdf
```

### 扩大上线范围前的验证

1. 按来源机构、模板和时间切分真实留出集，整本书或同一合同的相邻页留在同组。冻结运行配置后再跑评测。保留失败、超时、拒绝和空白页分母。
2. 分别统计整页文字 CER、数字和金额字段全对率、漏行率、阅读顺序、表格单元格关联、公式、需复核比例与未标记错误率。以每千页算力成本和人工复核分钟数一起选择 Tiny 或 Small。
3. 在目标低配机器上持续混跑长短文件、超大图、慢消费者、损坏 PDF 与磁盘不足场景，记录首行和整份延迟的 P50/P95/P99、提交内存、RSS、超时恢复率与温度。现有压测只能确认短时行为。
4. 需要扩大到复杂文档时，先补版面分类、竖排方向、可信文本层与可见图像互证。对确实需要的表格和公式区域，再单独评估结构模型的质量与成本。

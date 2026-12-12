# Forensic PDF

[English](README.md) · [技术评估和复现方法](docs/production.zh-CN.md) · [逐页数据](docs/ocr-results.json)

在本地 CPU 上把 PDF、PNG、JPEG 转成逐行文字、页坐标和可复核的证据。主命令 `ocr` 用 Rust 编排，Hayro 渲染整页，PP-OCRv6 检测与识别通过 ONNX Runtime 在进程内运行。无需 Python、GPU 或云端识别服务。

## Windows 快速开始

在仓库根目录打开 PowerShell。已有 Release 程序时，直接从第二行开始。`setup` 需要联网，模型准备好之后 `doctor` 和 `ocr` 都离线运行。

```powershell
cargo build --locked --release -p forensic-pdf-cli
$ocr = ".\target\release\forensic-pdf.exe"
& $ocr setup --tiny
& $ocr doctor --tiny
& $ocr ocr .\input.pdf --tiny --stream-lines -o .\results
```

- **低配批量处理**用 `--tiny`。两个模型合计约 6.2 MB，词表较小。多份输入可传多个路径或一个目录。目录只扫描第一层，支持 PDF、PNG、JPG 和 JPEG。
- **更重视识别质量**时运行一次 `& $ocr setup`，之后去掉 `--tiny`，使用默认 Small 模型。两个模型合计约 31 MB。
- **复核**时打开 `results/input/review.html`，勾选“只看待复核内容”。目录也包含 `document.txt`、`document.md`、`audit.json` 和证据图。相同输出目录下同名文档会报错，重跑请指定新目录。
- 当前适合横排印刷文字、档案初筛和有人复核的流程。手写混排、竖排、表格结构和公式需要额外核验。字符置信度无法衡量所有漏行、次序错误或金额错误。

## 常驻流式处理

```powershell
@(
  '{"id":"invoice-01","path":"D:/inbox/first.pdf"}'
  '{"id":"invoice-02","path":"D:/inbox/second.png"}'
) | & $ocr ocr --stdin --tiny --isolate --jobs 2 --threads 2 --stream-lines --cpu-percent 20 --commit-limit-mib 1024 -o .\results
```

`--threads` 是推理总预算。上例每个任务使用一个推理线程，最多同时处理两份文件，另有两个排队位置。加 `--isolate` 后每个工作进程复用一套模型。如果工作进程卡死超时或异常退出，当前文档报错，下一份文档会重建进程。

Windows 的两个限额参数可选。上例的 CPU 配额由整个进程组共享，提交内存上限按进程分配，每个进程 512 MiB，主进程另外计入整机用量。低配机器可从 `--isolate --jobs 1 --threads 1 --commit-limit-mib 512` 开始，再按机器核心数选择 CPU 配额。达到内存上限时进程可能退出。详细配置和实测见[资源边界](docs/production.zh-CN.md#资源边界)。

程序从标准输入持续接收一行一个 JSON 请求。消费者应同时读取标准输出，按唯一 `id` 区分交错事件。收到 `done` 才确认整份成功。`--stream-only` 禁止落盘。详细事件、退出码、校验和资源边界见[运行手册](docs/production.zh-CN.md)。

## Linux 快速开始

```bash
cargo build --locked --release -p forensic-pdf-cli
target/release/forensic-pdf setup --tiny
target/release/forensic-pdf doctor --tiny
target/release/forensic-pdf ocr ./input.pdf --tiny --threads 1 --stream-lines -o ./results
```

预置下载针对 Windows x64 和 GNU/Linux x64。可用 `FORENSIC_PDF_MODELS_DIR` 改变缓存位置。离线机器可从同平台复制缓存，运行 `doctor` 自检。本次在 Windows x64 验证，Linux 验证步骤已加入 CI。

## 研究功能和测试

旧的 `analyze` 命令保留了 TrOCR、英文 PP-OCRv5、去印章、跨页增强和逆渲染实验。该流程可能缓存整份文档的图像。日常批量任务请使用上面的 `ocr`。

```powershell
& $ocr setup --legacy
& $ocr synth --output-dir .\testbed
& $ocr analyze .\testbed\case_07_adversarial_occlusion.pdf --output-dir .\artifacts\legacy
& $ocr benchmark --testbed-dir .\testbed --output-dir .\artifacts\benchmark --force
cargo test --locked --release --workspace -- --include-ignored
```

最后一条会运行需提前安装 Tiny 和旧模型的集成测试。`cargo test --locked --release --workspace` 可在无模型时执行。合成测试需要系统字体。React 工作台用 `npm install`、`npm run dev` 启动，展示静态示例。

仓库历史记录中的 98.43% 来自使用标注区域的十份合成 PDF，详见[历史消融记录](BENCHMARK.md)。项目尚未跑出官方 OmniDocBench 综合分或 olmOCR-bench 95% 的结果。

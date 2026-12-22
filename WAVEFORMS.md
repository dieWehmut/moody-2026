# 两版完整数据的后续实验

工程位于 E:\moody\2026-moody。数据根目录为 E:\moody\data。保留两个原包。不要把数据、逐人特征、日志或预测写入 Git。

## 下载和断点续传

Windows 上安装 requirements-events.txt 后，从工程根目录运行下列命令。只在没有同一任务运行时启动。下载和解压为两个独立步骤。

~~~powershell
.\.venv\Scripts\python.exe -u download_moody.py --root E:\moody\data --workers 10
~~~

程序依次从官方 Kaggle 数据源下载 Small、Large。每个请求校验文件版本、分段范围和长度，按顺序写入 .zip.part。网络中断会重试，进程退出后重跑同一命令可从本地连续前缀继续。只有总长度、下载内容的 MD5 和 ZIP 目录检查都通过，才会生成 .zip。不要将稀疏文件、未合并的分片或其他下载器的未知文件直接改名。进度记录在同目录的 Moody2026-*.status.json 中，重启后读取已有数据期间速度记录暂不更新。遇到数据集换版或校验错误时，保留部分文件并人工核对。

## 下载完成后

1. 在工程根目录工作。先检查 data 顶层的 ZIP、临时文件，以及 work 下的进度和日志。用 [System.IO.FileInfo]::new($file.FullName).Length 读取最新大小。官方 Small 包约 129818473924 字节，Large 约 774936324918 字节。文件名可能由浏览器自动编号。只有 .zip、中央目录可读、目录结构及 demographics.csv 与本机核验数据相符的文件才能处理。下载未完成时不要打开为正式压缩包。
2. 查询 Win32_Process 中 process_archive.py、waveforms.py 的命令行，检查 work\*.complete.json、work\*.log 和数据目录里的 extract-*.json。如果已有进程运行，等待下一轮。两个包都到齐时优先处理 Small。每次只运行一个。工作盘剩余空间应能容纳未完成的解压和剩余下载量，并留 65 GB 余量。普通解压，保持两份原包。
3. 使用下面 PowerShell 命令。$archive 是刚确认的完整 ZIP 的 FileInfo 对象，$version 是 small 或 large。检查进程已启动并记录 PID。首次启动时不会出现已有日志，重试前先查明原因并保留旧日志。

~~~powershell
$repo = 'E:\moody\2026-moody'
Set-Location -LiteralPath $repo
$stamp = Get-Date -Format yyyyMMdd-HHmmss
$log = Join-Path $repo "work\$version-$stamp"
$job = Start-Process -FilePath "$repo\.venv\Scripts\python.exe" -WindowStyle Hidden -WorkingDirectory $repo -ArgumentList @('-u','process_archive.py',('"' + $archive.FullName + '"')) -RedirectStandardOutput "$log.log" -RedirectStandardError "$log.err.log" -PassThru
$job.Id
~~~

4. 任务按 ZIP 成员做 CRC 校验，每 25 项写进度。断点重跑同一命令，保留完整成员和已算出的逐人缓存。提取目录为 data\unpacked\small 和 data\unpacked\large。若出现校验失败、版本不同、通道覆盖异常或空间不足，排查后再继续，不擅自删改用户数据。
5. 看到 DONE、完成标志及两张汇总表后，检查各中心覆盖、阳性、配对数、年龄条件 AUROC 与 AP。每版应有 3 中心 × 5 模型，按中心等权汇总。核对同一中心各模型测试样本相同，核查未读到有效信号的比例，禁止用异常低覆盖率的子集代表全队列。仅将核验通过的 work\waveforms 下汇总表复制到 events，下游更新中文实验说明。运行单元测试，核查暂存差异后提交并推送 experiment/caisr-events，核对 GitHub 提交号。已有用户修改需保留。两版都完成后停止本次定时检查。

## 预设分析

以自动标注事件模型 F 为对照，比较加入整夜 SpO₂、N2 中央导联 EEG 相对频带功率、两者联合的变化，同时报告睡眠结构 D。按受试者检查完整数据，所有模型用相同的可用人群。仅对信号成功提取者分析，报告筛选的局限。Small 做三中心轮流留出，Large 训练用其他两中心，测试排除 Small 中所有人。不能直接用先前不同队列的成绩相减。

血氧保留 50% 到 100.1% 的读数，要求至少 80% 有效，计算第 5 百分位、中位数、低于 90% 的比例。EEG 选单个可用中央导联，优先 C4-M1 或 C4-A1，其次 C3-M2 或 C3-A2。取最多 90 个均匀分布的 N2 时段，每段 30 秒，剔除峰峰值不在 5 至 500 μV 之间的片段，至少保留 10 段。用 Welch 方法估计 0.5–4、4–8、8–12、12–16、16–30 Hz 的相对功率中位数。以上为开发分析的工程筛选条件。

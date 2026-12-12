# 复跑八个进阶实验

> **30 秒直觉卡**　复刻一道菜要记原料、火候和份量，光看成品照片很难判断。
>
> **核心问题**　两份实验记录中，哪些字段应一致，哪些只可比较范围？
>
> **先修清单**　□ 命令行　□ 文件路径

先下载课程 ZIP 并解压，在包含 `labs/` 和 `tools/` 的 AIinfra 目录打开终端。下面使用 Linux、Python 3.12 和 Bash。手边没有 GPU 也能运行全部项目。运行器[源码](../tools/reproduce.py)只用 Python 标准库，不安装依赖。

## [核心直觉] 1. 立即运行离线组

```bash
python3 tools/reproduce.py
python3 tools/reproduce.py --labs cluster canary
```

第一条按顺序跑三个实验，第二条演示只选两项。默认在系统临时目录下创建独立目录，第一行打印路径。用 `--out` 指定尚不存在的目录，可以保留长期对照。运行器拒绝已有目录和仓库的 `results/` 目录及其子目录。

|命令选项|包含的实验|条件|
|---|---|---|
|`--group offline`，默认|cluster、canary、gateway|Python 3.11+，gateway 需要本机回环套接字|
|`--group torch`|attention、restart、parity、ptq|CPU PyTorch、NumPy，ptq 需要数据 wheel；不传 `--wheel` 时由 ptq 联网获取|
|`--group trace`|routing|两份 Mooncake 轨迹，传 `--trace-dir`|
|`--group all`|以上八项|需要以上全部条件|
|`--labs 名称 ...`|按指定顺序复跑，重名只执行一次|只准备对应项目的条件，与分组选项二选一|

## [数学推导 / 源码机制] 2. 一次准备，完整复跑

在同一个终端逐段执行。下面的下载需联网。若已有 [DDP 实验](ddp.md)的环境，直接令 `PY` 指向其中的 Python，并保留下方的 `WORK` 目录。预留虚拟环境、依赖包、下载和报告空间。

```bash
WORK=$(mktemp -d)
python3 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install --only-binary=:all: 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install --only-binary=:all: 'numpy==2.3.5'
"$PY" -m pip check
```

下载 [PTQ 的公开数字样本包](ptq.md)和[固定提交的 Mooncake 轨迹](trace.md)。保留文件名，数据由实验脚本校验 SHA-256。wheel 仅用来读取数据，无需安装或手动解压。已有文件时，后面命令的两个数据参数可直接指向已有路径。

```bash
curl -fsSL https://files.pythonhosted.org/packages/5c/d0/0c577d9325b05594fdd33aa970bf53fb673f051a45496842caee13cfd7fe/scikit_learn-1.7.2-cp312-cp312-manylinux2014_x86_64.manylinux_2_17_x86_64.whl -o "$WORK/digits.whl"
BASE=https://raw.githubusercontent.com/kvcache-ai/Mooncake/b5e7c879815b694bc5862431e23d895c112516e0/FAST25-release/traces
for name in conversation toolagent; do
  curl -fsSL "$BASE/${name}_trace.jsonl" -o "$WORK/${name}_trace.jsonl" || break
done
```

数据备齐后，下面的实验可在不连接外网的机器上执行。运行器逐项启动独立进程，限制常用数学库的线程数为 1。restart 在内部使用两个 Gloo 工作进程，gateway 在本机发并发请求，二者均需允许本机通信。不要给 Python 添加 `-O`。

```bash
"$PY" tools/reproduce.py --group all --trace-dir "$WORK" --wheel "$WORK/digits.whl" --out "$WORK/run-01"
"$PY" -m json.tool "$WORK/run-01/manifest.json"
```

## [工程反例 / 排障深水区] 3. 怎样判断复跑成功

每完成一项，运行器更新 `manifest.json`。检查 `selected` 和 `passed` 是否一致，`failed` 是否为空，最后是否写入 `finished_utc`。清单保存解释器和库版本、命令参数、线程设置、时间、退出码以及脚本、本地输入和输出的 SHA-256。每项有同名的 `.log` 和成功生成的 `.json`。SHA-256 能核对文件内容，计时或随机调度不同会改变结果文件，比较时请回到各讲义的指标。

某项缺数据、退出非零或未生成非空 JSON 对象或数组时，运行器记录失败并继续其它项目，最终退出码为 1。先看对应日志，补齐条件后单独复跑。例如只补做路由实验：

```bash
"$PY" tools/reproduce.py --labs routing --trace-dir "$WORK" --out "$WORK/retry-routing"
```

清单中的通过表示执行和脚本自检成功。若实验建议回滚或显示性能变差，这仍可能是正确复现。分享报告前留意清单包含本机路径。

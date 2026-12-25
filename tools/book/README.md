# 从讲义重建课程包

学习者可以直接阅读根目录的 `course.html` 或 PDF。以下步骤供修改讲义、图表和实验记录的维护者使用。在根目录执行，选用独立 Python 3.12 环境，系统需有 npm、Chromium 和能显示简体中文的字体，排版使用 Noto Sans CJK SC。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install markdown-it-py==4.0.0 beautifulsoup4==4.14.3 pygments==2.21.0 playwright==1.62.0 pypdf==6.21.4
npm install --prefix tools/book --no-save --no-package-lock --ignore-scripts --no-fund --no-audit mermaid@11.12.1 katex@0.16.47
# 仅在 PATH 中没有 chromium 时执行下一行
command -v chromium || python -m playwright install chromium
```

```bash
set -e
python -B -m unittest discover -s tests
python -B starters/grade.py --reference
python -B challenge/grade.py --reference
python -B tools/papers.py
python tools/plates.py
python tools/paper_figs.py
python tools/paper_figs_b.py
python tools/paper_figs_c.py
python -B tools/learn.py
python -B tools/atlas.py
python tools/book/build.py
python tools/book/pdf.py
python tools/book/check.py
python tools/book/pack.py
```

- `plates.py` 与三个 `paper_figs` 脚本读取 `results/` 的记录与教学算例，生成 22 张 SVG。
- `learn.py` 调用基础实验生成 9 张入门 SVG。另有 3 张入门场景插画和 2 张原有概念插画，均为独立 PNG 源文件。图解正文在 `docs/pictures.md`，题目、答案和逐项解释在 `pictures.json`，按图号排序。
- `atlas.py` 重建 10 张主课技术图。`assets/kineto-cpu.svg` 保留采集时的真实 CPU 时间，重采步骤见[集群运维](../../docs/reliability.md)。
- `docs/studio.md` 的四道跨章题采用三级标题加一段解析。主课 h2 与 h3 自动生成节内目录。预备课、第 3 周和第 8 周的交互演示分别对照 `deep00.py`、`deep03.py` 和 `deep08.py`，在 `widgets.js` 中实现。
- 六项系统推演各用同名的 `docs/*.md`、`labs/*.py` 和 `tests/test_*.py`。在 bash 代码块中各保留一条默认命令和至少一条带参数的命令，`tests/test_extensions.py` 会用禁用 site 的子进程执行。上下文并行的交互图逐格枚举查询和键，`check.py` 用 Python 的区间计数交叉检查全部 12 种组合。另在 CPU PyTorch 环境中按[上下文并行第 4 节](../../docs/context.md)运行二进程和三进程的 Gloo 自检。
- `build.py` 根据目录清单整合讲义、源代码和数据。可用环境变量 `MERMAID_JS` 指向已有的 `mermaid.min.js`。可用 `KATEX_DIST` 指向 KaTeX 的 `dist` 目录。独占一行的 `$$` 包围公式，构建时会校验语法、嵌入排版和字体。每篇讲义以直觉卡开头，二至四级标题按 `[核心直觉]`、`[数学推导 / 源码机制]` 或 `[工程反例 / 排障深水区]` 标注。网页按标题过滤正文，PDF 保留全部层次。新增章节时请同步目录与 `check.py` 的校验。
- `pdf.py` 生成带书签的 A4 讲义和每题一页的 `AIinfra-pictures.pdf`。源码、原始记录和交互控件保留在 HTML 中。字体和浏览器版本可能影响分页。
- `check.py` 在回环地址启动临时服务，检查链接、进度、图表、手机布局和交互结果，输出截图目录。
- `pack.py` 按源码中的文件清单打包，校验每份文件再替换根目录的 ZIP。发布前检查清单，避免将自己的实验记录放在 `results/` 下。外部数据、依赖和虚拟环境均不随包分发。

实验依赖与输入校验见[复跑指南](../../docs/reproduce.md)。更新参考记录时，请同时重算讲义数值、考核用例与图注。

# 从讲义重建课程包

学习者可以直接阅读根目录的 `course.html` 或 PDF。以下步骤供修改讲义、图表和实验记录的维护者使用。在根目录执行，选用独立 Python 3.12 环境，系统需有 npm、Chromium 和能显示简体中文的字体，排版使用 Noto Sans CJK SC。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install markdown-it-py==4.0.0 beautifulsoup4==4.14.3 pygments==2.21.0 playwright==1.62.0 pypdf==6.21.4
npm install --prefix tools/book --no-save --no-package-lock --ignore-scripts --no-fund --no-audit mermaid@11.12.1
# 仅在 PATH 中没有 chromium 时执行下一行
command -v chromium || python -m playwright install chromium
```

```bash
set -e
python -B -m unittest discover -s tests
python -B challenge/grade.py --reference
python -B tools/papers.py
python tools/plates.py
python tools/paper_figs.py
python tools/paper_figs_b.py
python tools/paper_figs_c.py
python -B tools/learn.py
python tools/book/build.py
python tools/book/pdf.py
python tools/book/check.py
python tools/book/pack.py
```

- `plates.py` 与三个 `paper_figs` 脚本读取 `results/` 的记录与教学算例，生成 22 张 SVG。
- `learn.py` 调用基础实验生成 9 张入门 SVG。另有 3 张入门场景插画和 2 张原有概念插画，均为独立 PNG 源文件。图解正文在 `docs/pictures.md`，题目、答案和逐项解释在 `pictures.json`，按图号排序。
- `docs/studio.md` 的四道跨章题采用三级标题加一段解析。主课 h2 与 h3 自动生成节内目录。预备课、第 3 周和第 8 周的交互演示分别对照 `deep00.py`、`deep03.py` 和 `deep08.py`，在 `widgets.js` 中实现。
- `build.py` 根据目录清单整合讲义、源代码和数据。可用环境变量 `MERMAID_JS` 指向已有的 `mermaid.min.js`。新增章节时请同步检查目录和 `check.py` 中的章节计数。
- `pdf.py` 生成带书签的 A4 讲义和每题一页的 `AIinfra-pictures.pdf`。源码、原始记录和交互控件保留在 HTML 中。字体和浏览器版本可能影响分页。
- `check.py` 在回环地址启动临时服务，检查链接、进度、图表、手机布局和交互结果，输出截图目录。
- `pack.py` 按源码中的文件清单打包，校验每份文件再替换根目录的 ZIP。发布前检查清单，避免将自己的实验记录放在 `results/` 下。外部数据、依赖和虚拟环境均不随包分发。

实验依赖与输入校验见[复跑指南](../../docs/reproduce.md)。更新参考记录时，请同时重算讲义数值、考核用例与图注。

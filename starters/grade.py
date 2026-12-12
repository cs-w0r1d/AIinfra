"""离线评测填空题。默认评所有练习，指定题名只评该题，--reference 改评参考解。"""
import argparse
from importlib import import_module
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from starters.checks import Cases

# 仅接受本地公开用例列出的题名，命令行不接受 Python 表达式或文件路径。
TASKS = tuple(name.removeprefix("test_") for name in vars(Cases) if name.startswith("test_"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", choices=TASKS, help="练习名，省略则评全部")
    parser.add_argument("--reference", action="store_true", help="仅检查参考答案")
    args = parser.parse_args(argv)
    selected = [args.task] if args.task else TASKS
    passed = 0
    for task in selected:
        module = "reference" if args.reference else f"{task}_starter"
        method = f"test_{task}"
        case = Cases(method)
        try:
            case.api = import_module(f"starters.{module}")
            getattr(case, method)()
        except NotImplementedError as exc:
            print(f"[待填写] starters/{module}.py · TODO {exc}")
        except AssertionError as exc:
            print(f"[未通过] {task} · {exc or '请核对状态守恒断言'}")
        except Exception as exc:
            print(f"[运行出错] {task} · {type(exc).__name__} {exc}")
        else:
            passed += 1
            print(f"[通过] {task}")
    target = "参考答案" if args.reference else "我的练习"
    print(f"{target} · {passed}/{len(selected)} 题通过")
    return 0 if passed == len(selected) else 1


if __name__ == "__main__":
    sys.exit(main())

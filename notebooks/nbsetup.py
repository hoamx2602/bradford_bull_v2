# nbcode: nbsetup.py
# Chuẩn bị môi trường (sync_code.py chép nguyên văn notebooks/nbsetup.py vào ô này).
# Không import gì từ backend/app: code pipeline nằm ngay trong notebook, ở các ô bắt đầu bằng `%%module app.x.y`. Mỗi ô đó là NGUYÊN VĂN file backend/app/x/y.py
# (notebooks/sync_code.py giữ cho hai bên khớp nhau), nên notebook chạy đúng như production.
# Muốn thử sửa: sửa trong ô %%module, chạy lại ô đó và các ô sau.
import os, sys, types, logging, warnings
from pathlib import Path
from IPython import get_ipython
from IPython.core.magic import register_cell_magic

if Path.cwd().name == "notebooks":
    os.chdir("../backend")      # backend/.env (cấu hình production) và đường dẫn tương đối như production
BACKEND = Path.cwd()
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
logging.basicConfig(level=logging.WARNING)
for _name in ("rf-detr", "transformers", "ultralytics"):
    logging.getLogger(_name).setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
for _name in [m for m in sys.modules if m == "app" or m.startswith("app.")]:
    del sys.modules[_name]      # chạy lại ô này = bắt đầu lại từ đầu


@register_cell_magic
def module(line, cell):
    """`%%module app.x.y`: chạy ô như module app.x.y.

    Nhờ vậy các dòng `from app.x.y import ...` bên trong code production dùng đúng code
    trong notebook, và tên ngắn (vd. `exposure`) dùng được ở các ô sau."""
    name = line.strip()
    parts = name.split(".")
    for i in range(1, len(parts)):           # package rỗng: app, app.pipeline, ...
        pkg = ".".join(parts[:i])
        if pkg not in sys.modules:
            p = types.ModuleType(pkg)
            p.__path__ = []                  # không cho Python tìm module này trên đĩa
            sys.modules[pkg] = p
            if i > 1:
                setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], p)
    mod = types.ModuleType(name)
    mod.__file__ = str(BACKEND / (name.replace(".", "/") + ".py"))
    sys.modules[name] = mod
    setattr(sys.modules[".".join(parts[:-1])], parts[-1], mod)
    exec(compile(cell, mod.__file__, "exec"), mod.__dict__)
    get_ipython().user_ns[parts[-1]] = mod


def load_pipeline_code(nb=Path("../notebooks/00_pipeline_walkthrough.ipynb")):
    """Notebook 01-03 gọi hàm này: chạy mọi ô %%module của notebook 00 (đã lưu), tức chỉ định
    nghĩa code pipeline, không chạy video."""
    import json
    for c in json.loads(nb.read_text())["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.startswith("%%module"):
            head, _, body = src.partition("\n")
            module(head.split(None, 1)[1], body)

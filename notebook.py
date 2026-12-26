"""Rebuild the standalone Colab notebook after editing scripts."""
import json
from pathlib import Path

cells = []


def add(source, kind="code"):
    cell = dict(cell_type=kind, metadata={}, source=source.splitlines(True))
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


add("""# Search Indian High Court judgments
Run all on a CPU runtime. The default downloads about 115 MB of Sikkim archives.
The newest year's withheld passages test source retrieval. Scores do not measure legal accuracy.
Keep the model private because terms can include personal names. Download it before disconnecting.
""", "markdown")
for name in ["requirements.txt", "NOTICE.md", "prepare.py", "search.py"]:
    add(f"%%writefile {name}\n" + Path(name).read_text())
add("""import subprocess, shutil, sys
def run(*args):
    subprocess.run(args, check=True)
if not shutil.which("pdftotext"):
    run("apt-get", "update", "-qq")
    run("apt-get", "install", "-y", "-qq", "poppler-utils")
run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt")""")
add("""years = ["2022", "2023", "2024", "2025"]
run(sys.executable, "prepare.py", "--years", *years, "--court", "11_24", "--bench", "sikkimhc_pg")
run(sys.executable, "search.py")""")
add("""query = "anticipatory bail criminal procedure"
run(sys.executable, "search.py", "--query", query)
run(sys.executable, "search.py", "--query", query, "--method", "word_cosine")""")
add("""from google.colab import files
files.download("model.zip")""")
Path("Train.ipynb").write_text(json.dumps(dict(cells=cells, nbformat=4, nbformat_minor=4,
    metadata={"kernelspec": {"display_name": "Python 3", "name": "python3"}}), indent=1))

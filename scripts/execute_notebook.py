"""Execute the deliverable itself, preserving real cell outputs and errors."""
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
os.environ['IPYTHONDIR'] = str(ROOT / 'tmp' / 'ipython')
os.environ['JUPYTER_CONFIG_DIR'] = str(ROOT / 'tmp' / 'jupyter')
os.environ['JUPYTER_DATA_DIR'] = str(ROOT / 'tmp' / 'jupyter-data')
os.environ['JUPYTER_RUNTIME_DIR'] = str(ROOT / 'tmp' / 'jupyter-runtime')
os.environ['MPLCONFIGDIR'] = str(ROOT / 'tmp' / 'matplotlib')
path = ROOT / 'output' / 'AD_HW1.ipynb'
nb = nbformat.read(path, as_version=4)

def started(cell, cell_index, **kwargs):
    print(f'Executing cell {cell_index}: {cell.cell_type}', flush=True)

client = NotebookClient(nb, timeout=3600, kernel_name='python3',
                        resources={'metadata':{'path':str(ROOT)}},
                        on_cell_start=started)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
print('Notebook execution complete.', flush=True)

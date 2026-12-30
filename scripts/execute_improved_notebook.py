"""Execute only new CNN cells, retaining the genuinely executed MLP history."""
import os
import sys
import copy
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
for variable,folder in [('IPYTHONDIR','ipython'),('JUPYTER_CONFIG_DIR','jupyter'),
    ('JUPYTER_DATA_DIR','jupyter-data'),('JUPYTER_RUNTIME_DIR','jupyter-runtime'),('MPLCONFIGDIR','matplotlib')]:
    os.environ[variable]=str(ROOT/'tmp'/folder)
path=ROOT/'output'/'AD_HW1_Improved.ipynb'
full=nbformat.read(path,as_version=4)
start=full.metadata['cnn_start_cell']
stage=nbformat.v4.new_notebook(cells=copy.deepcopy(full.cells[start:]),metadata=copy.deepcopy(full.metadata))
def started(cell,cell_index,**kwargs):
    print(f'Executing new cell {cell_index}: {cell.cell_type}',flush=True)
client=NotebookClient(stage,timeout=5400,kernel_name='python3',
    resources={'metadata':{'path':str(ROOT)}},on_cell_start=started)
try:
    client.execute()
finally:
    full.cells[start:]=stage.cells
    nbformat.write(full,path)
print('CNN notebook execution completed.',flush=True)

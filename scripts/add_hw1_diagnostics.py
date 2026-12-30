"""Append and execute only supplementary diagnostics, preserving trained outputs."""
import copy
import json
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from hw1_diagnostic_cells import make_diagnostic_cells, set_student_identity


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'output' / 'AD_HW1_Improved.ipynb'


def main():
    raw = json.loads(PATH.read_text(encoding='utf-8'))
    start = raw['metadata'].get('diagnostics_start_cell', len(raw['cells']))
    if start != 26:
        raise ValueError(f'Expected 26 existing study cells, found {start}.')
    preserved = copy.deepcopy(raw['cells'][:start])
    set_student_identity(raw)
    expected_preserved = copy.deepcopy(raw['cells'][:start])
    assert expected_preserved[1:] == preserved[1:]
    raw['cells'] = expected_preserved + make_diagnostic_cells()
    raw['metadata']['diagnostics_start_cell'] = start
    full = nbformat.reads(json.dumps(raw, ensure_ascii=False), as_version=4)
    nbformat.validate(full)

    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    for variable, folder in [('IPYTHONDIR', 'ipython'), ('JUPYTER_CONFIG_DIR', 'jupyter'),
                             ('JUPYTER_DATA_DIR', 'jupyter-data'), ('JUPYTER_RUNTIME_DIR', 'jupyter-runtime'),
                             ('MPLCONFIGDIR', 'matplotlib')]:
        os.environ[variable] = str(ROOT / 'tmp' / folder)
    stage = nbformat.v4.new_notebook(cells=copy.deepcopy(full.cells[start:]),
                                     metadata=copy.deepcopy(full.metadata))

    def started(cell, cell_index, **kwargs):
        print(f'Executing diagnostic cell {start + cell_index}: {cell.cell_type}', flush=True)

    client = NotebookClient(stage, timeout=600, kernel_name='python3',
        resources={'metadata': {'path': str(ROOT)}}, on_cell_start=started)
    try:
        client.execute()
    finally:
        full.cells[start:] = stage.cells
        nbformat.write(full, PATH)
        saved = json.loads(PATH.read_text(encoding='utf-8'))
        assert saved['cells'][:start] == expected_preserved, 'Existing study cells changed.'
    for index, cell in enumerate(full.cells[start:], start=start):
        if cell.cell_type == 'code':
            assert cell.execution_count is not None and cell.outputs, f'Unexecuted cell {index}'
            assert not any(output.output_type == 'error' for output in cell.outputs), f'Error in cell {index}'
    print('Supplement executed; all 26 existing study cells preserved except the authorized identity line.', flush=True)


if __name__ == '__main__':
    main()

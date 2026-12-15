import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location('compose_removals', pathlib.Path(__file__).resolve().parents[1]/'tools'/'compose_removals.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_relabel_changes_only_listed_positions():
    base = {'test/IR/image/a.jpg': [{'label': 'hotspot', 'points': [[0, 0], [1, 0], [1, 1], [0, 1]], 'reason': 'x'},
                                    {'label': 'hotspot', 'points': [[2, 2], [3, 2], [3, 3], [2, 3]], 'reason': 'y'}],
            'test/EO/image/a.jpg': [{'label': 'crack', 'points': [[0, 0], [1, 0], [1, 1], [0, 1]], 'reason': 'z'}]}
    new = mod.relabel(base, [('test/IR/image/a.jpg', 1)])
    assert new['test/IR/image/a.jpg'][0] == base['test/IR/image/a.jpg'][0]
    assert new['test/IR/image/a.jpg'][1] == {'label': 'solar_panel', 'points': [[2, 2], [3, 2], [3, 3], [2, 3]]}
    assert new['test/EO/image/a.jpg'] == base['test/EO/image/a.jpg']
    assert base['test/IR/image/a.jpg'][1]['label'] == 'hotspot'

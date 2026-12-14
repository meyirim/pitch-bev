"""Guard the archived experiment contract without datasets or a full training run."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'experiments/kaggle'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def literal_assignment(notebook, name):
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            for node in ast.parse(''.join(cell['source'])).body:
                if isinstance(node, ast.Assign) and any(
                        isinstance(t, ast.Name) and t.id == name for t in node.targets):
                    return ast.literal_eval(node.value)
    raise AssertionError(f'No assignment to {name}')


def test_notebooks_preserve_pinned_overlays_and_require_training_opt_in():
    provenance = json.loads((ARCHIVE / 'provenance.json').read_text())
    for label in ('E1', 'E2'):
        notebook = json.loads((ROOT / f'notebooks/kaggle/{label}.ipynb').read_text())
        assert literal_assignment(notebook, 'RUN_TRAINING') is False
        assert literal_assignment(notebook, 'RESUME_FROM') is None
        assert 'dataSources' not in notebook['metadata'].get('kaggle', {})
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                assert cell['outputs'] == [] and cell['execution_count'] is None
                ast.parse(''.join(cell['source']))
        for name, body in literal_assignment(notebook, 'RASTER_FIX_FILES').items():
            assert (ARCHIVE / 'runtime/e1' / name).read_text() == body
        if label == 'E2':
            for name, body in literal_assignment(notebook, 'E2_PATCHES').items():
                assert (ARCHIVE / 'runtime/e2' / name).read_text() == body
    for label, files in provenance['runtime_overlay_sha256'].items():
        for name, expected in files.items():
            assert hashlib.sha256((ARCHIVE / 'runtime' / label.lower() / name).read_bytes()).hexdigest() == expected


def test_e2_reflection_remaps_all_classes_and_preserves_background_ignore():
    torch = pytest.importorskip('torch')
    augmentation = load_module('e2_augmentation_archive',
        ARCHIVE / 'runtime/e2/src/pitchbev/segmentation/e2_augmentation.py')
    expected = [0,4,5,6,1,2,3,7,9,8,13,15,14,10,12,11,16,17,19,18,20,24,25,26,21,22,23]
    assert augmentation.flip_lut()[:27].tolist() == expected
    x = torch.arange(84).reshape(3, 1, 28).float()
    y = torch.tensor([list(range(27)) + [255]])
    original_x, original_y = x.clone(), y.clone()
    fx, fy = augmentation.reflect(x, y)
    assert torch.equal(fx, x.flip(-1))
    assert fy.tolist() == [[255] + list(reversed(expected))]
    xx, yy = augmentation.reflect(fx, fy)
    assert torch.equal(xx, x) and torch.equal(yy, y)
    assert torch.equal(x, original_x) and torch.equal(y, original_y)
    assert fx.is_contiguous() and fy.is_contiguous()


def test_e2_random_flip_replays_after_optimizer_and_rng_restore():
    torch = pytest.importorskip('torch')
    augmentation = load_module('e2_rng_archive',
        ARCHIVE / 'runtime/e2/src/pitchbev/segmentation/e2_augmentation.py')
    class Samples:
        def __len__(self):
            return 4
        def __getitem__(self, index):
            return torch.arange(12).reshape(3,2,2).float() / 12, torch.tensor([[1,4],[11,15]]), index
    base = Samples()
    assert torch.equal(augmentation.HorizontalFlipDataset(base, 0)[0][1], base[0][1])
    assert torch.equal(augmentation.HorizontalFlipDataset(base, 1)[0][1], augmentation.reflect(*base[0][:2])[1])
    wrapped = augmentation.HorizontalFlipDataset(base, .5)
    import copy
    torch.manual_seed(42)
    model = torch.nn.Conv2d(3, 27, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=0)
    def update(index):
        x,y,_ = wrapped[index]
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x[None]), y[None])
        loss.backward()
        optimizer.step()
        return x, y
    update(0)
    saved_model = copy.deepcopy(model.state_dict())
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    rng = torch.get_rng_state()
    expected_batch = update(1)
    expected_model = copy.deepcopy(model.state_dict())
    model.load_state_dict(saved_model)
    optimizer.load_state_dict(saved_optimizer)
    torch.set_rng_state(rng)
    actual_batch = update(1)
    assert all(torch.equal(a,b) for a,b in zip(expected_batch, actual_batch))
    assert all(torch.equal(model.state_dict()[k], v) for k,v in expected_model.items())


@pytest.fixture
def staging_fixture(tmp_path, monkeypatch):
    module = load_module('stage_archive', ARCHIVE / 'stage_runtime.py')
    here = tmp_path / 'archive'
    here.mkdir()
    package = tmp_path / 'package'
    (package / 'code').mkdir(parents=True)
    (package / 'manifests').mkdir()
    (package / 'configs').mkdir()
    (package / 'manifests/e1.json').write_text('{}')
    (package / 'code/probe.py').write_text('VALUE = 1\n')
    config = {'augmentation': None, 'output_dir': '/old/results', 'seed': 42, 'epochs': 15}
    (package / 'configs/e1_cuda.yaml').write_text(yaml.safe_dump(config))
    metadata = {'schema': 'fixture', 'manifest_sha256': module.digest(package / 'manifests/e1.json'), 'initialization_sha256': 'fixture-weights'}
    (package / 'PACKAGE.json').write_text(json.dumps(metadata))
    (package / 'CHECKSUMS.sha256').write_text(module.digest(package / 'code/probe.py') + '  code/probe.py\n')
    provenance = {'package_schema':'fixture','package_manifest_sha256':metadata['manifest_sha256'], 'initialization_sha256':'fixture-weights', 'runtime_overlay_sha256':{}}
    for label, body in [('E1','VALUE = 2\n'),('E2','VALUE = 3\n')]:
        p = here / 'runtime' / label.lower() / 'probe.py'
        p.parent.mkdir(parents=True)
        p.write_text(body)
        provenance['runtime_overlay_sha256'][label] = {'probe.py':module.digest(p)}
    (here / 'provenance.json').write_text(json.dumps(provenance))
    monkeypatch.setattr(module, 'HERE', here)
    return module, package, tmp_path


def test_staging_applies_e1_then_e2_without_writing_inputs_or_starting_training(staging_fixture):
    module, package, tmp = staging_fixture
    destination, results = tmp/'runtime', tmp/'results'
    config = module.stage(package,'E2',destination,results)
    assert (destination/'probe.py').read_text() == 'VALUE = 3\n'
    assert (package/'code/probe.py').read_text() == 'VALUE = 1\n'
    actual = yaml.safe_load(config.read_text())
    assert actual == {'augmentation':{'horizontal_flip_probability':.5},'output_dir':str(results),'seed':42,'epochs':15}
    assert not results.exists()
    with pytest.raises(ValueError, match='fresh'):
        module.stage(package,'E2',destination,results)


def test_staging_rejects_changed_code_before_creating_runtime(staging_fixture):
    module, package, tmp = staging_fixture
    (package/'code/probe.py').write_text('VALUE = 999\n')
    with pytest.raises(ValueError, match='code changed'):
        module.stage(package,'E1',tmp/'runtime',tmp/'results')
    assert not (tmp/'runtime').exists()

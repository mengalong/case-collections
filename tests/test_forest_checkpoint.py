import numpy as np
from sklearn.ensemble import RandomForestClassifier

from case_core import forest_checkpoint
from case_core.oem_data import tile_files


def test_forest_checkpoint_reuses_fit_and_preserves_old_snapshot(tmp_path, monkeypatch):
    images = tmp_path / "training"
    models = tmp_path / "models"
    tile = "paris_a"
    image, labels = tile_files(images, tile)
    for path in (image, labels):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"version 1")
    training = np.array([[0], [1], [2], [3]])
    trained = []

    def fake_train(root, tile_ids):
        trained.append((root, tile_ids))
        return RandomForestClassifier(n_estimators=2, random_state=42).fit(training, [0, 0, 1, 1])

    monkeypatch.setattr(forest_checkpoint, "train_oem", fake_train)
    first = forest_checkpoint.load_or_train_forest(images, (tile,), model_dir=models)
    second = forest_checkpoint.load_or_train_forest(images, (tile,), model_dir=models)
    assert not first.reused
    assert second.reused
    assert second.path == first.path
    assert len(trained) == 1
    np.testing.assert_array_equal(second.model.predict(training), first.model.predict(training))

    labels.write_bytes(b"version 2")
    updated = forest_checkpoint.load_or_train_forest(images, (tile,), model_dir=models)
    assert not updated.reused
    assert updated.path != first.path
    assert first.path.is_file()
    assert len(trained) == 2

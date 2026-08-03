from src.models.baseline_cnn import build
def test_baseline_output_units():
    m = build(num_classes=5)
    assert m.output_shape[-1] == 5

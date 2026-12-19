from pytc_bench.card import get_card
from pytc_bench.metrics.regions import gc_snemi_crop


def test_gc_region():
    card = get_card("snemi")
    crop = gc_snemi_crop((100, 1024, 1024))
    assert crop == (slice(25, 75), slice(97, 928), slice(97, 928))
    assert card.eval.default_region == "gc"
    assert crop == card.eval.regions["gc"].slices()
    assert card.eval.regions["full"].slices() == (slice(None),) * 3

import pytest
from langgraph.cache.memory import InMemoryCache

from langgraph._internal._cache import default_cache_key
from langgraph.func import entrypoint, task
from langgraph.types import CachePolicy


class FakeArray:
    __hash__ = None

    def __init__(self, data: bytes, shape: tuple[int, ...], dtype: str) -> None:
        self.data = data
        self.shape = shape
        self.dtype = dtype

    def __eq__(self, other: object) -> bool:
        return self is other

    def tobytes(self) -> bytes:
        return self.data


class FakeImage:
    __hash__ = None

    def __init__(
        self,
        data: bytes,
        mode: str,
        size: tuple[int, int],
        palette: list[int] | None = None,
    ) -> None:
        self.data = data
        self.mode = mode
        self.size = size
        self.palette = palette

    def __eq__(self, other: object) -> bool:
        return self is other

    def tobytes(self) -> bytes:
        return self.data

    def getpalette(self) -> list[int] | None:
        return self.palette


def test_default_cache_key_distinguishes_array_dtype() -> None:
    uint8 = FakeArray(b"\xc8", (1,), "uint8")
    int8 = FakeArray(b"\xc8", (1,), "int8")

    assert default_cache_key(array=uint8) != default_cache_key(array=int8)


def test_default_cache_key_distinguishes_array_shape() -> None:
    row = FakeArray(b"\x01\x02", (2,), "uint8")
    matrix = FakeArray(b"\x01\x02", (1, 2), "uint8")

    assert default_cache_key(array=row) != default_cache_key(array=matrix)


def test_default_cache_key_is_stable_for_identical_arrays() -> None:
    first = FakeArray(b"\x01\x02", (2,), "uint8")
    second = FakeArray(b"\x01\x02", (2,), "uint8")

    assert default_cache_key(array=first) == default_cache_key(array=second)


def test_default_cache_key_distinguishes_numpy_dtype_in_task_cache() -> None:
    numpy = pytest.importorskip("numpy")
    runs = []

    @task(cache_policy=CachePolicy())
    def total(array: object) -> int:
        runs.append(1)
        return int(array.sum())  # type: ignore[attr-defined]

    @entrypoint(cache=InMemoryCache())
    def workflow(array: object) -> int:
        return total(array=array).result()

    raw = b"\xc8"
    uint8 = numpy.frombuffer(raw, dtype=numpy.uint8)
    int8 = numpy.frombuffer(raw, dtype=numpy.int8)
    identical_uint8 = numpy.frombuffer(raw, dtype=numpy.uint8)

    assert default_cache_key(array=uint8) != default_cache_key(array=int8)
    assert default_cache_key(array=uint8) == default_cache_key(array=identical_uint8)
    assert workflow.invoke(uint8) == 200
    assert workflow.invoke(int8) == -56
    assert workflow.invoke(identical_uint8) == 200
    assert runs == [1, 1]


def test_default_cache_key_distinguishes_image_mode_and_size() -> None:
    grayscale = FakeImage(b"\x00\x01", "L", (2, 1))
    palette = FakeImage(b"\x00\x01", "P", (2, 1))
    resized = FakeImage(b"\x00\x01", "L", (1, 2))

    assert default_cache_key(image=grayscale) != default_cache_key(image=palette)
    assert default_cache_key(image=grayscale) != default_cache_key(image=resized)


def test_default_cache_key_distinguishes_image_palette() -> None:
    red = FakeImage(b"\x00", "P", (1, 1), [255, 0, 0])
    blue = FakeImage(b"\x00", "P", (1, 1), [0, 0, 255])

    assert default_cache_key(image=red) != default_cache_key(image=blue)


def test_default_cache_key_is_stable_for_identical_images() -> None:
    first = FakeImage(b"\x00", "P", (1, 1), [255, 0, 0])
    second = FakeImage(b"\x00", "P", (1, 1), [255, 0, 0])

    assert default_cache_key(image=first) == default_cache_key(image=second)


def test_default_cache_key_distinguishes_pil_palettes() -> None:
    image_module = pytest.importorskip("PIL.Image")
    red = image_module.new("P", (1, 1))
    blue = image_module.new("P", (1, 1))
    identical_red = image_module.new("P", (1, 1))
    red_palette = [255, 0, 0] + [0] * 765
    blue_palette = [0, 0, 255] + [0] * 765

    red.putdata([0])
    blue.putdata([0])
    identical_red.putdata([0])
    red.putpalette(red_palette)
    blue.putpalette(blue_palette)
    identical_red.putpalette(red_palette)

    assert red.tobytes() == blue.tobytes()
    assert default_cache_key(image=red) != default_cache_key(image=blue)
    assert default_cache_key(image=red) == default_cache_key(image=identical_red)


def test_default_cache_key_sorts_positional_dict_keys() -> None:
    first = {"a": 1, "b": 2}
    second = {"b": 2, "a": 1}

    assert default_cache_key(first) == default_cache_key(second)

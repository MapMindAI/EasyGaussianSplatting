import pytest

from common.proto import record_pb2
from common.record.recorder import RecordReader, RecordWriter, data_path, index_path


def test_round_trip_by_name_and_in_order(tmp_path):
    images = {
        "front/000002.jpg": record_pb2.Image(
            jpeg=b"\xff\xd8two", gps=record_pb2.GpsFix(latitude=1.5, longitude=-2.5, altitude=3),
            focal_length_pixels=960,
        ),
        "front/000000.jpg": record_pb2.Image(jpeg=b"\xff\xd8zero"),
    }
    with RecordWriter(tmp_path / "images" / "front") as writer:
        for name, image in images.items():
            writer.write(name, image)

    with RecordReader(tmp_path / "images" / "front", record_pb2.Image) as reader:
        assert reader.names() == list(images)
        assert "front/000000.jpg" in reader and "front/000001.jpg" not in reader
        assert {name: reader.read(name) for name in reader.names()} == images
        missing = reader.read("front/000000.jpg")
        assert not missing.HasField("gps") and not missing.HasField("focal_length_pixels")


def test_record_of_empty_messages(tmp_path):
    with RecordWriter(tmp_path / "masks") as writer:
        writer.write("a", record_pb2.Segmentation())
    with RecordReader(tmp_path / "masks", record_pb2.Segmentation) as reader:
        assert reader.read("a") == record_pb2.Segmentation()


def test_duplicate_name_is_refused(tmp_path):
    with RecordWriter(tmp_path / "images") as writer:
        writer.write("a", record_pb2.Image())
        with pytest.raises(ValueError):
            writer.write("a", record_pb2.Image())


def test_interrupted_write_leaves_no_index(tmp_path):
    path = tmp_path / "images"
    with RecordWriter(path) as writer:
        writer.write("old", record_pb2.Image())
    with pytest.raises(RuntimeError):
        with RecordWriter(path) as writer:
            writer.write("new", record_pb2.Image())
            raise RuntimeError
    assert data_path(path).exists() and not index_path(path).exists()


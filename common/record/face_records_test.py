from common.proto import record_pb2
from common.record.face_records import FaceRecords, FaceRecordWriter


def test_messages_go_to_their_face_record_and_read_back_by_name(tmp_path):
    with FaceRecordWriter(tmp_path / "segmentations") as writer:
        writer.write("front/000000.jpg", record_pb2.Segmentation(mask_png=b"front"))
        writer.write("up/000000.jpg", record_pb2.Segmentation(mask_png=b"up"))

    assert sorted(path.name for path in (tmp_path / "segmentations").iterdir()) == [
        "front.data", "front.index", "up.data", "up.index"
    ]
    with FaceRecords(tmp_path / "segmentations", record_pb2.Segmentation) as records:
        assert sorted(records.names()) == ["front/000000.jpg", "up/000000.jpg"]
        assert records.read("up/000000.jpg").mask_png == b"up"
        assert "front/000000.jpg" in records
        assert "front/000001.jpg" not in records and "back/000000.jpg" not in records


def test_a_missing_directory_holds_no_messages(tmp_path):
    with FaceRecords(tmp_path / "depths", record_pb2.Depth) as records:
        assert records.names() == [] and "front/000000.jpg" not in records

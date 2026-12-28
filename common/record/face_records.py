"""One record per cube face under a directory, addressed by image name
("<face>/<index>.jpg"): images, depths, or segmentations."""

from pathlib import Path

from common.record.recorder import RecordReader, RecordWriter


def face_of(name):
    return name.partition("/")[0]


class FaceRecords:
    """The `message_type` messages of every face record under `directory`;
    none when it does not exist."""

    def __init__(self, directory, message_type):
        self._readers = {
            index.stem: RecordReader(index.with_suffix(""), message_type)
            for index in Path(directory).glob("*.index")
        }

    def names(self):
        return [name for reader in self._readers.values() for name in reader.names()]

    def __contains__(self, name):
        reader = self._readers.get(face_of(name))
        return reader is not None and name in reader

    def size(self, name):
        return self._readers[face_of(name)].size(name)

    def read(self, name):
        return self._readers[face_of(name)].read(name)

    def close(self):
        for reader in self._readers.values():
            reader.close()

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.close()


class FaceRecordWriter:
    """Writes each message to its face's record under `directory`, opened as
    RecordWriter(path, resume) on the face's first message."""

    def __init__(self, directory, resume=False):
        self._directory = Path(directory)
        self._resume = resume
        self._writers = {}

    def write(self, name, message):
        face = face_of(name)
        if face not in self._writers:
            self._writers[face] = RecordWriter(self._directory / face, self._resume)
        self._writers[face].write(name, message)

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        for writer in self._writers.values():
            writer.__exit__(exception_type, exception, traceback)

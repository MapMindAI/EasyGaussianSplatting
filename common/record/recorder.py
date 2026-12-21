"""Records of protobuf messages: one per cube face and kind (images, depths,
segmentations), so training reads any image's message without opening a file
per image.

A record at `path` is two files. "<path>.data" holds the serialized messages
back to back; "<path>.index" is a RecordIndex naming each message's offset and
size. The index is written last, through a temporary file, so a record whose
writing was interrupted has no index and does not open.
"""

import mmap
import os
from pathlib import Path

from common.proto import record_pb2


def data_path(path):
    path = Path(path)
    return path.with_name(path.name + ".data")


def index_path(path):
    path = Path(path)
    return path.with_name(path.name + ".index")


class RecordWriter:
    """Appends named messages to a new record at `path`, replacing any there."""

    def __init__(self, path):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        index_path(self._path).unlink(missing_ok=True)
        self._data = open(data_path(self._path), "wb")
        self._index = record_pb2.RecordIndex()
        self._names = set()

    def write(self, name, message):
        """Appends `message`, then evicts it from the page cache: on a network
        mount, written pages queue faster than they flush and count toward the
        container's memory limit until they do."""
        if name in self._names:
            raise ValueError(f"{name} is already in the record")
        self._names.add(name)
        payload = message.SerializeToString()
        offset = self._data.tell()
        self._index.entries.add(name=name, offset=offset, size=len(payload))
        self._data.write(payload)
        self._data.flush()
        os.fdatasync(self._data.fileno())
        os.posix_fadvise(self._data.fileno(), offset, len(payload), os.POSIX_FADV_DONTNEED)

    def close(self):
        self._data.close()
        final_path = index_path(self._path)
        temporary_path = final_path.with_name(f"{final_path.name}.partial")
        temporary_path.write_bytes(self._index.SerializeToString())
        os.replace(temporary_path, final_path)

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        # A failed write leaves no index, so the half-written record never opens.
        if exception_type is None:
            self.close()
        else:
            self._data.close()


class RecordReader:
    """Random access by name to the `message_type` messages of the record at `path`."""

    def __init__(self, path, message_type):
        index = record_pb2.RecordIndex()
        index.ParseFromString(index_path(path).read_bytes())
        self._entries = {entry.name: (entry.offset, entry.size) for entry in index.entries}
        self._message_type = message_type
        with open(data_path(path), "rb") as file:
            # mmap refuses an empty file, which a record of empty messages leaves.
            self._data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) \
                if os.fstat(file.fileno()).st_size else b""

    def names(self):
        """The message names, in the order they were written."""
        return list(self._entries)

    def __contains__(self, name):
        return name in self._entries

    def read(self, name):
        offset, size = self._entries[name]
        message = self._message_type()
        message.ParseFromString(self._data[offset:offset + size])
        return message

    def close(self):
        if isinstance(self._data, mmap.mmap):
            self._data.close()

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        self.close()

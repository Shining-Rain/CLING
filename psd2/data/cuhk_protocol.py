"""Read the official CUHK-SYSU query/gallery rows without expanding an entire MAT split."""
import io
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.io import loadmat

from psd2.structures import BoxMode, Boxes


class _Inflated:
    def __init__(self, stream, size):
        self.stream = stream
        self.remaining = size
        self.decoder = zlib.decompressobj()
        self.buffer = bytearray()

    def read(self, size):
        while len(self.buffer) < size and self.remaining:
            chunk = self.stream.read(min(self.remaining, 16384))
            if not chunk:
                raise ValueError("Truncated compressed MAT file")
            self.remaining -= len(chunk)
            self.buffer.extend(self.decoder.decompress(chunk))
        result = self.buffer[:size]
        del self.buffer[:size]
        return bytes(result)


def protocol_rows(path, variable):
    """Decode one Query/Gallery struct with SciPy at a time (compressed or plain MATLAB v5)."""
    with Path(path).open("rb") as raw:
        header = raw.read(128)
        if header[126:128] not in (b"IM", b"MI"):
            raise ValueError(f"Expected an official MATLAB v5 protocol in {path}")
        endian = "<" if header[126:128] == b"IM" else ">"
        pair = struct.Struct(endian + "II")
        outer = raw.read(8)
        kind, size = pair.unpack(outer)
        stream = raw
        if kind == 15:  # miCOMPRESSED
            stream = _Inflated(raw, size)
            kind, size = pair.unpack(stream.read(8))
        if kind != 14:  # miMATRIX
            raise ValueError(f"Missing protocol matrix in {path}")

        def element():
            tag = stream.read(8)
            kind, length = pair.unpack(tag)
            if kind > 65535:  # small data element is wholly contained in the tag
                return tag, tag[4:4 + struct.unpack(endian + "HH", tag[:4])[1]]
            body = stream.read((length + 7) & ~7)
            if len(body) < length:
                raise ValueError(f"Truncated protocol element in {path}")
            return tag + body, body[:length]

        flags, flags_value = element()
        dims, dim_values = element()
        name, name_value = element()
        width, width_value = element()
        fields, field_values = element()
        stride = int.from_bytes(width_value, "little" if endian == "<" else "big")
        field_names = [field_values[i:i + stride].rstrip(b"\0") for i in range(0, len(field_values), stride)]
        if (struct.unpack(endian + "I", flags_value[:4])[0] & 255 != 2
                or name_value.decode() != variable or field_names != [b"Query", b"Gallery"]):
            raise ValueError(f"Unexpected {variable} query/gallery layout in {path}")
        shape = struct.unpack(endian + "ii", dim_values)
        metadata = flags + dims[:8] + pair.pack(1, 1) + name + width + fields
        for _ in range(shape[0] * shape[1]):
            query, _ = element()
            gallery, _ = element()
            row = metadata + query + gallery
            file = io.BytesIO(header + pair.pack(14, len(row)) + row)
            yield loadmat(file, variable_names=[variable])[variable][0, 0]


class CuhkGallery:
    """Ordered image names and sparse positive boxes shared by an identity's descriptions."""
    def __init__(self, dataset_dir, pid, names, positives):
        self.dataset_dir = dataset_dir
        self.pid = pid
        self.names = np.asarray(names, dtype="S")
        self.positives = positives

    def __len__(self):
        return len(self.names)

    def items(self):
        empty = Boxes(np.empty((0, 4), dtype=np.float32), BoxMode.XYXY_ABS)
        for index, encoded in enumerate(self.names):
            box = self.positives.get(index)
            yield encoded.decode(), empty if box is None else Boxes(box, BoxMode.XYXY_ABS)

    def __getitem__(self, index):
        # Preserve the public dataset-record interface for external inspection.
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        name = self.names[index].decode()
        box = self.positives.get(index % len(self))
        return {"file_name": str(Path(self.dataset_dir) / "Image/SSM" / name), "image_id": name,
                "annotations": [{"bbox": np.empty(0, np.float32) if box is None else box,
                                 "bbox_mode": BoxMode.XYXY_ABS, "person_id": None if box is None else self.pid}]}


def iter_gallery_items(gallery):
    if isinstance(gallery, CuhkGallery):
        return gallery.items()
    return ((instance.image_id, instance.org_gt_boxes) for instance in gallery)

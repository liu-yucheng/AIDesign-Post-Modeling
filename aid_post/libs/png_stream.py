"""Streaming Portable Network Graphics writer."""

# Copyright 2022-2026 Yucheng Liu. Under the AGPL 3.0 License.
# AGPL 3.0 License: https://www.gnu.org/licenses/agpl-3.0.txt .

import struct
import zlib

import numpy

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
"""Portable Network Graphics file signature."""

_CHUNK_SIZE = 1 << 22
"""Maximum compressed data chunk size in bytes."""

_CHANNEL_COUNT = 3
"""Output channel count for an RGB image."""


def _make_chunk(chunk_type, data):
    """Build one Portable Network Graphics chunk.

    Args:
        chunk_type: four byte chunk type code.
        data: chunk payload bytes.

    Returns:
        Complete chunk bytes with length and cyclic redundancy check.
    """
    body = chunk_type + data
    checksum = zlib.crc32(body) & 0xFFFFFFFF
    length = struct.pack(">I", len(data))
    check = struct.pack(">I", checksum)
    result = length + body + check
    return result


class PngStreamWriter:
    """Write an 8-bit RGB Portable Network Graphics image row by row.

    The writer keeps only one compressed data buffer in memory.
    It supports images with billions of pixels.
    """

    def __init__(self, location, width, height, compress_level=6):
        """Open the output file and write the image header.

        Args:
            location: output file location.
            width: image width in pixels.
            height: image height in pixels.
            compress_level: zlib compression level from 0 to 9.

        Raises:
            ValueError: if the width or the height is not positive.
        """
        self._location = str(location)
        self._width = int(width)
        self._height = int(height)

        if self._width <= 0 or self._height <= 0:
            raise ValueError(f"Image size must be positive; gets width {self._width} and height {self._height}")

        self._rows_written = 0
        self._file = open(self._location, "wb")
        self._compressor = zlib.compressobj(int(compress_level))
        self._buffer = bytearray()

        self._file.write(_PNG_SIGNATURE)
        header = struct.pack(">IIBBBBB", self._width, self._height, 8, 2, 0, 0, 0)
        self._file.write(_make_chunk(b"IHDR", header))

    def _flush_chunks(self, final):
        """Flush the compressed data buffer into image data chunks.

        Args:
            final: whether to flush all remaining bytes.
        """
        while len(self._buffer) >= _CHUNK_SIZE or (final and len(self._buffer) > 0):
            take = min(_CHUNK_SIZE, len(self._buffer))
            data = bytes(self._buffer[:take])
            del self._buffer[:take]
            self._file.write(_make_chunk(b"IDAT", data))

    def write_rows(self, rows):
        """Write a block of RGB image rows.

        Args:
            rows: array with shape (row_count, width, 3).
                Values are clipped to the 8-bit range and rounded if needed.

        Raises:
            ValueError: if the size does not match the header or the image is full.
        """
        array = numpy.asarray(rows)

        if array.dtype != numpy.uint8:
            array = numpy.clip(numpy.rint(array), 0, 255).astype(numpy.uint8)

        if array.ndim != 3 or int(array.shape[1]) != self._width or int(array.shape[2]) != _CHANNEL_COUNT:
            info = f"Expected rows with shape (row_count, {self._width}, {_CHANNEL_COUNT}); gets {array.shape}"
            raise ValueError(info)

        row_count = int(array.shape[0])

        if self._rows_written + row_count > self._height:
            info = f"Writing {row_count} rows exceeds image height {self._height}"
            raise ValueError(info)

        # Each scanline starts with filter type byte 0 for no filtering.
        raw = array.reshape(row_count, self._width * _CHANNEL_COUNT)
        filtered = numpy.zeros((row_count, self._width * _CHANNEL_COUNT + 1), dtype=numpy.uint8)
        filtered[:, 1:] = raw
        compressed = self._compressor.compress(filtered.tobytes())
        self._rows_written += row_count

        if compressed:
            self._buffer.extend(compressed)
            self._flush_chunks(False)

    def close(self):
        """Finish the image data stream and close the output file."""
        if self._file is None:
            return

        tail = self._compressor.flush()

        if tail:
            self._buffer.extend(tail)

        self._flush_chunks(True)
        self._file.write(_make_chunk(b"IEND", b""))
        self._file.close()
        self._file = None

    def __enter__(self):
        """Enter the context manager.

        Returns:
            The writer instance.
        """
        return self

    def __exit__(self, exception_type, exception_value, exception_traceback):
        """Close the writer when the context manager exits.

        Args:
            exception_type: exception type.
            exception_value: exception value.
            exception_traceback: exception traceback.
        """
        _ = exception_type, exception_value, exception_traceback
        self.close()

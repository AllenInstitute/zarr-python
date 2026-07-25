from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.abc.codec import ArrayBytesCodec
from zarr.core.buffer import Buffer, NDBuffer
from zarr.core.common import JSON, parse_named_configuration

if TYPE_CHECKING:
    from typing import Self

    from zarr.core.array_spec import ArraySpec


# dtype name -> (is_float, bits_per_sample, exponent_bits)
_SUPPORTED_DTYPES: dict[str, tuple[bool, int, int]] = {
    "uint8": (False, 8, 0),
    "uint16": (False, 16, 0),
    "float16": (True, 16, 5),
    "float32": (True, 32, 8),
}
# Channel counts (S) supported by this codec: grayscale (L), grayscale+alpha
# (LA), RGB, and RGBA.
_SUPPORTED_CHANNELS: tuple[int, ...] = (1, 2, 3, 4)

_JXL_CONTAINER_SIG = bytes([0, 0, 0, 0x0C, 0x4A, 0x58, 0x4C, 0x20, 0x0D, 0x0A, 0x87, 0x0A])


def _import_imagecodecs() -> Any:
    try:
        import imagecodecs
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "The 'jpegxl' codec requires the 'imagecodecs' package. "
            "Install it with `pip install imagecodecs` (or the 'jpegxl' extra)."
        ) from exc
    return imagecodecs


# ---------------------------------------------------------------------------
# JPEG XL codestream header parsing (pure Python; no imagecodecs required)
# ---------------------------------------------------------------------------


class _BitReader:
    """LSB-first bit reader for the JPEG XL codestream."""

    def __init__(self, data: bytes, bit_pos: int = 0) -> None:
        self._d = data
        self._p = bit_pos

    def u(self, n: int) -> int:
        v = 0
        for i in range(n):
            v |= ((self._d[self._p >> 3] >> (self._p & 7)) & 1) << i
            self._p += 1
        return v

    def boolean(self) -> bool:
        return self.u(1) == 1

    def u32(
        self,
        c0: tuple[str, Any],
        c1: tuple[str, Any],
        c2: tuple[str, Any],
        c3: tuple[str, Any],
    ) -> int:
        # Each c is ("v", value) for a literal, or ("u", (nbits, offset)).
        kind, arg = (c0, c1, c2, c3)[self.u(2)]
        return arg if kind == "v" else self.u(arg[0]) + arg[1]


def _extract_codestream(data: bytes) -> bytes:
    """Return the bare codestream bytes from a bare stream or a JXL container."""
    if len(data) >= 2 and data[0] == 0xFF and data[1] == 0x0A:
        return data
    if data[:12] == _JXL_CONTAINER_SIG:
        i = 0
        partial: list[bytes] = []
        while i + 8 <= len(data):
            size = int.from_bytes(data[i : i + 4], "big")
            typ = data[i + 4 : i + 8]
            header = 8
            if size == 1:
                size = int.from_bytes(data[i + 8 : i + 16], "big")
                header = 16
            if size == 0:
                size = len(data) - i
            payload = data[i + header : i + size]
            if typ == b"jxlc":
                return payload
            if typ == b"jxlp":
                partial.append(payload[4:])  # skip the 4-byte partial-codestream index
            i += size
        if partial:
            return b"".join(partial)
        raise ValueError("jpegxl: no jxlc/jxlp codestream box found in container")
    raise ValueError("jpegxl: input is not a JPEG XL codestream or container")


def _read_size_header(br: _BitReader) -> tuple[int, int]:
    small = br.boolean()
    if small:
        ysize = 8 * (br.u(5) + 1)
    else:
        ysize = br.u32(("u", (9, 1)), ("u", (13, 1)), ("u", (18, 1)), ("u", (30, 1)))
    ratio = br.u(3)
    if ratio == 0:
        if small:
            xsize = 8 * (br.u(5) + 1)
        else:
            xsize = br.u32(("u", (9, 1)), ("u", (13, 1)), ("u", (18, 1)), ("u", (30, 1)))
    else:
        num, den = {
            1: (1, 1),
            2: (12, 10),
            3: (4, 3),
            4: (3, 2),
            5: (16, 9),
            6: (5, 4),
            7: (2, 1),
        }[ratio]
        xsize = ysize * num // den
    return xsize, ysize


def _read_preview_header(br: _BitReader) -> None:
    div8 = br.boolean()
    if div8:
        br.u(5)
    else:
        br.u32(("u", (7, 1)), ("u", (9, 1)), ("u", (10, 1)), ("u", (12, 1)))
    if br.u(3) == 0:  # ratio
        if div8:
            br.u(5)
        else:
            br.u32(("u", (7, 1)), ("u", (9, 1)), ("u", (10, 1)), ("u", (12, 1)))


def _read_animation_header(br: _BitReader) -> None:
    br.u32(("v", 100), ("v", 1000), ("u", (10, 1)), ("u", (30, 1)))  # tps_numerator
    br.u32(("v", 1), ("v", 1001), ("u", (8, 1)), ("u", (10, 1)))  # tps_denominator
    br.u32(("v", 0), ("u", (3, 0)), ("u", (16, 0)), ("u", (32, 0)))  # num_loops
    br.boolean()  # have_timecodes


def _read_bit_depth(br: _BitReader) -> tuple[bool, int, int]:
    is_float = br.boolean()
    if not is_float:
        bits = br.u32(("v", 8), ("v", 10), ("v", 12), ("u", (6, 1)))
        return False, bits, 0
    bits = br.u32(("v", 32), ("v", 16), ("v", 24), ("u", (6, 1)))
    exp = br.u(4) + 1
    return True, bits, exp


def parse_jxl_header(data: bytes) -> dict[str, Any]:
    """Extract width, height and sample bit depth from a JPEG XL image.

    Parses only the codestream fields up to ``BitDepth`` -- enough to enforce
    the codec's shape and data-type contracts -- and handles both the bare
    codestream and the ISOBMFF container form.
    """
    cs = _extract_codestream(bytes(data))
    if not (len(cs) >= 2 and cs[0] == 0xFF and cs[1] == 0x0A):
        raise ValueError("jpegxl: codestream does not begin with 0xFF 0x0A")
    br = _BitReader(cs, bit_pos=16)  # skip the 2-byte signature
    width, height = _read_size_header(br)
    if br.boolean():  # all_default ImageMetadata -> 8-bit unsigned
        return {"width": width, "height": height, "float": False, "bits_per_sample": 8, "exp_bits": 0}
    if br.boolean():  # extra_fields
        br.u(3)  # orientation - 1
        if br.boolean():  # have_intrinsic_size
            _read_size_header(br)
        if br.boolean():  # have_preview
            _read_preview_header(br)
        if br.boolean():  # have_animation
            _read_animation_header(br)
    is_float, bits, exp = _read_bit_depth(br)
    return {"width": width, "height": height, "float": is_float, "bits_per_sample": bits, "exp_bits": exp}


def interpret_native_shape(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Map a chunk shape to the native JPEG XL ``(F, H, W, S)`` per the contract.

    A trailing axis of size <= 4 is the sample (channel) axis, matching the
    behaviour of the imagecodecs reference bindings. Raises for any rank outside
    the four allowed forms ``[H,W]`` / ``[H,W,S]`` / ``[F,H,W]`` / ``[F,H,W,S]``.
    """
    nd = len(shape)
    if nd == 2:  # [H, W]
        return 1, shape[0], shape[1], 1
    if nd == 3:
        if shape[2] <= 4:  # [H, W, S]
            return 1, shape[0], shape[1], shape[2]
        return shape[0], shape[1], shape[2], 1  # [F, H, W]
    if nd == 4:  # [F, H, W, S]
        return shape[0], shape[1], shape[2], shape[3]
    raise ValueError(
        f"jpegxl: chunk shape {shape} is not one of the allowed forms "
        "[H,W], [H,W,S], [F,H,W], [F,H,W,S]; insert a reshape/transpose codec first"
    )


def squeeze_native_shape(fhws: tuple[int, int, int, int]) -> tuple[int, ...]:
    """Native decoded shape: drop the F axis when F == 1 and the S axis when S == 1."""
    f, h, w, s = fhws
    out: list[int] = []
    if f != 1:
        out.append(f)
    out += [h, w]
    if s != 1:
        out.append(s)
    return tuple(out)


@dataclass(frozen=True)
class JpegXlCodec(ArrayBytesCodec):
    """JPEG XL codec.

    Encodes each array chunk as a `JPEG XL <https://jpeg.org/jpegxl/>`_
    codestream. The chunk is passed to the encoder unchanged, so its axes map to
    the native JPEG XL shape ``[frames, height, width, samples]`` (with the
    ``frames`` axis omitted when there is one frame and the ``samples`` axis
    omitted when there is one channel). To store an array whose chunk shape is
    not already one of ``[H,W]`` / ``[H,W,S]`` / ``[F,H,W]`` / ``[F,H,W,S]``,
    chain a ``transpose`` and/or ``reshape`` codec before this one.

    Encoding is lossless by default. The ``effort``, ``distance`` and
    ``lossless`` parameters are encoder hints recorded in the configuration;
    decoders ignore them, since everything needed to decode is in the
    codestream. Requires the optional ``imagecodecs`` package.
    """

    is_fixed_size = False

    lossless: bool = True
    effort: int = 7
    distance: float = 0.0

    def __init__(self, *, lossless: bool = True, effort: int = 7, distance: float = 0.0) -> None:
        object.__setattr__(self, "lossless", bool(lossless))
        object.__setattr__(self, "effort", int(effort))
        object.__setattr__(self, "distance", float(distance))

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        _, configuration_parsed = parse_named_configuration(
            data, "jpegxl", require_configuration=False
        )
        configuration_parsed = configuration_parsed or {}
        # `configuration` is an open set of encoder hints; per the spec a decoder
        # MUST NOT reject a chunk over members it does not recognize, so keep only
        # the parameters this implementation understands and ignore the rest.
        known = {
            key: configuration_parsed[key]
            for key in ("lossless", "effort", "distance")
            if key in configuration_parsed
        }
        return cls(**known)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, JSON]:
        return {
            "name": "jpegxl",
            "configuration": {
                "lossless": self.lossless,
                "effort": self.effort,
                "distance": self.distance,
            },
        }

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Self:
        return self

    @staticmethod
    def _dtype_spec(chunk_spec: ArraySpec) -> tuple[str, tuple[bool, int, int]]:
        name = np.dtype(chunk_spec.dtype.to_native_dtype()).name
        if name not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"jpegxl: unsupported data type {name!r}; supported: {sorted(_SUPPORTED_DTYPES)}"
            )
        return name, _SUPPORTED_DTYPES[name]

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        imagecodecs = _import_imagecodecs()
        self._dtype_spec(chunk_spec)
        arr = np.ascontiguousarray(chunk_array.as_numpy_array())
        _f, _h, _w, s = interpret_native_shape(arr.shape)
        if s not in _SUPPORTED_CHANNELS:
            raise ValueError(
                f"jpegxl: unsupported channel count S={s} for chunk shape {arr.shape}; "
                f"supported: {_SUPPORTED_CHANNELS}. Store extra channels as a chunk/shard "
                "dimension instead."
            )
        kwargs: dict[str, Any] = {"effort": self.effort}
        if self.lossless:
            kwargs["lossless"] = True
        else:
            kwargs["distance"] = self.distance
        encoded = imagecodecs.jpegxl_encode(arr, **kwargs)
        return chunk_spec.prototype.buffer.from_bytes(bytes(encoded))

    async def _encode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        imagecodecs = _import_imagecodecs()
        raw = chunk_bytes.to_bytes()
        _name, (want_float, want_bits, want_exp) = self._dtype_spec(chunk_spec)

        # The codestream bit depth must match the array data type; never rescale.
        hdr = parse_jxl_header(raw)
        if (
            hdr["float"] != want_float
            or hdr["bits_per_sample"] != want_bits
            or (want_float and hdr["exp_bits"] != want_exp)
        ):
            raise ValueError(
                f"jpegxl: codestream bit depth (float={hdr['float']}, "
                f"bits={hdr['bits_per_sample']}, exp={hdr['exp_bits']}) does not match "
                f"array dtype {np.dtype(chunk_spec.dtype.to_native_dtype()).name}"
            )

        f, h, w, s = interpret_native_shape(chunk_spec.shape)
        if s not in _SUPPORTED_CHANNELS:
            raise ValueError(
                f"jpegxl: unsupported channel count S={s}; supported: {_SUPPORTED_CHANNELS}"
            )
        if hdr["width"] != w or hdr["height"] != h:
            raise ValueError(
                f"jpegxl: codestream is {hdr['width']}x{hdr['height']} but chunk shape "
                f"{chunk_spec.shape} implies width={w} height={h}"
            )

        arr = imagecodecs.jpegxl_decode(raw)
        native = squeeze_native_shape((f, h, w, s))
        if tuple(arr.shape) != native:
            raise ValueError(
                f"jpegxl: decoded native shape {tuple(arr.shape)} is inconsistent with chunk "
                f"shape {chunk_spec.shape} (expected native {native})"
            )

        dtype = chunk_spec.dtype.to_native_dtype()
        arr = np.ascontiguousarray(arr, dtype=dtype).reshape(chunk_spec.shape)
        return chunk_spec.prototype.nd_buffer.from_numpy_array(arr)

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)

    def compute_encoded_size(self, _input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        raise NotImplementedError

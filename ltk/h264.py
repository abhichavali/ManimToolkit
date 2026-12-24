"""Frames where nothing changed, without the encoder. The Mac's media engine takes about 5 ms for every 1080p picture, changed or not, and nothing
makes it faster, so half of a render used to go into encoding the same picture again. H.264 has a word for "all as before": a slice in which
every block is skipped, some ten bytes. Repeats puts those between the encoder's own frames and renumbers what comes after."""
import re


class _Bits:
    def __init__(self, b): self.v, self.n, self.i = int.from_bytes(b, "big"), len(b) * 8, 0

    def u(self, k):
        self.i += k
        return self.v >> (self.n - self.i) & ((1 << k) - 1)

    def ue(self):
        z = 0
        while not self.u(1):
            z += 1
        return (1 << z) - 1 + self.u(z)


def _ue(k): return "0" * ((k + 1).bit_length() - 1) + f"{k + 1:b}"
def _plain(b): return b.replace(b"\0\0\3", b"\0\0")
def _escaped(b): return re.sub(b"\0\0(?=[\0-\3])", b"\0\0\3", b)
def _units(b): return re.split(b"\0?\0\0\1", b)[1:]


class Repeats:
    """Repeats(extradata) reads the stream's parameters and raises ValueError if they aren't the simple kind this can extend."""

    def __init__(self, extra):
        sets = _units(extra)
        if [x[0] & 31 for x in sets] != [7, 8]:
            raise ValueError("not a stream with one pair of parameter sets")
        q = _Bits(_plain(sets[0][1:]))
        profile = q.u(8)
        q.u(16)
        q.ue()
        if profile in (100, 110, 122, 244):
            if (q.ue(), q.ue(), q.ue(), q.u(1), q.u(1)) != (1, 0, 0, 0, 0):
                raise ValueError("not plain 8-bit 4:2:0")
        self.fn = q.ue() + 4
        poc = q.ue()
        self.poc = q.ue() + 4 if poc == 0 else 0
        refs, _, w, h, whole = q.ue(), q.u(1), q.ue() + 1, q.ue() + 1, q.u(1)
        p = _Bits(_plain(sets[1][1:]))
        ids = p.ue(), p.ue()
        cabac, bottom, groups, l0, _, weighted, _ = p.u(1), p.u(1), p.ue(), p.ue(), p.ue(), p.u(1), p.u(2)
        p.ue(), p.ue(), p.ue()
        self.filter, _, redundant = p.u(1), p.u(1), p.u(1)
        if poc or refs != 1 or not whole or any((*ids, cabac, bottom, groups, l0, weighted, redundant)):
            raise ValueError("this encoder numbers its frames in a way that can't be extended")
        self.blocks, self.count = w * h, 0       # count: frames since the last keyframe, ours and the encoder's

    def _numbers(self): return f"{self.count % (1 << self.fn):0{self.fn}b}{self.count % (1 << self.poc):0{self.poc}b}"

    def again(self):
        """The bytes of one more frame just like the last."""
        self.count += 1
        s = "1" + _ue(0) + "1" + self._numbers() + "000" + "1" + "010" * self.filter + _ue(self.blocks) + "1"
        s += "0" * (-len(s) % 8)
        return b"\0\0\0\1\x21" + _escaped(int(s, 2).to_bytes(len(s) // 8, "big"))

    def renumber(self, data):
        """An encoder's frame, with the numbers it has now that others stand before it."""
        out, first = [], True
        for nal in _units(data):
            kind = nal[0] & 31
            if kind == 5:
                self.count = 0
            elif kind == 1:
                if not nal[0] >> 5:
                    raise ValueError("a frame that nothing refers to")
                self.count += first
                first = False
                raw = _plain(nal[1:])
                q = _Bits(raw[:16])
                q.ue(), q.ue(), q.ue()
                k = self.fn + self.poc
                mask = ((1 << k) - 1) << (q.n - q.i - k)
                q.v = q.v & ~mask | int(self._numbers(), 2) << (q.n - q.i - k)
                nal = nal[:1] + _escaped(q.v.to_bytes(q.n // 8, "big") + raw[16:])
            out += [b"\0\0\0\1", nal]
        return b"".join(out)

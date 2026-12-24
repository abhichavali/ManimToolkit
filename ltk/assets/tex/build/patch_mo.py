"""MathJax overlaps the pieces of stretched symbols by 0.1em to hide seams; exact CM pieces need 0.03em."""
import sys
p = sys.argv[1]
s = open(p).read()
for old, new in (("""        T = Math.max(0, T - VFUZZ);
        B = Math.max(0, B - VFUZZ);""", """        var F = (n >= 0x239B && n <= 0x23AE) || n === 0xE000 ? 0.03 : VFUZZ; // LTK
        T = Math.max(0, T - F);
        B = Math.max(0, B - F);"""), ("""        R = Math.max(0, R - HFUZZ);
        L = Math.max(0, L - HFUZZ);""", """        var F = n === 0xE154 ? 0.03 : HFUZZ;
        R = Math.max(0, R - F);
        L = Math.max(0, L - F);""")):
    assert "LTK" in s or old in s
    s = s.replace(old, new)
open(p, "w").write(s)

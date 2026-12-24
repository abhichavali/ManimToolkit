"""Does rendering get in the user's way?   python tests/late_frames.py [recipe ...]
Runs a light GPU app at 60 frames a second, alone and then beside a render of each recipe, and counts the frames that finish late."""
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def app(secs, name):
    import moderngl
    c = moderngl.create_standalone_context()
    c.simple_framebuffer((1440, 900)).use()
    p = c.program(vertex_shader="#version 330\nin vec2 p; void main(){gl_Position=vec4(p,0,1);}", fragment_shader="#version 330\nuniform float t; out vec4 o;"
                  "void main(){float s=0.; for(int i=0;i<12;i++) s+=sin(gl_FragCoord.x*.01*float(i)+t); o=vec4(s);}")
    v = c.simple_vertex_array(p, c.buffer(np.array([-1, -1, 3, -1, -1, 3], "f4").tobytes()), "p")
    d, t0, n = [], time.time(), 0
    while time.time() - t0 < secs:
        time.sleep(max(0, t0 + n / 60 - time.time()))
        a = time.time()
        p["t"].value = a % 100
        v.render()
        c.finish()
        d.append(1000 * (time.time() - a))
        n = max(n + 1, int((time.time() - t0) * 60))
    print(f"{name:24} median {np.median(d):5.1f} ms, 95% {np.percentile(d, 95):5.1f}, worst {max(d):4.0f}; late {np.mean(np.array(d) > 16.7) * 100:4.1f}%", flush=True)


def load(name, secs):
    sys.path.insert(0, os.path.dirname(HERE))
    os.environ["LTK_VOICE"] = "off"
    import tempfile
    from ltk import load as read, render
    s = next(x for x in read(os.path.join(HERE, "..", "ltk", "recipes.py")).scenes if x.name == name)
    s.duration, t = min(s.duration, 8), time.time()
    with tempfile.TemporaryDirectory() as d:
        while time.time() - t < secs:
            render.render_scene(s, os.path.join(d, "x.mp4"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--load"]:
        load(sys.argv[2], float(sys.argv[3]))
    else:
        app(6, "nothing else")
        for name in sys.argv[1:] or ["graph_area_tangent", "plane_to_surface", "fractal_dive"]:
            p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--load", name, "9"])
            time.sleep(3)
            app(6, name)
            if p.wait():
                sys.exit(f"{name}: the render failed, so its line above means nothing")

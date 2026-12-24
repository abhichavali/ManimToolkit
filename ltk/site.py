"""The study website around rendered videos. Run in the project folder, after `ltk render`.

    web_copy(name)            out/<name>.mp4 -> web/<name>.mp4, under claude.ai's 32 MB a file
    build_site(names)         web/index.html: player, chapters, captions, transcript, resume, checkpoints, quiz, chat
    youtube({name: url})      play a video from YouTube on the site instead of shipping its file
    guide("guide.md")         web/guide.html: a handout to print or read, worked at the video's checkpoints (no LaTeX)
    serve("web")              http://127.0.0.1:8000, seekable, with the chat box answered by Claude using YOUR API key

The key: ANTHROPIC_API_KEY, else .anthropic_api_key in the project, the served folder or its parent, else in the home
folder. A key that isn't scoped to a workspace also needs ANTHROPIC_WORKSPACE_ID or .anthropic_workspace_id. The key
stays in this process: it is never printed or put in a page, and dotfiles are never served.
"""
from __future__ import annotations

import base64
import functools
import http.server
import importlib.util
import json
import mimetypes
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html import escape
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets" / "site"
CAP = 30e6                        # bytes per web video: claude.ai artifacts take 32 MB a file
MODEL = "claude-sonnet-5-6"       # chat
mimetypes.add_type("text/vtt", ".vtt")


def _json(path, default=None):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else default


def _dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _names(names, root=Path(".")):
    """Video names, from names or .mp4 paths; none: every video rendered in root/out."""
    if isinstance(names, str):
        names = [names]
    return ([re.sub(r"\.(mp4|py|json)$", "", Path(n).name) for n in names or []]
            or sorted(p.stem for p in (root / "out").glob("*.json") if p.with_suffix(".mp4").exists()))


# ---------------------------------------------------------------- web copies
def web_copy(name, mb_per_min=None):
    """out/<name>.mp4 -> web/<name>.mp4, small enough to publish. A video already under the limit is copied as it is."""
    return _encode(Path("out") / f"{name}.mp4", Path("web") / f"{name}.mp4", mb_per_min)


def _encode(src, dst, mb_per_min=None):
    import av
    if not src.exists():
        sys.exit(f"no {src}: render the video first")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(src)) as c:
        secs, v = c.duration / av.time_base, c.streams.video[0]
        cc = v.codec_context
        h264, fps, h, sound = cc.name == "h264", float(v.average_rate), cc.height, bool(c.streams.audio)
    cap = min(CAP, mb_per_min * 1e6 * secs / 60) if mb_per_min else CAP
    tmp = dst.with_suffix(".part.mp4")
    if h264 and src.stat().st_size < cap:
        _remux(src, tmp)
        how = "copied"
    else:
        # narration at 64 kbit/s is 11 MB for 24 min, more than the picture: it gets at most ~45% of the budget
        audio = min(64e3, max(32e3, .45 * cap * 8 / secs)) if sound else 0
        rate = max(60e3, .95 * cap * 8 / secs - audio)
        for _ in range(4):
            # the longer the video, the fewer bits a second: first 30 fps with x264, slower but far better there. 720p comes
            # last: drawings on black stay sharper at 1080p even at 200 kbit/s (a third of the error)
            low = rate < 1.8e5
            f, tall = min(fps, 30) if rate < 1.2e6 else fps, min(h, 720) if low else h
            codec = "h264_videotoolbox" if "h264_videotoolbox" in av.codecs_available and rate >= 1.2e6 else "libx264"
            _transcode(src, tmp, codec, int(rate), int(audio), f, tall)
            if tmp.stat().st_size < cap:
                break
            rate *= .93 * cap / tmp.stat().st_size
        how = f"{tall}p{f:.0f}, {rate / 1e3:.0f} kbit/s"
    os.replace(tmp, dst)
    size = dst.stat().st_size
    print(f"{dst}: {secs / 60:.1f} min, {size / 1e6:.1f} MB ({how}){'  OVER THE LIMIT' if size >= cap else ''}")
    return dst


def _remux(src, dst):  # same streams, with the index first so it plays while it downloads
    import av
    with av.open(str(src)) as i, av.open(str(dst), "w", options={"movflags": "+faststart"}) as o:
        to = {s.index: o.add_stream_from_template(s) for s in i.streams if s.type in ("video", "audio")}
        for p in i.demux(*(i.streams[k] for k in to)):
            if p.dts is not None:
                p.stream = to[p.stream.index]
                o.mux(p)


def _transcode(src, dst, codec, rate, audio, fps, h):
    import av
    from fractions import Fraction
    fps = Fraction(fps).limit_denominator(1001)
    with av.open(str(src)) as i, av.open(str(dst), "w", options={"movflags": "+faststart"}) as o:
        vi, ai = i.streams.video[0], i.streams.audio[0] if audio else None
        vi.codec_context.thread_type = "AUTO"
        w = round(vi.codec_context.width * h / vi.codec_context.height / 2) * 2
        vo = o.add_stream(codec, rate=fps, options={"preset": "medium", "tune": "animation"} if codec == "libx264" else {})
        cc = vo.codec_context
        cc.width, cc.height, cc.pix_fmt, cc.bit_rate, cc.gop_size, cc.time_base = w, h, "yuv420p", rate, int(fps * 5), 1 / fps
        if ai:
            ao = o.add_stream("aac", rate=48000, layout="mono")
            ao.codec_context.bit_rate = audio
        last = -1
        for p in i.demux(*filter(None, (vi, ai))):
            for f in p.decode():
                if p.stream is ai:
                    o.mux(ao.encode(f))
                elif (n := round(f.time * fps)) > last:  # drops frames when the rate goes down
                    f = f.reformat(w, h, "yuv420p")
                    f.pts, f.time_base, last = n, 1 / fps, n
                    f.pict_type = 0  # the encoder picks its own keyframes
                    o.mux(vo.encode(f))
        o.mux(vo.encode(None))
        if ai:
            o.mux(ao.encode(None))


# ---------------------------------------------------------------- youtube
YT_ID = re.compile(r"(?:^|v=|youtu\.be/|/embed/|/shorts/|/live/)([\w-]{11})(?:$|[?&#/])")


def youtube(mapping=None):
    """{name: YouTube URL} plays those videos from YouTube on the site, {name: ""} puts one back on its own file, no
    mapping lists what's where. Uploading is by hand (Unlisted, with Allow embedding on): YouTube locks API uploads from
    unaudited projects to private."""
    known, saved = _names(None), _json("web/youtube.json", {})
    if not known:
        sys.exit("no videos in out/: render one first")
    for name, url in (mapping or {}).items():
        if name not in known:
            sys.exit(f"{name}: no such video (have {' '.join(known)})")
        if not url:
            saved.pop(name, None)
            continue
        m = YT_ID.search(url.strip())
        if not m:
            sys.exit(f"{name}: no YouTube video id in {url!r}")
        try:
            urllib.request.urlopen(f"https://www.youtube.com/oembed?format=json&url=https://youtu.be/{m[1]}", timeout=15)
        except urllib.error.HTTPError as e:
            sys.exit(f"{name}: YouTube won't embed {m[1]} (HTTP {e.code}): it must exist, be Unlisted or Public, and have "
                     "Allow embedding on")
        except urllib.error.URLError as e:
            print(f"{name}: couldn't reach YouTube to check {m[1]} ({e.reason}); saved anyway")
        saved[name] = {"id": m[1], "size": Path("out", f"{name}.mp4").stat().st_size}
    if mapping:
        _dump("web/youtube.json", saved)
    for n in known:
        print(f"{n}  " + (f"https://youtu.be/{saved[n]['id']}" if n in saved
                          else f"its own file (to change that, upload out/{n}.mp4 as Unlisted and give its URL)"))


# ---------------------------------------------------------------- guide
def _svg(o, label):
    """A typeset layout (ltk.mathtex) as an inline SVG that sits on the text's baseline."""
    h, d = o.height + .02, o.depth + .02
    return (f'<svg class="tex" role="img" aria-label="{escape(label)}" viewBox="0 {-h:.3f} {o.width:.3f} {h + d:.3f}" '
            f'style="width:{o.width:.3f}em;height:{h + d:.3f}em;vertical-align:{-d:.3f}em"><path transform="scale(1 -1)" '
            f'd="{"".join(g.path for g in o.glyphs)}"/></svg>')


def _cm(text):
    """A title in Computer Modern, one SVG per word so it wraps; plain text where a letter has no outline."""
    try:
        from .mathtex import typeset_text
        return " ".join(_svg(typeset_text(w, align="left"), w) for w in re.findall(r"(?:\$[^$]+\$|\S)+", text))
    except (ImportError, OSError, ValueError):
        return escape(text)


def _plain(text):
    return re.sub(r"\$([^$]+)\$", r"\1", text)


def _md(text, base=Path(".")):
    """A little Markdown: paragraphs, lists, ### headings, **bold**, *italic*, `code`, ![alt](figure.png), $math$, $$math$$."""
    from .mathtex import typeset
    kept = []

    def keep(html):
        kept.append(html)
        return f"\0{len(kept) - 1}\0"

    def math(m):
        svg = _svg(typeset(m[1] or m[2], display=bool(m[1])), m[1] or m[2])
        return keep(f'<span class="display">{svg}</span>' if m[1] else svg)

    def figure(m):
        kind = mimetypes.guess_type(m[2])[0] or "image/png"
        return keep(f'<img alt="{escape(m[1])}" src="data:{kind};base64,{base64.b64encode((base / m[2]).read_bytes()).decode()}">')

    def block(b):
        if re.match(r"([-*]|\d+\.) ", b):
            tag = "ol" if b[0].isdigit() else "ul"
            items = re.split(r"(?m)^(?:[-*]|\d+\.) +", b)[1:]
            return f"<{tag}>{''.join(f'<li>{x.strip()}</li>' for x in items)}</{tag}>"
        return f"<h3>{b[4:]}</h3>" if b.startswith("### ") else f"<p>{b}</p>"

    text = re.sub(r"`([^`]+)`", lambda m: keep(f"<code>{escape(m[1])}</code>"), text)
    text = re.sub(r"\$\$(.+?)\$\$|(?<!\\)\$(.+?)(?<!\\)\$", math, text, flags=re.S)
    text = escape(re.sub(r"!\[(.*?)\]\((.+?)\)", figure, text).replace("\\$", "$"), quote=False)
    text = re.sub(r"\*(\S(?:[^*]*\S)?)\*", r"<i>\1</i>", re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text, flags=re.S))
    html = "\n".join(block(b.strip()) for b in re.split(r"\n\s*\n", text) if b.strip())
    return re.sub(r"\0(\d+)\0", lambda m: kept[int(m[1])], html)


def _dress(page):
    """A page template with the typeface, the themes and the settings menu put in, so that it needs no other file."""
    def read(f):
        return (ASSETS / f).read_text(encoding="utf-8")
    fonts = "\n".join(f"@font-face {{ font-family: 'LTK Roman'; font-style: {style}; font-weight: {weight}; font-display: block; "
                      f"src: url(data:font/woff2;base64,{base64.b64encode((ASSETS / f'{f}.woff2').read_bytes()).decode()}) format('woff2'); }}"
                      for f, style, weight in (("roman", "normal", 400), ("italic", "italic", 400), ("bold", "normal", 700)))
    return read(page).replace("/*FONTS*/", fonts).replace("/*THEMES*/", read("themes.css")).replace("/*LOOK*/", read("themes.js"))


def _quiz(path):
    """quiz.json with its $math$ typeset: each formula becomes [[mathN]], a key of quiz["math"], the way [[key]] names a drawing."""
    from .mathtex import typeset
    quiz, math = _json(path) or {}, {}

    def tex(text):
        def one(m):
            math.setdefault(m[1], f"math{len(math)}")
            return f"[[{math[m[1]]}]]"
        return re.sub(r"(?<!\\)\$(?=\S)([^$]+?)(?<=[^\s\\])\$(?!\d)", one, text).replace("\\$", "$") if isinstance(text, str) else text

    for q in quiz.get("questions", []):
        q.update({k: [tex(c) for c in q[k]] if k == "choices" else tex(q[k]) for k in ("q", "choices", "why") if k in q})
    if math:
        quiz["math"] = {k: _svg(typeset(t), t) for t, k in math.items()}
    return quiz


def guide(src="guide.md"):
    """guide.md -> web/guide.html, a handout to print (or save as PDF from the browser) and work while the video pauses at
    each checkpoint. The site shows each problem in its checkpoint panel. Without a guide.md, writes one to fill in.
    One guide per video also works: guide-ep01.md -> web/guide-ep01.html."""
    src = Path(src)
    if not src.exists():
        shutil.copy(ASSETS / "guide.md", src)
        print(f"wrote {src} to fill in; then run this again")
        return None
    metas = {n: _json(f"out/{n}.json", {}) for n in _names(None)}
    at = {c["id"]: (n, c["t"]) for n, m in metas.items() for c in m.get("checkpoints", [])}
    head, *parts = re.split(r"(?m)^## +", src.read_text(encoding="utf-8"))
    title = (re.search(r"(?m)^# +(.+)$", head) or [0, "Study guide"])[1].strip()
    md = functools.partial(_md, base=src.resolve().parent)
    cps, ids, body = {}, [], [md(re.sub(r"(?m)^# .*$", "", head))]
    parsed = [(re.match(r"Checkpoint +(\S+?): *(.+)", p), p.partition("\n")) for p in parts]
    many = len({at[m[1]][0] for m, _ in parsed if m and m[1] in at}) > 1  # name the video only when there are several
    back = {"Hint": [], "Solution": []}
    for m, (heading, _, text) in parsed:
        if not m:
            body.append(f"<h2>{escape(heading.strip())}</h2>\n{md(text)}")
            continue
        i, name = m[1], escape(m[2].strip())
        problem, *rest = re.split(r"(?m)^(Hint|Solution): *", text)
        box = re.search(r"(?m)^Box: *([\d.]+(?:cm|in|mm))\s*$", problem)
        problem = md(problem.replace(box[0], "") if box else problem)
        found = dict(zip(rest[::2], rest[1::2]))
        when = "?:??"
        if i in at:
            n, t = at[i]
            when = (f"{escape(metas[n].get('title', n))}, " if many else "") + f"{int(t // 60)}:{int(t % 60):02d}"
        else:
            print(f"GUIDE checkpoint {i} is in {src.name} but not in a rendered video")
        if "Solution" not in found:
            print(f"GUIDE checkpoint {i} has no Solution:")
        tag = f'<b class="id">Checkpoint {escape(i)}</b> <b>{name}</b>'
        for k, x in found.items():
            back[k].append(f'<section id="{k.lower()}-{escape(i)}">{tag}\n{md(x)}</section>')
        body.append(f'<section class="cp"><header>{tag}<time>video {when}</time></header>\n{problem}\n'
                    f'<div class="box" style="height:{box[1] if box else "3cm"}">Your answer</div></section>')
        cps[i] = {"title": m[2].strip(), "html": problem}
        ids.append(i)
    if src.stem == "guide":  # one guide for the whole project: every checkpoint belongs in it
        for i in sorted(set(at) - set(ids)):
            print(f"GUIDE checkpoint {i} is in a video but not in {src.name}")
    body += [f'<div class="back"><h2>{k}s</h2>\n{"".join(v)}</div>' for k, v in back.items() if v]
    out = Path("web") / f"{src.stem}.html"
    out.parent.mkdir(exist_ok=True)
    page = _dress("guide.html")
    out.write_text(page.replace("{{TITLE}}", escape(title)).replace("{{HEADING}}", _cm(title))
                   .replace("{{BODY}}", "\n".join(body)), encoding="utf-8")
    _dump(out.with_suffix(".json"), {"file": out.name, "checkpoints": cps})
    print(f"{out.resolve()}  {len(cps)} checkpoints; print it from a browser for paper or PDF, and rebuild the site to show it")
    return out


# ---------------------------------------------------------------- site
def _cues(text):
    """[[start s, end s, text], ...] from WebVTT."""
    secs = lambda x: sum(float(p) * 60 ** i for i, p in enumerate(reversed(x.strip().split(":"))))
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        ls = block.split("\n")
        i = next((k for k, x in enumerate(ls) if "-->" in x), None)
        if i is not None:
            a, b = ls[i].split("-->")
            out.append([round(secs(a), 3), round(secs(b.split()[0]), 3), " ".join(ls[i + 1:]).strip()])
    return out


FRAME = 50.0                      # seconds of video to one frame of its strip


def _strip(mp4, chapters, duration, dst):
    """The whole video as one row of its frames, as wide as it is long: every section gets its share, and at least one frame. For the list of a series."""
    import av
    from PIL import Image, ImageOps, ImageStat
    shots = []                                     # one small picture every few seconds, from the keyframes
    with av.open(str(mp4)) as f:
        st = f.streams.video[0]
        st.codec_context.skip_frame = "NONKEY"
        for fr in f.decode(st):
            if not shots or fr.time - shots[-1][0] > 1.5:
                im = fr.to_image(width=320, height=180)
                shots.append((fr.time, im, ImageStat.Stat(im.convert("L")).stddev[0]))
    H, W = 120, 120 * 16 / 9 / FRAME              # height, and pixels per second
    out = Image.new("RGB", (max(1, round(duration * W)), H))
    ends = [c["t"] for c in chapters[1:]] + [duration]
    for a, b in zip([0.0, *ends], ends):
        n = max(1, round((b - a) / FRAME))
        for k in range(n):
            t0, t1 = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            near = [x for x in shots if t0 + 0.3 * (t1 - t0) <= x[0] < t1] or [min(shots, key=lambda x: abs(x[0] - (t0 + t1) / 2))]
            x0, x1 = round(t0 * W), round(t1 * W)  # the fullest picture of its stretch, a little after things have appeared
            out.paste(ImageOps.fit(max(near, key=lambda x: x[2])[1], (max(1, x1 - x0), H), Image.LANCZOS), (x0, 0))
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, quality=82, optimize=True)


def _videos(names, root=Path("."), slug="", mb_per_min=None):
    """One project's videos for the page, and the files they need as {path on the site: source}. Captions go inside the
    page (artifacts don't serve .vtt). With a slug (one subject of several) names get "<slug>-" and files "<slug>/"."""
    out, web, pre = root / "out", root / "web", f"{slug}/" if slug else ""
    tubed = _json(web / "youtube.json", {})
    guides = [_json(g) for g in sorted(web.glob("guide*.json"))]
    vids, files = [], {}
    for k, name in enumerate(_names(names, root), 1):
        meta, mp4, small = _json(out / f"{name}.json"), out / f"{name}.mp4", web / f"{name}.mp4"
        if meta is None:
            sys.exit(f"no {out / name}.json: render {name} first")
        m = re.match(r"(ep|p)(\d+)(?![a-z])", name)  # ep01 and p02: episodes and problem walkthroughs, on their own shelves
        title = meta.get("title") or name
        e = dict(stem=f"{slug}-{name}" if slug else name, title=_plain(title), html=_cm(title), sub=meta.get("sub", ""),
                 kind={"ep": "episode", "p": "problem"}[m[1]] if m else "video", n=int(m[2]) if m else k,
                 duration=round(meta["duration"], 1), checkpoints=meta.get("checkpoints", []),
                 chapters=[{"t": round(c["t"], 1), "label": c["title"]} for c in meta.get("chapters", [])])
        vtt = out / f"{name}.vtt"
        e["cues"] = (_cues(vtt.read_text(encoding="utf-8")) if vtt.exists()
                     else [[c["t0"], c["t1"], c["text"]] for c in meta.get("transcript", [])])
        yt = tubed.get(name)
        if yt and mp4.exists() and mp4.stat().st_size != yt["size"]:
            print(f"{name}: rendered again since its upload, so it plays its own file: chapters and checkpoints may have "
                  f"moved. Upload the new one and set its YouTube URL again")
            yt = None
        if yt:
            e["youtube"] = yt["id"]
        else:
            if not small.exists() or mp4.exists() and small.stat().st_mtime < mp4.stat().st_mtime:
                _encode(mp4, small, mb_per_min)
            e["file"] = f"{pre}{name}.mp4"
            files[e["file"]] = small
        if (out / f"{name}.jpg").exists():
            e["poster"] = f"{pre}{name}.jpg"
            files[e["poster"]] = out / f"{name}.jpg"
        src, strip = mp4 if mp4.exists() else small, web / f"{name}.strip.jpg"
        if src.exists():
            if not strip.exists() or strip.stat().st_mtime < src.stat().st_mtime:
                _strip(src, e["chapters"], e["duration"], strip)
            e["strip"] = f"{pre}{name}.strip.jpg"
            files[e["strip"]] = strip
        ids = {c["id"] for c in e["checkpoints"]}
        g = next((g for g in guides if ids & set(g["checkpoints"])), None)
        if g:
            e["guide"] = {"file": pre + g["file"], "checkpoints": {i: c for i, c in g["checkpoints"].items() if i in ids}}
            files[pre + g["file"]] = web / g["file"]
        if slug:
            e["subject"] = slug
        vids.append(e)
    return vids, files


def _subject(s, mb_per_min):
    """One tab of a hub.json: its page entry, videos and files."""
    root, slug = Path(s["dir"]).expanduser(), s["slug"]
    entry = {k: s[k] for k in ("slug", "name", "blurb", "links") if k in s}
    vids, files = _videos(s.get("videos"), root, slug, mb_per_min) if list((root / "out").glob("*.json")) else ([], {})
    if not vids:
        print(f"{s['name']}: no videos in {root / 'out'} yet (its tab says so)")
    for d in s.get("files", []):
        src = root / d["src"]
        if src.exists():
            files[f"{slug}/{src.name}"] = src
            entry.setdefault("files", []).append({"title": d["title"], "path": f"{slug}/{src.name}"})
        else:
            print(f"{s['name']}: {src} not found (skipped)")
    entry["quiz"] = _quiz(root / s.get("quiz", "quiz.json")) or None
    return entry, vids, files


def build_site(names=None, out="web", kicker="", blurb="", title="", subjects=None, mb_per_min=None):
    """The study page, <out>/index.html, for these videos (none named: every video in out/). It re-encodes only videos
    rendered since the last build. quiz.json here adds a quiz (and timed practice exams):
      {"title", "minutes", "questions": [{"id", "ch", "topic", "q", "choices", "answer", "why", "ep"}],
       "exams": [{"title", "ids"}], "chNames": {ch: name}, "figs": {key: svg}}     "ep": the video's name, [[key]]: a drawing
    subjects="hub.json" builds one page with a tab per project instead (default out: site/ next to it):
      {"title", "kicker", "blurb", "subjects": [{"slug", "name", "dir", "blurb", "links": [{"title", "url"}],
       "files": [{"title", "src"}], "videos": [names], "quiz": path}]}     there a question's "ep" is "<slug>-<name>" """
    hub = _json(Path(subjects).expanduser(), {}) if subjects else {}
    if subjects:
        out = Path(subjects).expanduser().parent / "site" if str(out) == "web" else out
        got = [_subject(s, mb_per_min) for s in hub["subjects"]]
        vids, files = [v for _, vs, _ in got for v in vs], {k: f for *_, fs in got for k, f in fs.items()}
    else:
        vids, files = _videos(names, mb_per_min=mb_per_min)
        if not vids:
            sys.exit("no videos in out/: render one first")
    out = Path(out).expanduser()
    heading = title or hub.get("title") or ("" if len(vids) == 1 else Path.cwd().name)  # one video: its own title
    html, heading = (_cm(heading), _plain(heading)) if heading else (vids[0]["html"], vids[0]["title"])
    name = heading.partition(":")[0].strip()  # the tab's title stops before an explaining colon
    data = dict(title=name, heading=heading, html=html, kicker=kicker or hub.get("kicker", ""),
                blurb=blurb or hub.get("blurb", ""), videos=vids)
    if subjects:
        data["subjects"] = [s for s, *_ in got]
    elif Path("quiz.json").exists():
        data["quiz"] = _quiz("quiz.json")
    key, _, where = credentials([Path(s["dir"]).expanduser() for s in hub.get("subjects", [])])
    if key:  # the chat box exists only where a key does; the key itself never goes into the page
        data["chat"] = {"model": MODEL}
    names, n = "; ".join(v["title"] for v in vids[:12]), len(vids)
    about = f"{name}: {'a narrated, animated video' if n == 1 else f'{n} narrated, animated videos'} to watch by section, with the narration as text ({names})."
    page = _dress("player.html").replace("{{TITLE}}", escape(name)).replace("{{ABOUT}}", escape(about[:590])).replace(
        "/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    for f, src in files.items():
        dst = out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve() and (not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime):
            shutil.copy2(src, dst)
    print(f"{(out / 'index.html').resolve()}  ({len(vids)} videos, {sum((out / f).stat().st_size for f in files) / 1e6:.1f} MB)")
    print(f"chat: {f'on ({MODEL}; key found in {where})' if key else 'off (no Anthropic API key found)'}")
    _plan(out, files, vids, data)
    return out / "index.html"


def _plan(out, files, vids, data):
    """How to publish the page as a claude.ai artifact: its files in batches of under 67 MB, all to the same artifact."""
    tubed = sum("youtube" in e for e in vids)
    if tubed:  # artifacts refuse embeds, so these videos would only show a link there
        return print(f"host: {tubed} of {len(vids)} videos embed from YouTube, which claude.ai artifacts refuse. Serve it "
                     f"locally or put {out.resolve()} on a static host (http(s): YouTube rejects file:// pages)")
    batches, size = [{}], 0
    for f in files:
        b = (out / f).stat().st_size
        if batches[-1] and size + b > 64e6:
            batches.append({})
            size = 0
        batches[-1][f] = str((out / f).resolve())
        size += b
    saves = any("guide" in e for e in vids) or any(s.get("files") for s in data.get("subjects", []))
    caps = {**({"downloads": True} if saves else {}), **({"sample": {}} if "chat" in data else {})}
    print("publish: index.html with the files of batch 1; later batches go to the same artifact"
          + (f"; capabilities={json.dumps(caps)}" if caps else "")
          + (" (there the chat box asks Claude through each viewer's own claude.ai account)" if "chat" in data else ""))
    for i, b in enumerate(batches, 1):
        print(f"batch {i}: {json.dumps(b)}")


# ---------------------------------------------------------------- serve
def _find(name, folders):
    env = name.upper()
    if os.environ.get(env, "").strip():
        return os.environ[env].strip(), f"${env}"
    for f in (Path(d) / f".{name}" for d in folders):
        if f.is_file() and f.read_text().strip():
            return f.read_text().strip(), str(f)
    return None, None


def credentials(folders=()):
    """(key, workspace id, where the key came from), or Nones. Never print the key."""
    folders = [*(Path(f).resolve() for f in folders), Path.cwd(), Path.home()]
    key, where = _find("anthropic_api_key", folders)
    return key, _find("anthropic_workspace_id", folders)[0], where


def _validate(body):
    """The page's request: {system: str, messages: [{role, content}], alternating, starting and ending with user}."""
    system, messages = body["system"], body["messages"]
    if not isinstance(system, str) or len(system) > 400_000:
        raise ValueError("system must be text under 400k characters")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 41 or len(messages) % 2 == 0:
        raise ValueError("1 to 41 messages, the last one the user's")
    for i, m in enumerate(messages):
        if m.get("role") != ("assistant" if i % 2 else "user") or not isinstance(m.get("content"), str):
            raise ValueError("messages must alternate user/assistant text, starting with user")
        if len(m["content"]) > 20_000:
            raise ValueError("a message is over 20k characters")
    return system, [{"role": m["role"], "content": m["content"]} for m in messages]


class Handler(http.server.SimpleHTTPRequestHandler):
    ranges, no_store, quiet, kbps, chat = True, False, False, 0, None  # chat: (key, workspace id) when there is a key

    def log_message(self, *a):
        if not self.quiet:
            super().log_message(*a)

    def end_headers(self):
        if self.no_store:
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _reply(self, code, data, kind="application/json"):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_head(self):
        self._left = None
        path = self.translate_path(self.path)  # decoded, so %2e doesn't hide a dot
        if any(p.startswith(".") and p != "." for p in os.path.relpath(path, self.directory).split(os.sep)):
            return self.send_error(404)  # never serve dotfiles: an API key file must not leave this machine
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range", "")) if self.ranges else None
        if not m or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        a = int(m[1]) if m[1] else max(0, size - int(m[2] or 0))
        b = min(int(m[2]) if m[1] and m[2] else size - 1, size - 1)
        if a > b:
            return self.send_error(416)
        f = open(path, "rb")
        f.seek(a)
        self._left = b - a + 1
        self.send_response(206)
        for k, v in (("Content-Type", self.guess_type(path)), ("Content-Range", f"bytes {a}-{b}/{size}"),
                     ("Content-Length", str(self._left)), ("Accept-Ranges", "bytes")):
            self.send_header(k, v)
        self.end_headers()
        return f

    def list_directory(self, path):
        return self.send_error(404)

    def copyfile(self, src, dst):
        left = self._left
        while chunk := src.read(1 << 16 if left is None else min(1 << 16, left)):
            dst.write(chunk)
            left = left and left - len(chunk)
            if self.kbps:
                time.sleep(len(chunk) / (self.kbps * 1024))

    def do_GET(self):
        if self.path.split("?")[0] == "/api/chat":
            return self._reply(200, {"enabled": bool(self.chat), "model": MODEL})
        super().do_GET()

    def do_POST(self):
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        if self.path.split("?")[0] != "/api/chat":
            return self.send_error(404)
        if not self.chat:
            return self._reply(403, {"error": "chat is off: no Anthropic API key found"})
        if host.rpartition(":")[0] not in ("127.0.0.1", "localhost") or origin not in (None, f"http://{host}"):
            return self._reply(403, {"error": "not from this page"})  # another website must not spend the key
        n = int(self.headers.get("Content-Length") or 0)
        if n > 4_000_000:
            return self._reply(413, {"error": "request too large"})
        try:
            system, messages = _validate(json.loads(self.rfile.read(n)))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self._reply(400, {"error": f"bad request: {e}"})
        try:
            self._answer(system, messages)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the viewer pressed Stop or left mid-answer

    def _answer(self, system, messages):
        import anthropic
        key, ws = self.chat
        client = anthropic.Anthropic(api_key=key, default_headers={"anthropic-workspace-id": ws} if ws else None)
        started, err, note = False, None, ""

        def write(text):
            nonlocal started
            if not started:
                started = True
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
            self.wfile.write(text.encode())
            self.wfile.flush()

        try:
            with client.beta.messages.stream(
                model=MODEL,
                max_tokens=16000,  # its thinking counts too
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],  # the transcript
                messages=messages,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # a declined answer is retried on the model Anthropic recommends for it
            ) as stream:
                for text in stream.text_stream:
                    write(text)
                stop = stream.get_final_message().stop_reason
            note = {"refusal": "Claude declined to answer this one.",
                    "max_tokens": "The answer was cut off at its length limit."}.get(stop, "")
        except anthropic.AuthenticationError:
            err = "the API key was rejected"
        except anthropic.RateLimitError:
            err = "rate limited by the Anthropic API; try again in a minute"
        except anthropic.APIStatusError as e:
            err = f"Anthropic API error {e.status_code}: {e.message}"
        except anthropic.APIConnectionError:
            err = "couldn't reach the Anthropic API"
        if err and not started:
            return self._reply(502, {"error": err})
        if err or note:
            write(f"\n\n({note or f'The answer stopped: {err}.'})")


def server(folder="web", port=8000, chat=True, ranges=True, no_store=False, kbps=0, quiet=False):
    """The server behind serve(), not started. ranges=False, no_store and kbps imitate the claude.ai artifact file server
    (no seeking) and a slow connection, for testing the player."""
    folder = Path(folder).resolve()
    key, ws, where = credentials([folder, folder.parent]) if chat else (None, None, None)
    sdk = bool(importlib.util.find_spec("anthropic"))
    H = type("H", (Handler,), dict(ranges=ranges, no_store=no_store, quiet=quiet, kbps=kbps,
                                   chat=(key, ws) if key and sdk else None))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=str(folder)))
    state = ("off" if not chat else "off (no Anthropic API key found)" if not key
             else f"on ({MODEL}; key from {where}; workspace id {'set' if ws else 'not set'})" if sdk
             else "off (found a key, but the anthropic package is missing: pip install anthropic)")
    print(f"serving {folder} on http://127.0.0.1:{srv.server_port}; chat {state}", flush=True)
    return srv


def serve(folder="web", port=8000, **kw):
    """Serve a site on this machine only, seekable, with the chat box when there is a key. Ctrl-C stops it."""
    with server(folder, port, **kw) as srv:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass

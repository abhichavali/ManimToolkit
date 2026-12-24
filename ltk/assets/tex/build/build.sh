#!/bin/sh
# Rebuilds everything in the parent folder. Only needed to change the engine; nothing here runs at run time.
#   sh build.sh WORK_FOLDER PYTHON     PYTHON needs fonttools, skia-python, numpy, mini-racer. Uses the network. No node.
# After a change, bump VERSION in ltk/mathtex.py so cached layouts are made again.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$(dirname "$HERE"); mkdir -p "$1"; W=$(cd "$1" && pwd); PY=$2; export W
NM=$W/build/node_modules; MJ=$NM/mathjax-full/js; ARCH=${ESBUILD_ARCH:-darwin-arm64}
mkdir -p "$W/ams" "$W/lm" "$W/esb" "$NM/mathjax-full" "$NM/mhchemparser" "$W/build/src"
npm() { curl -sfL "https://registry.npmjs.org/$1" | tar xz -C "$2" --strip 1; }
npm mathjax-full/-/mathjax-full-3.2.2.tgz "$NM/mathjax-full"
npm mhchemparser/-/mhchemparser-4.2.1.tgz "$NM/mhchemparser"
npm "@esbuild/$ARCH/-/$ARCH-0.24.2.tgz" "$W/esb"
for f in cmr10 cmmi10 cmsy10 cmex10 cmbx10 cmmib10 cmbsy10 msam10 msbm10 eufm10 eufb10 cmss10 cmssbx10 cmssi10 cmtt10 cmti10 cmbxti10; do
  curl -sfL -o "$W/ams/$f.pfb" "https://mirrors.ctan.org/fonts/amsfonts/pfb/$f.pfb"; done
for f in lmroman10-regular lmroman10-bold lmroman10-italic lmroman10-bolditalic; do
  curl -sfL -o "$W/lm/$f.otf" "https://mirrors.ctan.org/fonts/lm/fonts/opentype/public/lm/$f.otf"; done
curl -sfL -o "$W/lm/latinmodern-math.otf" https://mirrors.ctan.org/fonts/lm-math/opentype/latinmodern-math.otf
cp "$HERE/engine.js" "$HERE/dump.js" "$W/build/src/"
cp -R "$MJ/output/svg/fonts/tex" "$W/build/orig-tex-fonts"
bundle() { (cd "$W/build" && "$W/esb/bin/esbuild" "$1" --bundle --platform=neutral --main-fields=main --format=iife --target=es2020 --log-level=warning "$2" "--outfile=$3"); }
bundle src/dump.js --minify "$W/build/dump.out.js"
"$PY" "$HERE/roman.py" "$W/lm" "$OUT"
"$PY" "$HERE/match.py"
"$PY" "$HERE/patch_mo.py" "$MJ/output/svg/Wrappers/mo.js"
"$PY" "$HERE/textdata.py" "$OUT" "$W/build/src/textdata.json"
"$PY" "$HERE/symbols.py" "$W/lm/latinmodern-math.otf" "$W/build/cm.json" "$OUT/symbols.json"
bundle src/engine.js --minify "$OUT/mathjax-ltk.min.js"

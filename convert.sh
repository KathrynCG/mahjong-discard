#!/bin/sh
id="$1"
out="mjai/$id.json"
[ -s "$out" ] && exit 0
/home/kathryn/mjai-reviewer/target/release/mjai-reviewer -t "$id" --no-review --mjai-out "$out" --no-open >/dev/null 2>&1 || echo "$id" >> failed.txt

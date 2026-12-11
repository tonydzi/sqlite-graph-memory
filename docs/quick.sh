#!/usr/bin/env bash
# Renders docs/quick.gif, the 15-second clip on the first screen of the README:
# one question, the note that answers it, and the line of that note. Real run.
#
#   pip install 'sqlite-graph-memory[lite]'            # sgm-index and sgm-ask on PATH
#   uvx --python 3.12 --from 'asciinema<3' asciinema rec --cols 100 --rows 14 -c 'bash docs/quick.sh' quick.cast
#   agg --idle-time-limit 2 --last-frame-duration 5 --font-size 18 --theme monokai quick.cast docs/quick.gif
#
# Not on screen: building the index (about a minute and a half on a laptop CPU, see
# docs/demo.gif for that step), and of the answer only the linked-memory list, ranks 1-3.
# Trimmed from the time: agg's idle-time limit skips the seconds the models take to load.
# The notes are the 202-note synthetic vault in bench/vault.
set -eo pipefail
for tool in sgm-index sgm-ask; do
  command -v "$tool" > /dev/null || { echo "$tool must be on PATH" >&2; exit 1; }
done
export TQDM_DISABLE=1 SGM_NO_STAR_PROMPT=1 TOKENIZERS_PARALLELISM=false
demo=$(mktemp -d)
cp -R "$(dirname "$0")/../bench/vault" "$demo/notes"
cd "$demo"
sgm-index ./notes > /dev/null 2>&1   # off screen, see the header

top3() {   # the linked-memory list, ranks 1-3; green on the note found through a link
  awk '/^--- ASSOCIATIVE/ { on = 1; next }
       on && /^ [1-3]\. / {
         sub(/<== \+graph/, "<== found through a link")
         if (/found through a link/) printf "\033[1;32m%s\033[0m\n", $0; else print }'
}

say() {   # print a command as if typed, then run it; $2 = optional display filter
  printf '\033[1;32m$\033[0m '
  for ((i = 0; i < ${#1}; i++)); do printf '%s' "${1:i:1}"; sleep 0.03; done
  echo; sleep 0.4
  eval "$1 ${2:+| $2}" 2>/dev/null   # model-loading warnings go to stderr
}

printf '\033[2J\033[H'   # clear the screen without needing a TERM (asciinema rec may start with none)
printf '\033[2m# 202 notes in ./notes. Ask a question in plain words:\033[0m\n'
sleep 1.2
say "sgm-ask --ab --rerank 'In which programming language is the tool behind Project Ouzel written?'" top3
sleep 1.5
echo
printf '\033[2m# the question never names it, and the note is one command away:\033[0m\n'
sleep 0.8
say "grep 'written in' notes/tool-lanternfish.md" "cut -d. -f1"
sleep 2

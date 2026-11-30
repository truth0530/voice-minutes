"""voice-minutes: local Korean meeting transcription + speaker separation for Apple Silicon.

Pipeline
  find    locate a macOS Voice Memos recording by time
  run     audio -> word-timestamped transcript (mlx-whisper) + speaker clusters (ECAPA)
          writes <workdir>/report.md so a human (or an agent) can name the clusters
  render  clusters + names -> cleaned transcript (HTML + Markdown)
          fillers folded into the previous turn as "(name: 네)", chit-chat ranges removed,
          misrecognitions fixed from a TSV, thousands separators added

Nothing leaves the machine: Whisper and the speaker model run locally.
"""
import argparse, datetime as dt, glob, html, json, os, re, subprocess, sys
from collections import Counter
from pathlib import Path

VOICE_MEMOS = Path.home() / "Library/Group Containers/group.com.apple.VoiceMemos.shared/Recordings"
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
WIN, HOP = 1.5, 0.5  # seconds, speaker-embedding window


# ---------------------------------------------------------------- helpers
def mmss(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def parse_time(s):
    parts = [float(x) for x in s.split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.strip() or 0)


# ---------------------------------------------------------------- find
def cmd_find(a):
    date = a.date or dt.date.today().strftime("%Y%m%d")
    date = date.replace("-", "")
    pat = str(VOICE_MEMOS / f"{date}*.m4a")
    hits = []
    for f in sorted(glob.glob(pat)):
        stamp = Path(f).name[9:15]  # "YYYYMMDD HHMMSS-..."
        if a.time and not stamp.startswith(a.time.replace(":", "")[:4]):
            continue
        hits.append((f, duration(f)))
    if not hits:
        sys.exit(f"no recording for {date} {a.time or ''} in {VOICE_MEMOS}")
    for f, d in hits:
        print(f"{mmss(d)}\t{f}")


# ---------------------------------------------------------------- run
def cmd_run(a):
    import numpy as np, soundfile as sf, torch, torchaudio
    wd = Path(a.out); wd.mkdir(parents=True, exist_ok=True)
    wav = wd / "audio.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.audio, "-ac", "1", "-ar", "16000", str(wav)],
                   check=True)
    # small playback copy for click-to-play in transcript.html
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", a.audio, "-vn", "-ac", "1", "-c:a", "aac",
                    "-b:a", "64k", str(wd / "audio.m4a")], check=True)

    words_json = wd / "words.json"
    if not words_json.exists() or a.force:
        import mlx_whisper
        print("transcribing ...", file=sys.stderr)
        r = mlx_whisper.transcribe(str(wav), path_or_hf_repo=a.model, language=a.lang,
                                   word_timestamps=True, condition_on_previous_text=False,
                                   hallucination_silence_threshold=2)
        json.dump(r, open(words_json, "w", encoding="utf-8"), ensure_ascii=False)

    print("speaker embeddings ...", file=sys.stderr)
    from speechbrain.inference.speaker import EncoderClassifier
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                         savedir=str(Path.home() / ".cache/voice-minutes/ecapa"))
    x, sr = sf.read(wav, dtype="float32")
    W, H = int(WIN * sr), int(HOP * sr)
    starts, embs, energy, pitch, batch = [], [], [], [], []

    def flush():
        if batch:
            e = enc.encode_batch(torch.from_numpy(np.stack(batch))).squeeze(1).cpu().numpy()
            embs.extend(e); batch.clear()

    for s in range(0, max(len(x) - W, 1), H):
        seg = x[s:s + W]
        starts.append(s / sr); energy.append(float(np.sqrt((seg ** 2).mean())))
        p = torchaudio.functional.detect_pitch_frequency(torch.from_numpy(seg).unsqueeze(0), sr).numpy().ravel()
        p = p[(p > 70) & (p < 350)]
        pitch.append(float(np.median(p)) if len(p) else 0.0)
        batch.append(seg)
        if len(batch) == 64:
            flush()
    flush()
    E = np.array(embs); E /= np.linalg.norm(E, axis=1, keepdims=True)
    energy = np.array(energy); pitch = np.array(pitch)

    from sklearn.cluster import AgglomerativeClustering
    voiced = energy > np.percentile(energy, 30)
    lab = np.full(len(starts), -1)
    lab[voiced] = AgglomerativeClustering(n_clusters=a.clusters, linkage="ward").fit_predict(E[voiced])
    np.savez(wd / "windows.npz", starts=np.array(starts), embs=E, energy=energy, pitch=pitch, labels=lab)
    write_report(wd, a.clusters)
    print(f"done. now read {wd / 'report.md'}, write names.json, then: voice-minutes render {wd}")


def write_report(wd, k):
    import numpy as np
    d = np.load(wd / "windows.npz"); st, lab, pitch = d["starts"], d["labels"], d["pitch"]
    segs = json.load(open(wd / "words.json", encoding="utf-8"))["segments"]
    total = st[-1] + WIN
    L = [f"# speaker clusters ({k})", "",
         "Name clusters in names.json, e.g. {\"0\": \"Kim\", \"1\": \"Lee\"}.",
         "Clusters left out are merged into the nearest named one.", "",
         "| cluster | speech | median pitch (Hz) |", "|---|---|---|"]
    for c in range(k):
        m = lab == c
        L.append(f"| {c} | {m.sum() * HOP / 60:.1f} min | {np.median(pitch[m][pitch[m] > 0]) if m.any() else 0:.0f} |")
    L += ["", "## per-minute timeline (windows per cluster)", "", "| min | " + " | ".join(f"c{c}" for c in range(k)) + " |",
          "|---" * (k + 1) + "|"]
    for mnt in range(int(total // 60) + 1):
        m = (st >= mnt * 60) & (st < mnt * 60 + 60)
        L.append(f"| {mnt:02d} | " + " | ".join(str(int((lab[m] == c).sum())) for c in range(k)) + " |")
    L += ["", "## sample lines per cluster", ""]
    centers = st + WIN / 2
    for c in range(k):
        L.append(f"### cluster {c}")
        picked = []
        for s in segs:
            if s["end"] - s["start"] < 2.5:
                continue
            m = (centers >= s["start"]) & (centers <= s["end"]) & (lab >= 0)
            if m.sum() and Counter(lab[m]).most_common(1)[0][0] == c and (lab[m] == c).mean() > 0.8:
                picked.append(f"- {mmss(s['start'])} {s['text'].strip()[:80]}")
        step = max(1, len(picked) // 8)
        L += picked[::step][:8] + [""]
    (wd / "report.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- render
FILLER = re.compile(r"^(네|예|응|아|어|음|맞아요|맞아|맞습니다|그렇죠|그렇습니다|감사합니다|좋아요|좋습니다|"
                    r"알겠습니다|적고 있어요|그럼요|오케이)")


SENT_END = re.compile(r"([.?!]|[요다죠까네지])$")


def load_fixes(path):
    fixes = []
    if not path:
        return fixes
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#") or "\t" not in line:
            continue
        src, dst = line.split("\t", 1)
        fixes.append((re.compile(src[3:]), dst) if src.startswith("re:") else (src, dst))
    return fixes


def apply_fixes(s, fixes, thousands=True):
    for src, dst in fixes:
        s = src.sub(dst, s) if hasattr(src, "sub") else s.replace(src, dst)
    if thousands:  # 9000대 -> 9,000대 ; leave years (2026년) and decimals alone
        s = re.sub(r"(?<![\d.,])(\d{4,})(?![\d.,년])", lambda m: f"{int(m.group(1)):,}", s)
    return s


def cmd_render(a):
    import numpy as np
    wd = Path(a.workdir)
    names = {int(k): v for k, v in json.load(open(a.names or wd / "names.json", encoding="utf-8")).items()}
    d = np.load(wd / "windows.npz"); st, E, lab = d["starts"], d["embs"], d["labels"].copy()
    # merge unnamed clusters into nearest named centroid
    cent = {c: E[lab == c].mean(0) for c in names if (lab == c).any()}
    for i in np.where((lab >= 0) & ~np.isin(lab, list(names)))[0]:
        lab[i] = max(cent, key=lambda c: E[i] @ cent[c])
    sm = lab.copy()  # majority smoothing over 5 windows
    for i in range(len(lab)):
        w = [x for x in lab[max(0, i - 2):i + 3] if x >= 0]
        if w:
            sm[i] = Counter(w).most_common(1)[0][0]
    centers = st + WIN / 2
    vi = np.where(sm >= 0)[0]

    def spk(t):
        return int(sm[vi[np.argmin(np.abs(centers[vi] - t))]])

    drops = [tuple(parse_time(x) for x in r.split("-")) for r in a.drop]
    fixes = load_fixes(a.fixes)

    def too_long(t):  # split monologues into readable chunks at sentence boundaries
        return t["e"] - t["s"] >= a.max_sec or len(t["t"]) >= a.max_chars

    # sentence-level vote; split a segment only when another speaker holds >= 1.5 s
    turns = []
    for seg in json.load(open(wd / "words.json", encoding="utf-8"))["segments"]:
        ws = [(w["start"], w["end"], w["word"], spk((w["start"] + w["end"]) / 2)) for w in seg.get("words", [])]
        ws = [w for w in ws if not any(lo <= w[0] < hi for lo, hi in drops)]
        if not ws:
            continue
        dur = Counter()
        for s, e, _, p in ws:
            dur[p] += e - s
        top = dur.most_common(1)[0][0]
        if dur[top] / (sum(dur.values()) or 1) >= 0.7:
            pieces = [(top, ws)]
        else:
            raw = []
            for w in ws:
                if raw and raw[-1][0] == w[3]:
                    raw[-1][1].append(w)
                else:
                    raw.append((w[3], [w]))
            pieces = []
            for p, xs in raw:
                if pieces and (xs[-1][1] - xs[0][0] < 1.5 or pieces[-1][0] == p):
                    pieces[-1][1].extend(xs)
                else:
                    pieces.append((p, xs))
        chunks = []  # cut long pieces at sentence ends (hard cut at 1.5x the limit)
        for p, xs in pieces:
            cur = []
            for x in xs:
                cur.append(x)
                txt = "".join(w[2] for w in cur)
                dur = cur[-1][1] - cur[0][0]
                over = dur >= a.max_sec or len(txt) >= a.max_chars
                hard = dur >= a.max_sec * 1.5 or len(txt) >= a.max_chars * 1.5
                if (over and SENT_END.search(x[2].strip())) or hard:
                    chunks.append((p, cur)); cur = []
            if cur:
                chunks.append((p, cur))
        for p, xs in chunks:
            txt = "".join(x[2] for x in xs)
            if (turns and turns[-1]["p"] == p and xs[0][0] - turns[-1]["e"] < 3
                    and not too_long({"s": turns[-1]["s"], "e": xs[-1][1], "t": turns[-1]["t"] + txt})):
                turns[-1]["t"] += txt; turns[-1]["e"] = xs[-1][1]
            else:
                turns.append({"p": p, "s": xs[0][0], "e": xs[-1][1], "t": txt})

    for t in turns:
        t["t"] = " ".join(t["t"].split())
        for junk in a.drop_text:
            t["t"] = t["t"].replace(junk, "").strip()
        t["t"] = apply_fixes(t["t"], fixes, not a.no_thousands)
    turns = [t for t in turns if t["t"]]

    def is_filler(t):
        core = re.sub(r"[\s.,?!~…]", "", t["t"])
        return len(core) <= 4 or (len(core) <= 12 and FILLER.match(t["t"]))

    out = []
    for t in turns:
        if out and is_filler(t):
            out[-1].setdefault("asides", []).append((names[t["p"]], t["t"].rstrip(".")))
        elif out and out[-1]["p"] == t["p"] and not out[-1].get("asides") \
                and not too_long({"s": out[-1]["s"], "e": t["e"], "t": out[-1]["t"] + t["t"]}):
            out[-1]["t"] += " " + t["t"]; out[-1]["e"] = t["e"]
        else:
            out.append(t)

    for i, t in enumerate(out):
        t["cont"] = i > 0 and out[i - 1]["p"] == t["p"]

    def aside(t):
        if not t.get("asides"):
            return ""
        who = "·".join(dict.fromkeys(n for n, _ in t["asides"]))
        return f" ({who}: {', '.join(x for _, x in t['asides'])})"

    stat = Counter()
    for t in out:
        stat[names[t["p"]]] += t["e"] - t["s"]
    summary = " · ".join(f"{k} {v / 60:.0f}분" for k, v in stat.most_common())
    title = a.title or "회의 전사문"
    json.dump([{**t, "speaker": names[t["p"]]} for t in out],
              open(wd / "transcript.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    md = [f"# {title}", "", f"발화량: {summary}", ""]
    md += [f"**{mmss(t['s'])} {names[t['p']]}** {t['t']}{aside(t)}\n" for t in out]
    (wd / "transcript.md").write_text("\n".join(md), encoding="utf-8")

    palette = ["#2b6cb0", "#c05621", "#b83280", "#2f855a", "#6b46c1", "#b7791f", "#2c7a7b", "#9b2c2c"]
    col = {n: palette[i % len(palette)] for i, n in enumerate(dict.fromkeys(names.values()))}
    rows = "".join(
        f"<tr data-s='{t['s']:.2f}' data-e='{t['e']:.2f}'><td class=t>{mmss(t['s'])}</td><td class='n{' c' * t['cont']}' style='color:{col[names[t['p']]]}'>{html.escape(names[t['p']])}</td>"
        f"<td>{html.escape(t['t'])}<span class=a>{html.escape(aside(t))}</span></td></tr>" for t in out)
    page = f"""<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#fff;--fg:#222;--mut:#888;--line:#eee}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1b1b1b;--fg:#ddd;--mut:#999;--line:#333}}}}
body{{background:var(--bg);color:var(--fg);font:16px/1.7 -apple-system,sans-serif;max-width:900px;margin:2em auto;padding:0 16px}}
td{{padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}}
.t{{color:var(--mut);font-variant-numeric:tabular-nums;white-space:nowrap}}
.n{{font-weight:600;white-space:nowrap}} .a{{color:var(--mut);font-size:.9em}}
tr[data-s]{{cursor:pointer}} tr[data-s]:hover{{background:var(--line)}}
tr.now{{background:rgba(255,200,0,.18)}}
.n.c{{opacity:.4}}
.bar{{position:sticky;top:0;background:var(--bg);padding:4px 0;z-index:1}}
audio{{height:32px;width:min(360px,100%);display:block}}
</style>
<h1>{html.escape(title)}</h1>
<p style="color:var(--mut)">자동 전사 + 로컬 화자 분리(추정) · 발화량: {html.escape(summary)} · 줄을 누르면 그 부분부터 재생</p>
<div class=bar><audio id=player controls preload=metadata src="{html.escape(a.audio_src)}"></audio></div>
<table>{rows}</table>
<script>
const p = document.getElementById('player'), rows = [...document.querySelectorAll('tr[data-s]')];
rows.forEach(r => r.addEventListener('click', () => {{ p.currentTime = +r.dataset.s; p.play(); }}));
let cur = null;
p.addEventListener('timeupdate', () => {{
  const t = p.currentTime, r = rows.find(r => t >= +r.dataset.s && t < +r.dataset.e + 1);
  if (r !== cur) {{ cur && cur.classList.remove('now'); cur = r; if (r) {{ r.classList.add('now');
    if (!p.paused) r.scrollIntoView({{block: 'nearest', behavior: 'smooth'}}); }} }}
}});
</script></html>"""
    (wd / "transcript.html").write_text(page, encoding="utf-8")
    print(f"{len(out)} turns; {summary}\n{wd / 'transcript.html'}")
    if a.open:
        subprocess.run(["open", str(wd / "transcript.html")])


# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(prog="voice-minutes", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("find", help="locate a Voice Memos recording")
    f.add_argument("--date", help="YYYY-MM-DD (default today)")
    f.add_argument("--time", help="HH:MM start time, e.g. 13:17")
    r = sub.add_parser("run", help="transcribe + cluster speakers")
    r.add_argument("audio"); r.add_argument("-o", "--out", required=True, help="work directory")
    r.add_argument("-k", "--clusters", type=int, default=5,
                   help="speaker clusters (use people + 1; the spare absorbs noise)")
    r.add_argument("--model", default=DEFAULT_MODEL); r.add_argument("--lang", default="ko")
    r.add_argument("--force", action="store_true", help="re-transcribe even if words.json exists")
    g = sub.add_parser("render", help="build the cleaned, speaker-labelled transcript")
    g.add_argument("workdir"); g.add_argument("--names", help="names.json (default <workdir>/names.json)")
    g.add_argument("--fixes", help="TSV of corrections: from<TAB>to, 're:' prefix for regex")
    g.add_argument("--drop", action="append", default=[], help="time range to delete, e.g. 10:00-10:45")
    g.add_argument("--drop-text", action="append", default=[], help="exact phrase to delete")
    g.add_argument("--no-thousands", action="store_true", help="do not add 1,000 separators")
    g.add_argument("--audio-src", default="audio.m4a",
                   help="audio path/URL the HTML player loads (default: audio.m4a next to the HTML)")
    g.add_argument("--max-sec", type=float, default=30, help="split one speaker's turn after this many seconds")
    g.add_argument("--max-chars", type=int, default=220, help="split one speaker's turn after this many characters")
    g.add_argument("--title");g.add_argument("--open", action="store_true", help="open HTML in browser")
    a = ap.parse_args()
    {"find": cmd_find, "run": cmd_run, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()

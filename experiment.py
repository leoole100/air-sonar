#!/usr/bin/env python3
"""The guided experiment that the phone page shows. serve_phone.py runs it; this file also controls it while it runs.
  experiment.py free [--count 60 --step 2]    loose recording: move, press, repeat, stop any time
  experiment.py scan [--length 60 --step 2]   start the ruler scan        experiment.py status
  experiment.py dataset                       handheld recording: sonar, motion, camera (record.html)
  experiment.py goto N    jump to step N       experiment.py note "text"   show a message on the phone"""
import argparse, io, json, sys, threading, time
from datetime import datetime
from pathlib import Path
import numpy as np
import sonar0d as s
ROOT = Path(__file__).resolve().parent; REC = ROOT/"recordings"; DIR = ROOT/"experiment"; PLAN, STATE = DIR/"plan.json", DIR/"state.json"; LOCK = threading.RLock()

def put(p, d): DIR.mkdir(exist_ok=True); t = p.with_suffix(".tmp"); t.write_text(json.dumps(d, indent=1)); t.replace(p)
def get(p, default): return json.loads(p.read_text()) if p.exists() else default
def save(st, **kw): st.update(kw, rev=st.get("rev", 0)+1); put(STATE, st)

def current():
    """What the phone shows now."""
    with LOCK:
        plan, st = get(PLAN, None), get(STATE, {"index": 0})
        if not plan: return dict(version="none", index=0, total=1, title="No experiment yet", text="It will appear here as soon as it is started on the computer.", end=True)
        i = st["index"]; d = dict(plan["steps"][i], index=i, total=len(plan["steps"]), version=f"{plan['id']}-{i}-{st.get('rev', 0)}", note=st.get("note", ""), bad=st.get("bad", False))
        if d.get("measure") is not None: d["measure"] = {**{k: v for k, v in plan["sound"].items() if k not in ("ir", "eq", "sep")}, "volume": st.get("volume", plan["sound"]["volume"]), "settle": 2, "pings": 8, **d["measure"]}
        d.pop("compute", None); d.pop("info", None); return d

def check(wav, snd):
    """Is this measurement usable? Returns (ok, message, volume factor)."""
    x = s.read(wav); hi = float(abs(x).max()); s.set_profile(snd)
    if hi > .97: return False, "Too loud. I have lowered the volume. Please measure again.", .5
    try: q, i = s.average(x)
    except SystemExit: return False, "I could not hear the chirps. I have raised the volume. Please measure again, and check that the phone's media volume is high.", 2.
    if i["pings"] < 6: return False, "Some chirps were lost. Please measure again without touching the phone.", 1.
    if hi < .03: return False, "Too quiet. I have raised the volume. Please measure again.", 2.
    return True, "", 1.

def advance(info, data):
    """The button was pressed on the phone, with a recording if the step asked for one."""
    with LOCK:
        plan, st, cur = get(PLAN, None), get(STATE, {"index": 0}), current()
        if not plan or info.get("version") != cur["version"] or cur.get("end"): return cur      # pressed twice, or I changed the step meanwhile
        step = plan["steps"][st["index"]]; snd = plan["sound"]
        if step.get("measure") is not None:
            if data[:4] != b"RIFF" or data[8:12] != b"WAVE": raise ValueError("not a WAV recording")
            meta = {"temp": 20, "source": "phone", **snd, "volume": cur["measure"]["volume"], "speaker": snd["side"], "result": [], "sound_processing": info.get("sound_processing"), **step["info"]}
            f = REC/(datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]+"-"+meta["label"]+".wav"); REC.mkdir(exist_ok=True); f.write_bytes(data)
            ok, msg, k = check(f, snd)
            if not ok: meta.update(mode="rejected", reason=msg)
            f.with_suffix(".json").write_text(json.dumps(meta, indent=1)); print(("ok      " if ok else "REPEAT  ")+f.name, msg, flush=True)
            if not ok: save(st, note=msg, bad=True, volume=min(1., max(.002, cur["measure"]["volume"]*k))); return current()
        nxt = plan["steps"][st["index"]+1] if st["index"]+1 < len(plan["steps"]) else None
        if nxt and nxt.get("compute"):
            try: compute(nxt["compute"])
            except (Exception, SystemExit) as e: print("picture failed:", repr(e), flush=True); save(st, index=st["index"]+1, note="The picture could not be calculated. The measurements are saved; tell Claude.", bad=True); return current()
        save(st, index=min(st["index"]+1, len(plan["steps"])-1), note="", bad=False); return current()

def compute(c):
    import scan
    G = scan.load(); scan.make(G[c["scan"]], G.get(c.get("empty")), c["name"], 1.2, c.get("offset", 0.))

def sound():
    """Settings found by the automatic tuning of the phone."""
    f = sorted(REC.glob("*auto-result.json")); d = json.loads(f[-1].read_text()) if f else {}; t = d.get("tuning", {})
    return dict(band=d.get("band", [2000, 10000]), eq=d.get("eq", "none"), ir=d.get("ir"), side=t.get("side", "both"), volume=t.get("vol", .3), sep=t.get("sep", .04))

def layout(length):
    sys.path.insert(0, str(ROOT/"sim")); from common import plt, BLUE, ORANGE, INK, MUTED
    f, a = plt.subplots(figsize=(6.4, 5.4)); L = length; R = lambda x, y, w, h, **k: a.add_patch(plt.Rectangle((x, y), w, h, **k))
    R(-72, 130, 212, 6, color="#8a8a8a"); R(-72, -30, 6, 160, color="#8a8a8a"); R(134, -30, 6, 160, color="#8a8a8a"); R(-66, -30, 200, 10, color="#a9d8c8"); R(0, -20, L, 4, color=ORANGE); R(0, -16, 7.5, 16, fc="#dfe8f3", ec=INK)
    for x, y, r in ((12, 38, 4), (50, 46, 4)): a.add_patch(plt.Circle((x, y), r, fc=BLUE))
    R(22, 62, 20, 3, color=BLUE)
    for x, y, t, h in ((34, 122, "plain side", "center"), (34, -25, "duvet, in front of the side with features", "center"), (18, 38, "A", "left"), (56, 46, "B", "left"), (32, 71, "book", "center"), (11, -8, "phone", "left"), (-3, -14, "0", "right"), (L+3, -14, f"{L:g}", "left"), (-33, 13, "65 cm", "center"), (97, 13, "70 cm", "center")): a.text(x, y, t, ha=h, va="center", color=INK, fontsize=12)
    for p, q in ((-66, 0), (L, 134)): a.annotate("", (p, 5), (q, 5), arrowprops=dict(arrowstyle="<->", color=MUTED))
    a.set(xlim=(-74, 142), ylim=(-32, 138), aspect="equal"); a.axis("off"); f.tight_layout(pad=.3); DIR.mkdir(exist_ok=True); f.savefig(DIR/"layout.png", dpi=150); plt.close(f)

def make_scan(length=60., step=2.):
    n = int(round(length/step))+1; k = datetime.now().strftime("%m%d%H%M%S"); snd = sound(); layout(length); pic = lambda name: f"picture?{name}"
    def stops(kind, sid): return [dict(title="Slide the phone to" if i else "Phone at the start of the ruler", big=f"{i*step:g} cm", text="Left edge of the phone on this mark, within 2 mm. Back end against the ruler. Then press and take your hand away.", button="Measure", measure={},
                                       info=dict(mode="scan", scan=sid, scene=kind, x=round(i*step/100, 4), stop=i, stops=n, label=f"scan-{sid}-{i:03d}")) for i in range(n)]
    o, e = k+"o", k+"e"
    st = [dict(title="A picture made of sound", text=f"You will slide the phone along a ruler. At {n} positions it chirps and listens. The computer then combines the echoes into a picture.\n\nYou need: a ruler or tape measure, two full bottles, a thick book and a duvet or thick blankets.\nIt takes about 10 minutes.", button="Start"),
          dict(title="Set up the space", text="Tape the ruler to the floor along the 2 m side, in the middle: about 65 to 70 cm free at both ends. Hang or pile a duvet right behind it, in front of the side with shelves or other features.\n\nBottle A: ruler 12, distance 38 cm\nBottle B: ruler 50, distance 46 cm\nBook, cover facing the phone: ruler 22 to 42, distance 62 cm\n\nDistances are from the front of the phone to the middle of the bottle or to the cover.", image="layout.png", alt="Plan of the space with ruler, phone, two bottles and a book"),
          dict(title="Place the phone", text="Lay it flat, screen up, the microphone end (charging port) towards the back wall and the other end against the ruler. Turn the media volume up as it was during the tuning.\n\nLeave the space while it measures, or always sit at exactly the same place, never between the phone and the objects."),
          dict(title="Sound check", text="Press the button, take your hand away and keep still. Allow the microphone if the phone asks.", button="Test the sound", measure={}, info=dict(mode="check", label="scan-check"))]
    st += stops("objects", o)+[dict(title="Your first sonar picture", text="Seen from above. Dark spots are strong echoes. Look for the fronts of the two bottles and the book.\n\nNext, the same scan without the objects makes the picture cleaner. You can also stop here.", image=pic(o), alt="Sonar picture seen from above", button="Continue without objects", compute=dict(scan=o, name=o, offset=.036)),
          dict(title="Remove the objects", text="Take away the bottles and the book. Leave the ruler exactly where it is.")]
    st += stops("empty", e)+[dict(title="The cleaner picture", text="The empty room is now subtracted. The experiment is finished. Tell Claude, and we will look at it together.", image=pic(o+"-clean"), alt="Sonar picture with the empty room subtracted", compute=dict(scan=o, empty=e, name=o+"-clean", offset=.036), end=True)]
    with LOCK: put(PLAN, dict(id=k, sound=snd, steps=st)); put(STATE, dict(index=0, rev=0))
    return st

def make_free(count=60, step=2.):
    """Measurements at roughly even steps; the exact positions are worked out later from the echoes."""
    k = datetime.now().strftime("%m%d%H%M%S"); snd = sound(); sid = k+"o"
    st = [dict(title="Record a few positions", text=f"Lay the phone on the floor, microphone end towards the objects. After each measurement, slide it about {step:g} cm to the right, in a straight line and without turning it.\n\nRough steps are fine. Do not move the objects. Stop whenever you like; 20 to 30 positions are good.", button="Start")]
    st += [dict(title="Position", big=str(i+1), text="Press, then take your hand away." if i == 0 else f"Slide about {step:g} cm to the right, then press.\nStop whenever you like: everything is saved.", button="Measure", measure=dict(settle=1),
                info=dict(mode="scan", scan=sid, scene="free", x=round(i*step/100, 4), x_exact=False, stop=i, stops=count, label=f"free-scan-{sid}-{i:03d}")) for i in range(count)]
    st += [dict(title="That is plenty", text="Everything is saved on the computer. Tell Claude that you are done.", end=True)]
    with LOCK: put(PLAN, dict(id=k, sound=snd, steps=st)); put(STATE, dict(index=0, rev=0))

def dataset_config():
    """Settings for record.html: the tuned band and speaker, but one long chirp per ping because nothing can be averaged while moving."""
    snd = sound(); st = get(DIR/"dataset.json", {}); return {**snd, "volume": st.get("volume", get(STATE, {}).get("volume", snd["volume"])), "pulse": .02, "gap": .1, "channels": 2, "fps": 8, "width": 1280, "max_seconds": 120, "temp": 20}
def dataset_quieter(id):
    with LOCK:
        st = get(DIR/"dataset.json", {})
        if st.get("lowered_for") != id: put(DIR/"dataset.json", dict(volume=max(.002, dataset_config()["volume"]*.5), lowered_for=id))
def make_dataset():
    with LOCK:
        old, st = get(PLAN, None), get(STATE, {"index": 0})
        if old: put(DIR/f"plan-{old['id']}.json", old); put(DIR/f"state-{old['id']}.json", st)
        if not (DIR/"dataset.json").exists(): put(DIR/"dataset.json", dict(volume=dataset_config()["volume"]))
        put(PLAN, dict(id=datetime.now().strftime("%m%d%H%M%S"), sound=sound(), steps=[dict(title="Record a walk", text="The phone records sonar, motion and camera pictures together while you move it slowly by hand.\n\nIt takes about one minute.", button="Open", page="record.html")])); put(STATE, dict(index=0, rev=0))

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); c = a.add_subparsers(dest="cmd", required=True); p = c.add_parser("scan"); p.add_argument("--length", type=float, default=60); p.add_argument("--step", type=float, default=2)
    p = c.add_parser("free"); p.add_argument("--count", type=int, default=60); p.add_argument("--step", type=float, default=2)
    c.add_parser("dataset"); c.add_parser("status"); c.add_parser("goto").add_argument("n", type=int); c.add_parser("note").add_argument("text"); a = a.parse_args()
    if a.cmd == "scan": make_scan(a.length, a.step)
    if a.cmd == "free": make_free(a.count, a.step)
    if a.cmd == "dataset": make_dataset()
    st = get(STATE, {"index": 0})
    if a.cmd == "goto": save(st, index=max(0, min(a.n-1, len(get(PLAN, {"steps": [0]})["steps"])-1)), note="", bad=False)
    if a.cmd == "note": save(st, note=a.text, bad=False)
    d = current(); print(f"step {d['index']+1} of {d['total']}: {d['title']} {d.get('big', '')} {d.get('note', '')}")

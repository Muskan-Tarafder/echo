"""Build the placeholder sample scenes for the website.

Audio here is synthetic stand-in sound (tones shaped like speech), not real
speech. Replace the files in web/public/samples/ with real recordings later;
the scene JSON only needs the same timings.

Run: python scripts/make_demo_assets.py
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import yaml  # noqa: E402
from demo_voice import speak  # noqa: E402
from scipy import signal as sps  # noqa: E402

from echo.scene.schema import Scene  # noqa: E402

SR = 16000
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "web" / "public"


def noise(rng, n, lo, hi, level):
    sos = sps.butter(3, [lo, hi], btype="band", fs=SR, output="sos")
    x = sps.sosfilt(sos, rng.standard_normal(n))
    return x / (np.abs(x).max() + 1e-9) * level


def background(rng, kind, n):
    t = np.arange(n) / SR
    if kind == "office":
        hum = 0.03 * np.sin(2 * np.pi * 50 * t) + 0.018 * np.sin(2 * np.pi * 100 * t)
        return hum + noise(rng, n, 100, 2500, 0.02)
    if kind == "hiss":
        return noise(rng, n, 1500, 7000, 0.035)
    if kind == "traffic":
        rumble = noise(rng, n, 40, 400, 0.12) * (1 + 0.4 * np.sin(2 * np.pi * 0.3 * t))
        return rumble + noise(rng, n, 400, 3000, 0.04)
    if kind == "crowd":
        return noise(rng, n, 200, 3500, 0.07) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return np.zeros(n)


def overlay(rng, cls, n):
    t = np.arange(n) / SR
    if cls == "siren":
        sweep = 1000 + 400 * np.sin(2 * np.pi * 0.6 * t)
        return 0.16 * np.sin(2 * np.pi * np.cumsum(sweep) / SR)
    if cls == "glass_breaking":
        return noise(rng, n, 2500, 7500, 0.5) * np.exp(-t * 6)
    if cls == "horn":
        return 0.14 * (np.sin(2 * np.pi * 410 * t) + np.sin(2 * np.pi * 520 * t))
    if cls == "vehicle_engine":
        return noise(rng, n, 60, 300, 0.12) * (1 + 0.5 * np.sin(2 * np.pi * 9 * t))
    return np.zeros(n)


def telephone(x):
    sos = sps.butter(4, [300, 3400], btype="band", fs=SR, output="sos")
    y = sps.sosfilt(sos, x)
    y = np.round(y * 40) / 40
    return y


def build_audio(spec, pieces, seed):
    rng = np.random.default_rng(seed)
    n = int(spec["dur"] * SR)
    mix = np.zeros(n)
    for t0, t1, kind in spec["bg"]:
        a, b = int(t0 * SR), min(n, int(t1 * SR))
        mix[a:b] += background(rng, kind, b - a)
    for t0, t1, cls in spec.get("overlays", []):
        a, b = int(t0 * SR), min(n, int(t1 * SR))
        mix[a:b] += overlay(rng, cls, b - a)
    for seg_, piece in zip(spec["segs"], pieces, strict=True):
        a = int(seg_["t"][0] * SR)
        b = min(n, a + len(piece))
        mix[a:b] += piece[: b - a]
    if spec.get("phone"):
        mix = telephone(mix) + noise(rng, n, 300, 3400, 0.01)
    return np.clip(mix / max(1.0, np.abs(mix).max() / 0.9), -1, 1)


def retime(item, pieces):
    """Move everything onto the real length of each spoken line."""
    spec = item["spec"]
    segs = spec["segs"]
    old, new = [0.0], [0.0]
    cursor = 0.0
    prev_end = 0.0
    for seg_, piece in zip(segs, pieces, strict=True):
        start = cursor + (seg_["t"][0] - prev_end if prev_end else seg_["t"][0])
        end = start + len(piece) / SR
        old += [seg_["t"][0], seg_["t"][1]]
        new += [start, end]
        cursor, prev_end = end, seg_["t"][1]
    old.append(spec["dur"])
    new.append(cursor + max(0.6, spec["dur"] - prev_end))
    # a stretched line can overlap the next one's old boundary: keep knots increasing
    for i in range(1, len(old)):
        old[i] = max(old[i], old[i - 1] + 1e-3)
        new[i] = max(new[i], new[i - 1] + 1e-3)

    def w(t):
        return round(float(np.interp(t, old, new)), 2)

    out = copy.deepcopy(item)
    sp = out["spec"]
    sp["dur"] = w(spec["dur"])
    sp["bg"] = [(w(a), w(b), k) for a, b, k in spec["bg"]]
    sp["overlays"] = [(w(a), w(b), c) for a, b, c in spec.get("overlays", [])]
    for seg_, piece, start in zip(sp["segs"], pieces, new[1:-1:2], strict=True):
        seg_["t"] = (round(start, 2), round(start + len(piece) / SR, 2))
    out["alerts"] = [{**a, "t": (w(a["t"][0]), w(a["t"][1]))} for a in item["alerts"]]
    out["events"] = [(w(a), w(b), c) for a, b, c in item.get("events", [])]
    return out


def seg(t0, t1, voice, lang, text, emotion="neutral", spoof=0.04, sim=0.86, ev=None):
    return dict(
        t=(t0, t1), voice=voice, lang=lang, text=text, emotion=emotion,
        spoof=spoof, sim=sim, events=ev or [],
    )  # fmt: skip


def alert(aid, kind, t, score, segs, signals, rationale):
    return dict(
        id=aid, type=kind, t=t, score=score, segs=segs, signals=signals,
        rationale=rationale,
    )  # fmt: skip


LAB_BG = [(0, 20.5, "office")]
LAB_SEGS = [
    seg(0.4, 4.0, "A", "en", "Please confirm the amount you would like to transfer."),
    seg(4.4, 8.6, "B", "hi-en", "मैं पाँच हज़ार रुपये transfer करना चाहता हूँ।"),
    seg(9.0, 13.0, "A", "hi", "ठीक है, खाता नंबर बताइए।"),
    seg(
        13.4, 18.0, "B", "hi-en", "जी, मैं office में हूँ, account number 5523 0091 है।"
    ),
    seg(18.4, 20.5, "A", "en", "Done. Thank you."),
]


def lab_variant(kind):
    segs = [dict(s) for s in LAB_SEGS]
    spec = dict(dur=21.0, bg=list(LAB_BG), segs=segs)
    alerts = []
    if kind == "clone":
        segs[3].update(voice="B_clone", spoof=0.92, sim=0.47)
        alerts = [alert(
            "a1", "deepfake", (13.4, 18.0), 0.88, [3],
            {"spoof_score": 0.92, "speaker_sim": 0.47},
            "Speaker 2's last turn sounds synthetic: the voice stops varying "
            "naturally and no longer matches the same speaker's earlier turn "
            "(similarity 0.47).",
        )]  # fmt: skip
    if kind == "splice":
        spec["bg"] = [(0, 13.4, "office"), (13.4, 21, "hiss")]
        alerts = [alert(
            "a1", "splice", (13.1, 13.7), 0.76, [2, 3],
            {"noise_floor_jump": 0.81, "spectral_shift": 0.64},
            "The background noise changes abruptly at {a1} seconds, from room "
            "hum to flat hiss, as if this turn were recorded somewhere else.",
        )]  # fmt: skip
    if kind == "env":
        spec["bg"] = [(0, 4.4, "office"), (4.4, 21, "traffic")]
        spec["overlays"] = [(14.0, 15.2, "horn")]
        alerts = [alert(
            "a1", "env_mismatch", (4.4, 18.0), 0.71, [1, 3],
            {"text_claim": 0.9, "acoustic_outdoor": 0.66},
            "Speaker 2 says they are in an office, but the background is "
            "steady road traffic with a horn.",
        )]  # fmt: skip
    return spec, alerts


SCENES = []


def scene(**kw):
    SCENES.append(kw)


scene(
    id="branch", group="sample", title="Branch statement request",
    blurb="Two people switch between Hindi and English. Nothing suspicious.",
    spec=dict(dur=28.8, bg=[(0, 28.8, "office")], segs=[
        seg(0.4, 3.6, "A", "en", "Good afternoon, thanks for calling the branch. How can I help?"),
        seg(4.0, 8.2, "B", "hi-en", "नमस्ते, मुझे अपने account का statement चाहिए, last three months का।"),
        seg(8.6, 12.4, "A", "hi", "ज़रूर, मैं आपका खाता नंबर देख लेती हूँ। क्या आप बता सकते हैं?"),
        seg(12.8, 16.5, "B", "hi-en", "हाँ, ending 4471 है, and the registered mobile number भी वही है।", sim=0.71),
        seg(17.0, 21.8, "A", "hi-en", "ठीक है, मैं statement आपके email पर भेज देती हूँ, आधे घंटे में मिल जाएगा।"),
        seg(22.2, 25.6, "B", "en", "Perfect, thank you so much.", "happy"),
        seg(26.0, 28.2, "A", "en", "Have a good day."),
    ]),
    alerts=[alert(
        "a1", "speaker_inconsistency", (12.8, 16.5), 0.41, [3],
        {"speaker_sim": 0.71},
        "Speaker 2's voice match dips in this turn (0.71 against about 0.86 "
        "elsewhere). It is most likely a change in microphone distance.",
    )],
    qa=[
        ("Which languages are spoken?", "Hindi and English, and the customer mixes both within a single sentence in two turns.", [1, 3]),
        ("What does the customer ask for?", "A statement for the last three months of their account.", [1]),
        ("Is anything suspicious?", "Nothing serious. One low-confidence note about a small voice shift in the customer's third turn.", [3]),
    ],
)  # fmt: skip

scene(
    id="loan", group="sample", title="Loan verification call",
    blurb="The caller's voice is replaced by a clone halfway through.",
    spec=dict(dur=29.6, bg=[(0, 29.6, "office")], segs=[
        seg(0.4, 4.0, "A", "en", "Hello Mr. Rao, I'm calling to confirm your loan application."),
        seg(4.4, 8.0, "B", "hi-en", "हाँ जी, मैंने कल apply किया था, home loan के लिए।"),
        seg(8.4, 12.6, "A", "hi-en", "आपकी income details verify करनी हैं, क्या आप OTP share कर सकते हैं?"),
        seg(13.0, 17.4, "B_clone", "hi-en", "हाँ, OTP है 4 8 2 9 1 7, आप तुरंत process कर दीजिए।", "neutral", 0.93, 0.49),
        seg(17.8, 21.8, "A", "en", "Thank you. Can you also confirm your date of birth?"),
        seg(22.2, 26.4, "B_clone", "hi", "जी, 14 मार्च 1984, और मुझे आज ही approval चाहिए।", "neutral", 0.89, 0.52),
        seg(26.8, 29.0, "A", "en", "Noted. We'll update you shortly."),
    ]),
    alerts=[alert(
        "a1", "deepfake", (13.0, 26.4), 0.91, [3, 5],
        {"spoof_score": 0.93, "speaker_sim": 0.49},
        "From {a1} seconds the caller's voice looks synthetic (score 0.93) and "
        "no longer matches how the same person sounded earlier (similarity "
        "0.49). The synthetic stretch is where the OTP and date of birth are given.",
    )],
    qa=[
        ("Who sounds fake?", "Speaker 2, from {a1} seconds onward. Their first turn is genuine; the later two are flagged.", [3, 5]),
        ("What was said while the voice was flagged?", "The speaker read out a one-time password and a date of birth, and asked for same-day approval.", [3, 5]),
        ("How sure is Echo?", "The alert score is 0.91, with a synthetic-voice score of 0.93 on the first flagged turn.", [3]),
    ],
)  # fmt: skip

scene(
    id="statement", group="sample", title="Recorded statement",
    blurb="One turn was cut in from another recording.",
    spec=dict(dur=24.4, bg=[(0, 13.6, "office"), (13.6, 18.3, "hiss"), (18.3, 24.4, "office")], segs=[
        seg(0.5, 5.2, "B", "en", "I was at the warehouse until about six, then I drove straight home."),
        seg(5.6, 10.0, "B", "hi-en", "रास्ते में traffic बहुत था, so I reached around seven thirty।"),
        seg(10.4, 13.6, "B", "hi", "मैंने किसी को फोन नहीं किया था।"),
        seg(13.6, 18.3, "B", "hi-en", "हाँ, मैंने उसे बुलाया था, घर पर मिलने के लिए।"),
        seg(18.6, 23.8, "B", "en", "That is everything I remember about that evening."),
    ]),
    alerts=[
        alert("a1", "splice", (13.3, 13.9), 0.78, [2, 3],
              {"noise_floor_jump": 0.81, "spectral_shift": 0.66},
              "The room noise changes abruptly at {a1} seconds: the low hum "
              "disappears and a flat hiss takes over. The next sentence also "
              "contradicts the one before it."),
        alert("a2", "splice", (18.0, 18.6), 0.64, [3, 4],
              {"noise_floor_jump": 0.62, "spectral_shift": 0.55},
              "The original room hum returns at {a2} seconds, which is where "
              "the inserted section ends."),
    ],
    qa=[
        ("Was the recording edited?", "Yes. Two seams were found, at {a1} and {a2} seconds, and the section between them has a different background.", [2, 3, 4]),
        ("What is in the edited section?", "A single turn in which the speaker says they did call someone, which contradicts what they said in the previous turn.", [3]),
    ],
)  # fmt: skip

scene(
    id="courier", group="sample", title="Courier delivery check",
    blurb="The courier says they are indoors. The audio says otherwise.",
    spec=dict(dur=23.4, bg=[(0, 4.4, "office"), (4.4, 19.2, "traffic"), (19.2, 23.4, "office")],
              overlays=[(6.0, 7.2, "horn"), (15.0, 19.0, "vehicle_engine")], segs=[
        seg(0.4, 4.2, "A", "hi-en", "आप अभी कहाँ हैं? delivery address पर पहुँचे?"),
        seg(4.6, 9.4, "B", "hi-en", "जी सर, मैं अभी office के अंदर हूँ, पैकेट receive कर लिया है।", ev=["traffic", "horn"]),
        seg(9.8, 13.8, "A", "hi", "ठीक है, तो signature की photo भेज दीजिए।"),
        seg(14.2, 19.0, "B", "hi-en", "हाँ, भेज रहा हूँ, बस एक minute, network कमज़ोर है।", ev=["vehicle_engine", "traffic"]),
        seg(19.4, 22.8, "A", "en", "Okay, send it within five minutes."),
    ]),
    events=[(4.4, 19.2, "traffic"), (6.0, 7.2, "horn"), (15.0, 19.0, "vehicle_engine")],
    alerts=[alert(
        "a1", "env_mismatch", (4.6, 19.0), 0.74, [1, 3],
        {"text_claim": 0.9, "acoustic_outdoor": 0.68},
        "The courier says they are inside an office, but their side has steady "
        "road traffic, a horn and an engine running.",
    )],
    qa=[
        ("Where is the courier really?", "Probably outdoors or in a vehicle on a road: traffic, a horn and an engine are audible while they speak.", [1, 3]),
        ("What did they claim?", "That they were inside an office and had already received the parcel.", [1]),
    ],
)  # fmt: skip

scene(
    id="street", group="sample", title="Street emergency call",
    blurb="Breaking glass, a siren and a caller under stress.",
    spec=dict(dur=21.6, bg=[(0, 21.6, "crowd")],
              overlays=[(5.0, 6.4, "glass_breaking"), (12.0, 21.0, "siren")], segs=[
        seg(0.5, 3.9, "B", "en", "Hello, hello, I need to report something right now!", "fear"),
        seg(4.3, 8.8, "B", "hi", "यहाँ बहुत भीड़ है, किसी ने दुकान का शीशा तोड़ दिया है।", "fear", ev=["crowd", "glass_breaking"]),
        seg(9.2, 12.0, "A", "hi-en", "आप कहाँ हैं? location बताइए।"),
        seg(12.4, 17.2, "B", "hi-en", "मार्केट रोड, bus stop के पास, सायरन भी बज रहा है।", "fear", ev=["siren", "crowd"]),
        seg(17.6, 21.0, "A", "en", "Help is on the way. Stay on the line."),
    ]),
    events=[(0, 21.6, "crowd"), (5.0, 6.4, "glass_breaking"), (12.0, 21.0, "siren")],
    alerts=[alert(
        "a1", "stress", (0.5, 8.8), 0.62, [0, 1],
        {"stress": 0.62, "pitch_rise": 0.58},
        "The caller's voice is high and fast through the first two turns, "
        "and breaking glass is heard in the same stretch.",
    )],
    qa=[
        ("What happened?", "The caller reports a crowded area where someone broke a shop window, near a bus stop on Market Road.", [1, 3]),
        ("Which sounds are in the background?", "A crowd throughout, breaking glass early on, and a siren in the second half.", [1, 3]),
    ],
)  # fmt: skip

scene(
    id="phoneline", group="sample", title="Poor phone line",
    blurb="Heavy compression makes a real voice look slightly suspicious.",
    spec=dict(dur=20.0, bg=[(0, 20.0, "hiss")], phone=True, segs=[
        seg(0.4, 3.8, "A", "hi", "हेलो, क्या आप सुन पा रहे हैं?"),
        seg(4.2, 8.0, "B", "hi", "हाँ, आवाज़ थोड़ी कट रही है।"),
        seg(8.4, 12.9, "A", "hi-en", "मैं आपकी booking confirm कर रही हूँ, tomorrow सुबह दस बजे।"),
        seg(13.3, 17.1, "B", "hi-en", "ठीक है, thank you, मैं time पर पहुँच जाऊँगा।", spoof=0.56, sim=0.78),
        seg(17.5, 19.5, "A", "hi", "धन्यवाद।"),
    ]),
    alerts=[alert(
        "a1", "deepfake", (13.3, 17.1), 0.56, [3],
        {"spoof_score": 0.56, "speaker_sim": 0.78},
        "Borderline. The line is heavily compressed, and compression can "
        "look like synthetic speech. It only shows under the defence and government profiles.",
    )],
    qa=[
        ("Is this call trustworthy?", "Very likely yes. One turn scored 0.56 for synthetic speech, which is borderline and probably caused by the poor line.", [3]),
    ],
)  # fmt: skip

for kind, title, blurb in [
    ("clone", "Cloned voice", "The customer's account-number turn is a voice clone."),
    ("splice", "Spliced turn", "The account-number turn is cut in from elsewhere."),
    (
        "env",
        "Swapped background",
        "The caller's background is replaced with road noise.",
    ),
]:
    spec, alerts = lab_variant(kind)
    scene(id=f"lab_{kind}", group="lab", title=title, blurb=blurb, spec=spec,
          alerts=alerts, qa=[])  # fmt: skip

scene(
    id="lab_clean", group="lab", title="Original",
    blurb="Untouched call.", spec=dict(dur=21.0, bg=list(LAB_BG), segs=[dict(s) for s in LAB_SEGS]),
    alerts=[], qa=[],
)  # fmt: skip


def spectrogram_png(audio, alert_t, path):
    f, t, s = sps.spectrogram(audio, SR, nperseg=512, noverlap=384)
    fig, ax = plt.subplots(figsize=(7, 2.2), dpi=110, facecolor="#13211f")
    ax.set_facecolor("#13211f")
    ax.tick_params(colors="#b3c6bf")
    for spine in ax.spines.values():
        spine.set_color("#3a504a")
    ax.pcolormesh(t, f / 1000, 10 * np.log10(s + 1e-10), shading="auto", cmap="magma")
    ax.axvspan(alert_t[0], alert_t[1], facecolor="none", edgecolor="#ffffff", lw=1.6)
    ax.set_xlabel("seconds", color="#b3c6bf")
    ax.set_ylabel("kHz", color="#b3c6bf")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    (OUT / "spectrograms").mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    profiles = {}
    for name in ("defence", "government", "enterprise"):
        raw = yaml.safe_load(
            (ROOT / "configs" / "profiles" / f"{name}.yaml").read_text()
        )
        profiles[name] = raw["thresholds"]
    entries = []
    for index, item in enumerate(SCENES):
        pieces = [
            speak(g["text"], g["voice"], g["emotion"]) for g in item["spec"]["segs"]
        ]
        item = retime(item, pieces)
        spec = item["spec"]
        stamp = {
            "{"
            + a["id"]
            + "}": f"{sum(a['t']) / 2 if a['type'] == 'splice' else a['t'][0]:.1f}"
            for a in item["alerts"]
        }

        def fill(text, stamp=stamp):
            for key, val in stamp.items():
                text = text.replace(key, val)
            return text

        audio = build_audio(spec, pieces, seed=100 + index)
        wav = OUT / "samples" / f"{item['id']}.wav"
        mp3 = wav.with_suffix(".mp3")
        sf.write(wav, audio, SR)
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav),
                "-b:a",
                "48k",
                str(mp3),
            ],
            check=True,
        )
        wav.unlink()
        bins = 360
        step = len(audio) // bins
        peaks = [
            round(float(np.abs(audio[i * step : (i + 1) * step]).max()), 3)
            for i in range(bins)
        ]
        segments, voices = [], {}
        for s in spec["segs"]:
            who = voices.setdefault(s["voice"].split("_")[0], f"SPK_{len(voices)}")
            segments.append(dict(
                t=s["t"], speaker=who, lang=s["lang"], text=s["text"],
                emotion=s["emotion"], events=s["events"],
                spoof_score=s["spoof"], speaker_sim=s["sim"],
            ))  # fmt: skip
        alerts = []
        for a in item["alerts"]:
            image = None
            if a["type"] in ("deepfake", "env_mismatch", "splice"):
                image = f"/spectrograms/{item['id']}_{a['id']}.png"
                spectrogram_png(audio, a["t"], OUT / image.lstrip("/"))
            alerts.append(dict(
                id=a["id"], type=a["type"], t=a["t"], score=a["score"],
                evidence=dict(segments=a["segs"], signals=a["signals"], saliency=image),
                rationale=fill(a["rationale"]),
            ))  # fmt: skip
        scene_obj = Scene.model_validate(
            dict(clip_id=item["id"], segments=segments, alerts=alerts, latency_ms=None)
        )
        events = [dict(t=[a, b], cls=c) for a, b, c in item.get("events", [])]
        entries.append(dict(
            id=item["id"], group=item["group"], title=item["title"],
            attack=item["id"] in ("loan", "statement", "courier")
            or item["id"] in ("lab_clone", "lab_splice", "lab_env"),
            blurb=item["blurb"], audio=f"/samples/{item['id']}.mp3",
            duration=round(len(audio) / SR, 2), peaks=peaks, events=events,
            scene=json.loads(scene_obj.model_dump_json()),
            qa=[dict(q=q, a=fill(a), cites=c) for q, a, c in item["qa"]],
        ))  # fmt: skip
        print("built", item["id"])
    (OUT / "data" / "scenes.json").write_text(
        json.dumps(dict(profiles=profiles, scenes=entries), ensure_ascii=False)
    )


if __name__ == "__main__":
    main()

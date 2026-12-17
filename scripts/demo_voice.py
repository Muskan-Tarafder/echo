"""Speech for the demo scenes, made with the voices that ship with macOS.

Hindi and Hinglish lines are spoken by the Hindi voice (Lekha). English words are
written in Devanagari first so they come out with an Indian accent. The second
speaker is the same voice lowered in pitch. The "clone" effect smears the phase of
the second speaker's voice so it sounds slightly synthetic.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from scipy import signal as sps

SR = 16000
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

WORDS = {
    "a": "ए", "about": "अबाउट", "account": "अकाउंट", "address": "एड्रेस",
    "afternoon": "आफ्टरनून", "also": "ऑलसो", "amount": "अमाउंट", "and": "एंड",
    "application": "एप्लिकेशन", "apply": "अप्लाई", "approval": "अप्रूवल",
    "around": "अराउंड", "at": "एट", "birth": "बर्थ", "booking": "बुकिंग",
    "branch": "ब्रांच", "bus": "बस", "calling": "कॉलिंग", "can": "कैन",
    "confirm": "कन्फर्म", "date": "डेट", "day": "डे", "delivery": "डिलीवरी",
    "details": "डिटेल्स", "done": "डन", "drove": "ड्रोव", "email": "ईमेल",
    "ending": "एंडिंग", "evening": "ईवनिंग", "everything": "एवरीथिंग",
    "five": "फाइव", "for": "फॉर", "good": "गुड", "have": "हैव", "hello": "हेलो",
    "help": "हेल्प", "home": "होम", "how": "हाउ", "i": "आई", "i'm": "आई एम",
    "income": "इनकम", "is": "इज़", "it": "इट", "last": "लास्ट", "like": "लाइक",
    "line": "लाइन", "loan": "लोन", "location": "लोकेशन", "minute": "मिनट",
    "minutes": "मिनट्स", "mobile": "मोबाइल", "months": "मंथ्स", "mr": "मिस्टर",
    "much": "मच", "need": "नीड", "network": "नेटवर्क", "noted": "नोटेड",
    "now": "नाउ", "number": "नंबर", "of": "ऑफ", "office": "ऑफिस", "okay": "ओके",
    "on": "ऑन", "otp": "ओ टी पी", "perfect": "परफेक्ट", "photo": "फोटो",
    "please": "प्लीज़", "process": "प्रोसेस", "rao": "राव", "reached": "रीच्ड",
    "receive": "रिसीव", "registered": "रजिस्टर्ड", "remember": "रिमेम्बर",
    "report": "रिपोर्ट", "right": "राइट", "send": "सेंड", "seven": "सेवन",
    "share": "शेयर", "shortly": "शॉर्टली", "signature": "सिग्नेचर", "six": "सिक्स",
    "so": "सो", "something": "समथिंग", "statement": "स्टेटमेंट", "stay": "स्टे",
    "stop": "स्टॉप", "straight": "स्ट्रेट", "thank": "थैंक", "thanks": "थैंक्स",
    "that": "दैट", "the": "द", "then": "देन", "thirty": "थर्टी", "three": "थ्री",
    "time": "टाइम", "to": "टू", "tomorrow": "टुमॉरो", "traffic": "ट्रैफिक",
    "transfer": "ट्रांसफर", "until": "अनटिल", "update": "अपडेट", "verify": "वेरिफाई",
    "warehouse": "वेयरहाउस", "was": "वॉज़", "way": "वे", "we'll": "वी विल",
    "within": "विदिन", "would": "वुड", "you": "यू", "your": "योर",
}  # fmt: skip
DIGITS = "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split()
NUMBERS = {"14": "चौदह", "1984": "उन्नीस सौ चौरासी"}


def to_devanagari(text: str) -> str:
    def swap(match: re.Match) -> str:
        token = match.group(0)
        if token.isdigit():
            return NUMBERS.get(token) or " ".join(DIGITS[int(c)] for c in token)
        return WORDS[token.lower()]

    return re.sub(r"[A-Za-z0-9']+", swap, text)


def _run(*cmd: str) -> None:
    subprocess.run(list(cmd), check=True, capture_output=True)


def _trim(x: np.ndarray) -> np.ndarray:
    live = np.where(np.abs(x) > 0.02 * np.abs(x).max())[0]
    return x[max(0, live[0] - 80) : live[-1] + 80]


def _smear(x: np.ndarray) -> np.ndarray:
    """Make a voice slightly synthetic: jitter the phase and add a faint buzz."""
    rng = np.random.default_rng(7)
    f, t, z = sps.stft(x, SR, nperseg=512)
    z = np.abs(z) * np.exp(1j * (np.angle(z) + 0.9 * rng.standard_normal(z.shape)))
    _, y = sps.istft(z, SR, nperseg=512)
    n = np.arange(len(y)) / SR
    y = y + 0.012 * np.sin(2 * np.pi * 7100 * n) * (np.abs(y) > 0.02)
    return y / (np.abs(y).max() + 1e-9)


def speak(text: str, voice: str, emotion: str = "neutral") -> np.ndarray:
    """Return 16 kHz mono speech for one line. voice is A, B or B_clone."""
    rate = 205 if emotion == "fear" else 168
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "raw.aiff"
        out = Path(tmp) / "out.wav"
        _run(
            "say", "-v", "Lekha", "-r", str(rate), "-o", str(base), to_devanagari(text)
        )
        if voice == "A":
            filt = "aresample=16000"
        else:
            filt = "asetrate=22050*0.8,aresample=22050,atempo=1.25,aresample=16000"
        _run(FFMPEG, "-y", "-loglevel", "error", "-i", str(base), "-af", filt,
             "-ac", "1", str(out))  # fmt: skip
        audio, _ = sf.read(out)
    audio = _trim(audio)
    if voice == "B_clone":
        audio = _smear(audio)
    return audio / np.abs(audio).max() * 0.6

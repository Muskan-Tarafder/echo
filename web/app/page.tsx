import Link from "next/link";
import Dial from "@/components/Dial";
import HomeDemo from "@/components/HomeDemo";
import { samples } from "@/lib/data";

const WORDS = ["Echo", "hears", "what\u2019s", "real."];

const THREATS = [
  {
    title: "The voice isn\u2019t them",
    text: "A few seconds of someone\u2019s voice is enough for software to say anything in it. A caller who sounds like your relative, or your bank officer, asks you to read out an OTP.",
    scene: "loan",
    cta: "Hear a cloned voice on a loan call",
  },
  {
    title: "The recording was edited",
    text: "A sentence from another day can be cut into a statement, so it says something the person never said in that order. The seam is hard to hear and easy to deny.",
    scene: "statement",
    cta: "Hear a recorded statement with two seams",
  },
  {
    title: "The place doesn\u2019t fit",
    text: "\u201CI\u2019m inside the office,\u201D says a courier, with a horn and an engine behind them. What is said and what is heard disagree.",
    scene: "courier",
    cta: "Hear a courier who isn\u2019t indoors",
  },
];

const GAPS = [
  ["Built for English", "Most speech and fake-voice tools are built and tested mainly on English audio."],
  ["Lost in mixed language", "Indian calls switch between Hindi and English inside one sentence, which standard speech recognisers handle poorly."],
  ["Fooled by new fakes", "Detectors trained on known fake-voice generators often fail on generators they have not seen."],
  ["A score, not a reason", "\u201C87% fake\u201D does not help an officer decide. They need to know which seconds, and why."],
];

const USERS = [
  ["Banks and fintech", "Catch a cloned voice before an OTP or a transfer goes through.", "enterprise"],
  ["Police and courts", "Check whether an audio exhibit was cut or re-recorded, and show where.", "government"],
  ["Defence and intelligence", "Screen intercepted audio where a missed fake costs more than a false alarm.", "defence"],
  ["Call centres", "Confirm that the person on the line is the account holder.", "enterprise"],
];

export default function Home() {
  return (
    <>
      <section className="hero">
        <h1 aria-label="Echo hears what's real.">
          {WORDS.map((w, i) => (
            <span key={w} className="w" style={{ ["--i" as string]: i }} aria-hidden>
              {w}
            </span>
          ))}
        </h1>
        <p className="lede">
          You can no longer trust a voice on a phone call. Echo reads Hindi and English calls and
          tells you which parts to doubt, and why.
        </p>
      </section>

      <HomeDemo />

      <section className="block">
        <h2>Three ways a call lies</h2>
        <ul className="threats">
          {THREATS.map((t) => (
            <li key={t.title}>
              <h3>{t.title}</h3>
              <p>{t.text}</p>
              <Link href={`/console/?scene=${t.scene}`}>{t.cta}</Link>
            </li>
          ))}
        </ul>
      </section>

      <section className="block">
        <h2>Why the tools you have miss it</h2>
        <dl className="gaps">
          {GAPS.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="block steps">
        <h2>How Echo reads a call</h2>
        <ol>
          <li><strong>Listen</strong><span>Finds speech, separates speakers and marks where each person talks.</span></li>
          <li><strong>Transcribe</strong><span>Writes down Hindi, English and mid-sentence switches, with the language of each turn.</span></li>
          <li><strong>Check</strong><span>Scores each turn for synthetic voices, edit seams and background that does not fit.</span></li>
          <li><strong>Explain</strong><span>Every alert names the turns it came from, so you can play the moment and judge for yourself.</span></li>
        </ol>
      </section>

      <section className="block">
        <h2>How much doubt is too much?</h2>
        <p className="sub">
          Every alert has a score. You decide how high it must be before anyone is interrupted.
          A stricter line misses fewer attacks and raises more false alarms.
        </p>
        <Dial />
      </section>

      <section className="block">
        <h2>Who needs it</h2>
        <ul className="users">
          {USERS.map(([who, what, profile]) => (
            <li key={who}>
              <strong>{who}</strong>
              <span>{what}</span>
              <em>Usually {profile}</em>
            </li>
          ))}
        </ul>
      </section>

      <section className="block more">
        <h2>All example calls</h2>
        <ul>
          {samples.map((s) => (
            <li key={s.id}>
              <Link href={`/console/?scene=${s.id}`}>
                <strong>{s.title}</strong>
                <span>{s.blurb}</span>
              </Link>
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}

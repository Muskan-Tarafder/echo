import Link from "next/link";
import HomeDemo from "@/components/HomeDemo";
import { samples } from "@/lib/data";

export default function Home() {
  return (
    <>
      <section className="hero">
        <h1>Echo hears what&rsquo;s real.</h1>
        <p className="lede">
          Phone calls in India rarely stay in one language, and fake audio rarely announces
          itself. Echo transcribes calls that switch between Hindi and English, tells the
          speakers apart, and flags cloned voices, edited recordings and backgrounds that
          don&rsquo;t match what the speaker says.
        </p>
      </section>

      <HomeDemo />

      <section className="steps">
        <h2>How Echo reads a call</h2>
        <ol>
          <li><strong>Listen</strong><span>Finds speech, separates speakers and marks where each person talks.</span></li>
          <li><strong>Transcribe</strong><span>Writes down Hindi, English and mid-sentence switches, with the language of each turn.</span></li>
          <li><strong>Check</strong><span>Scores each turn for synthetic voices, edit seams and background that does not fit.</span></li>
          <li><strong>Explain</strong><span>Every alert names the turns it came from, so you can play the moment and judge for yourself.</span></li>
        </ol>
      </section>

      <section className="three">
        <div>
          <h2>A voice that isn&rsquo;t the person</h2>
          <p>
            Echo compares each turn against how the same speaker sounded earlier, and scores how
            synthetic it is. You see which turns, and what was said in them.
          </p>
        </div>
        <div>
          <h2>A recording that was cut</h2>
          <p>
            A sentence from another day has a different room around it. Echo listens for the
            seam: the sudden change in background hum that ordinary speech never makes.
          </p>
        </div>
        <div>
          <h2>A place that doesn&rsquo;t fit</h2>
          <p>
            &ldquo;I&rsquo;m in the office&rdquo; with a horn and an engine behind it. Echo
            reads what is said and what is heard, and flags the gap.
          </p>
        </div>
      </section>

      <section className="more">
        <h2>More example calls</h2>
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

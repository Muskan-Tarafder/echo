export const metadata = { title: "About · Echo" };

export default function About() {
  return (
    <div className="page prose">
      <h1 className="page-h">About Echo</h1>

      <h2>The problem</h2>
      <p>
        Voices can now be faked from a few seconds of audio, and recordings can be edited so well
        that the seams are hard to hear. Tools to catch this exist, but most are built and tested
        on English, give a bare score, and have not been shown to hold up on Indian phone calls,
        where Hindi and English mix inside a sentence and the line quality is poor.
      </p>

      <h2>What Echo does</h2>
      <p>
        Echo reads a call in four passes. It finds speech and separates the speakers, writes
        down what was said in Hindi or English (including mid-sentence switches), labels emotion
        and background sounds, and checks the recording for signs of tampering. The result is one
        structured record of the call, with every alert pointing back to the turns it came from
        and a plain-language reason that is checked against that record before you see it.
      </p>

      <h2>Who it is for</h2>
      <p>
        Banks and fintech teams that need to stop voice-clone fraud, police and courts that need
        to test audio evidence, defence and government analysts who screen intercepted audio, and
        call centres that verify callers.
      </p>

      <h2>How alerts are decided</h2>
      <p>
        Each possible problem gets a score from 0 to 1. A profile sets how high a score must be
        before it becomes an alert. Defence is the most sensitive, government is the middle
        setting, and enterprise raises the bar to keep false alarms low. You can also drag the
        threshold yourself. No setting is free: a lower line catches more tampering and flags more
        genuine calls.
      </p>

      <h2>Where the examples come from</h2>
      <p>
        Every call on this site was written and generated for the purpose. The voices are
        synthetic and the scenes are precomputed examples that show the shape of Echo&rsquo;s
        output. No real phone calls, and no recordings of real people, are used.
      </p>

      <h2>Status</h2>
      <p>
        Echo is in development. Analysis of your own audio is not open yet, and this site shows
        no accuracy figures because the evaluation has not been run. The code lives at{" "}
        <a href="https://github.com/Muskan-Tarafder/echo">github.com/Muskan-Tarafder/echo</a>.
      </p>
    </div>
  );
}

export const metadata = { title: "About · Echo" };

export default function About() {
  return (
    <div className="page prose">
      <h1 className="page-h">About Echo</h1>
      <h2>What it does</h2>
      <p>
        Echo reads audio in four passes. It finds speech and separates the speakers, writes down
        what was said in Hindi or English (including mid-sentence switches), labels emotion and
        background sounds, and checks the recording for signs of tampering. The result is one
        structured record of the call, with every alert pointing back to the turns it came from.
      </p>
      <h2>How alerts are decided</h2>
      <p>
        Each possible problem gets a score from 0 to 1. A profile decides how high a score must
        be before it becomes an alert. Defence is the most sensitive, government is the middle
        setting and enterprise raises the bar to keep false alarms low. Switch profiles on any
        example call and watch lower-confidence notes appear and disappear.
      </p>
      <h2>Where the examples come from</h2>
      <p>
        Every call on this site was written and generated for the purpose. The voices are
        synthetic and the scenes are precomputed examples that show the shape of Echo&rsquo;s
        output. No real
        phone calls, and no recordings of real people, are used.
      </p>
      <h2>Status</h2>
      <p>
        Echo is in development. Analysis of your own audio is not open yet, and this site shows
        no accuracy figures because the evaluation hasn&rsquo;t been run. The code is public at{" "}
        <a href="https://github.com/Muskan-Tarafder/echo">github.com/Muskan-Tarafder/echo</a>.
      </p>
    </div>
  );
}

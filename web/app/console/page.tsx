import { Suspense } from "react";
import ConsoleClient from "@/components/ConsoleClient";

export const metadata = { title: "Console · Echo" };

export default function Page() {
  return (
    <Suspense fallback={null}>
      <ConsoleClient />
    </Suspense>
  );
}

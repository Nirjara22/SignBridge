import Link from "next/link";
import SignBridgeLogo from "@/components/SignBridgeLogo";
import TextToIslForm from "@/components/TextToIslForm";
import styles from "./page.module.css";

export const metadata = {
  title: "Text to Indian Sign Language | SignBridge",
  description:
    "Select a sentence in English or Marathi from the dataset to view its corresponding Indian Sign Language video.",
};

export default function TextToIslPage() {
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.topRow}>
          <Link href="/" className={styles.backLink}>
            &larr; Back to Home
          </Link>
          <SignBridgeLogo size="sm" />
        </div>
        <h1 className={styles.title}>Text to Indian Sign Language</h1>
        <p className={styles.description}>
          Select a sentence in English or Marathi from our dataset to find its
          corresponding Indian Sign Language video.
        </p>
      </header>

      <TextToIslForm />
    </div>
  );
}

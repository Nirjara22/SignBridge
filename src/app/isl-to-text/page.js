import Link from "next/link";
import SignBridgeLogo from "@/components/SignBridgeLogo";
import IslToTextWorkspace from "@/components/IslToTextWorkspace";
import styles from "./page.module.css";

export const metadata = {
  title: "Indian Sign Language to Text | SignBridge",
  description:
    "Upload an Indian Sign Language MP4 video or record one with your webcam for future sign-language recognition.",
};

export default function IslToTextPage() {
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.topRow}>
          <Link href="/" className={styles.backLink}>
            &larr; Back to Home
          </Link>
          <SignBridgeLogo size="sm" />
        </div>
        <h1 className={styles.title}>Indian Sign Language to Text</h1>
        <p className={styles.description}>
          Provide an Indian Sign Language video by uploading an MP4 file or
          recording with your webcam to prepare it for recognition into English,
          Marathi, and ISL gloss.
        </p>
      </header>

      <IslToTextWorkspace />
    </div>
  );
}

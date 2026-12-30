import Link from "next/link";
import SignBridgeLogo from "@/components/SignBridgeLogo";
import styles from "../subpage.module.css";

export const metadata = {
  title: "About | SignBridge",
  description: "Learn about SignBridge and its mission for Indian Sign Language.",
};

export default function AboutPage() {
  return (
    <div className={styles.page}>
      <section className={styles.card} aria-labelledby="about-title">
        <div className={styles.brandRow}>
          <SignBridgeLogo size="md" />
        </div>
        <span className={styles.badge}>About the Project</span>
        <h1 id="about-title" className={styles.title}>
          About SignBridge
        </h1>
        <p className={styles.text}>
          SignBridge is an Indian Sign Language (ISL) communication application
          designed to help connect sign language users and spoken language users
          through a clear, accessible web interface.
        </p>
        <p className={styles.text}>
          The project is currently in its early interface setup stage. Translation
          features for ISL to Text and Text to ISL will be added in upcoming
          steps.
        </p>
        <Link href="/" className={styles.backLink}>
          &larr; Back to Home
        </Link>
      </section>
    </div>
  );
}

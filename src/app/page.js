import FeatureCard from "@/components/FeatureCard";
import SignBridgeLogo from "@/components/SignBridgeLogo";
import styles from "./page.module.css";

function HandGestureIcon() {
  return (
    <svg
      width="28"
      height="28"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M18 11V6a2 2 0 0 0-4 0v4" />
      <path d="M14 10V4a2 2 0 0 0-4 0v6" />
      <path d="M10 10.5V6a2 2 0 0 0-4 0v8" />
      <path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2c-2.8 0-4.5-.9-5.9-2.3L3.3 16.9a2 2 0 0 1 2.8-2.8L8 16" />
    </svg>
  );
}

function TextToVideoIcon() {
  return (
    <svg
      width="28"
      height="28"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.9"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <rect x="3" y="5" width="18" height="14" rx="2.5" />
      <path d="m10 9.5 5 2.5-5 2.5z" />
    </svg>
  );
}

export default function HomePage() {
  return (
    <div className={styles.page}>
      <section className={styles.hero} aria-labelledby="hero-title">
        <div className={styles.brandLockup}>
          <SignBridgeLogo size="lg" />
        </div>
        <p className={styles.eyebrow}>Indian Sign Language</p>
        <h1 id="hero-title" className={styles.title}>
          Communication Without Barriers
        </h1>
        <p className={styles.description}>
          Connecting Indian Sign Language and spoken language through technology.
        </p>
      </section>

      <section className={styles.cardsSection} aria-label="Translation modes">
        <div className={styles.grid}>
          <FeatureCard
            icon={<HandGestureIcon />}
            title="ISL to Text"
            description="Convert Indian Sign Language gestures into readable text."
            buttonText="Start Signing"
            href="/isl-to-text"
            statusLabel="Coming soon"
          />

          <FeatureCard
            icon={<TextToVideoIcon />}
            title="Text to ISL"
            description="Convert written messages into Indian Sign Language videos."
            buttonText="Translate Text"
            href="/text-to-isl"
            statusLabel="Coming soon"
          />
        </div>
      </section>
    </div>
  );
}

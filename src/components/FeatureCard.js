import Link from "next/link";
import styles from "./FeatureCard.module.css";

export default function FeatureCard({
  icon,
  title,
  description,
  buttonText,
  href,
  statusLabel,
}) {
  return (
    <article className={styles.card}>
      <div className={styles.topRow}>
        <div className={styles.iconBox} aria-hidden="true">
          {icon}
        </div>
        {statusLabel ? <span className={styles.badge}>{statusLabel}</span> : null}
      </div>

      <h2 className={styles.title}>{title}</h2>
      <p className={styles.description}>{description}</p>

      <div className={styles.actions}>
        <Link href={href} className={styles.button}>
          <span>{buttonText}</span>
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
            className={styles.arrow}
          >
            <path d="M5 12h14" />
            <path d="m13 6 6 6-6 6" />
          </svg>
        </Link>
      </div>
    </article>
  );
}
